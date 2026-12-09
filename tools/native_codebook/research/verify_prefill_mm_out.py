#!/usr/bin/env python3
"""P0: `out[:, c0:c1].copy_(F.linear(x, w))` -> `torch.mm(x, w.t(), out=slice)`.

The prefill path reconstructs each shard's bf16 weight, then does a plain GEMM
into a column slice of the fused output buffer. Written as `copy_(...)` that is
two full passes over the `[batch, rows]` result: one for `F.linear`'s temporary,
one for the copy. `torch.mm(..., out=slice)` writes the slice in place.

Two things must hold before that is a win:

  1. identical output, including when the slice is non-contiguous (it is: a
     multi-shard group writes columns [c0:c1] of a wider buffer)
  2. the `out=` slice is really written in place — numbers, not faith. If
     ATen falls back to a temporary for a non-contiguous `out`, the change is
     pure risk with no gain.

Part A checks the two formulations against each other on slice shapes that
matter, including the shipped ones.
Part B runs the *old* and *new* bodies of `_nc_prefill_fused` on the same group
and compares the whole buffer — the old body is recovered by string-reversing
the patch on the live source, so both arms share every other line of code.
Part C times both formulations at the shipped prefill geometry.

Usage:
  CUDA_VISIBLE_DEVICES=4 python verify_prefill_mm_out.py
"""

import argparse
import inspect
import textwrap

import torch

NEW_SHARD = "torch.mm(x_t, w.t(), out=out[:, col_start[k]:col_end[k]])"
OLD_SHARD = ("out[:, col_start[k]:col_end[k]].copy_(\n"
             "                torch.nn.functional.linear(x_t, w)\n"
             "            )")
NEW_DENSE = "torch.mm(x2d, w.t(), out=out[:, c0:c1])"
OLD_DENSE = "out[:, c0:c1].copy_(torch.nn.functional.linear(x2d, w))"


def _i32(vals):
    return torch.tensor(vals, device="cuda", dtype=torch.int32)


def build_group(rows, nc, K, tensor_count=1, seed=0):
    """One no-dense group whose shards are all identity block-mapped."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    return {
        "codes": torch.randint(0, K, (rows * tensor_count, nc, 2),
                               device="cuda", dtype=torch.uint8, generator=g),
        "codebooks": torch.randn(nc * tensor_count, 2, K, 8, device="cuda",
                                 dtype=torch.bfloat16, generator=g) * 0.05,
        "scales": torch.rand(rows * tensor_count, device="cuda",
                             dtype=torch.bfloat16, generator=g) + 0.5,
        "coded_block_indices": torch.arange(nc, device="cuda",
                                            dtype=torch.int32).repeat(
                                                tensor_count),
        "num_coded_blocks": nc,
        "num_dense_blocks": 0,
        "num_shards": tensor_count,
        "has_dense": False,
        "row_offsets": _i32([i * rows for i in range(tensor_count)]),
        "row_ends": _i32([(i + 1) * rows for i in range(tensor_count)]),
        "blk_bases": _i32([i * nc for i in range(tensor_count)]),
        "dense_blk_bases": _i32([0] * tensor_count),
        # Absolute column ranges: each shard owns a distinct slice of `out`.
        "col_starts": _i32([i * rows for i in range(tensor_count)]),
        "col_ends": _i32([(i + 1) * rows for i in range(tensor_count)]),
    }


def part_a_shapes():
    """The two formulations, on slice shapes that matter."""
    print("== Part A: formulation equivalence ==")
    batch, inf = 512, 5120

    # (rows, c0, total, label) — shipped offsets first, then awkward ones.
    cases = [
        (17408, 0, 17408, "whole buffer (contiguous)"),
        (17408, 17408, 34816, "second shard of gate/up"),
        (5120, 5120, 10240, "second shard of down"),
        (1024, 1024, 2048, "second shard, small"),
        (512, 512, 1024, "unaligned-free control"),
        (512, 170, 1024, "unaligned offset"),
    ]
    ok = True
    for rows, c0, total, label in cases:
        w = torch.randn(rows, inf, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(batch, inf, device="cuda", dtype=torch.bfloat16)
        old = torch.empty(batch, total, device="cuda", dtype=torch.bfloat16)
        new = torch.empty(batch, total, device="cuda", dtype=torch.bfloat16)
        old.fill_(float("nan"))
        new.fill_(float("nan"))
        old[:, c0:c0 + rows].copy_(torch.nn.functional.linear(x, w))
        torch.mm(x, w.t(), out=new[:, c0:c0 + rows])

        got, ref = new[:, c0:c0 + rows], old[:, c0:c0 + rows]
        same = torch.equal(got, ref)
        target_nan = torch.isnan(got).any().item()
        outside = [c for c in range(total) if not (c0 <= c < c0 + rows)]
        outside_nan = (torch.isnan(new[:, outside]).all().item()
                       if outside else True)
        dmax = (got.float() - ref.float()).abs().max().item()
        ulp = float(ref.abs().max()) * 2.0 ** -8 or 1e-9
        # A strided leading dimension can make cuBLAS pick a different kernel
        # and hence a different accumulation order. That is a sub-ULP shift in
        # the last mantissa bit, not a wrong answer; measure it, do not hide it.
        good = (same or dmax <= 2 * ulp) and not target_nan and outside_nan
        ok &= bool(good)
        print(f"  {'OK ' if good else 'BAD'} {label:28} "
              f"contig={got.is_contiguous()!s:5} bitwise={same!s:5} "
              f"max|d|={dmax:.3e} ({dmax/ulp:.2f} ULP) "
              f"target_nan={target_nan} outside_ok={outside_nan}")
        del w, x, old, new
    return ok


def part_b_function(ncmod, batch=2048):
    """Old body vs new body of `_nc_prefill_fused`, same group, same module."""
    print("\n== Part B: _nc_prefill_fused, old body vs new body ==")
    src = textwrap.dedent(inspect.getsource(ncmod._nc_prefill_fused))
    if NEW_SHARD not in src or NEW_DENSE not in src:
        raise SystemExit("cannot recover the pre-patch body from the source")
    old_src = src.replace(NEW_SHARD, OLD_SHARD).replace(NEW_DENSE, OLD_DENSE)
    ns = dict(ncmod.__dict__)
    exec(compile(old_src, "<old _nc_prefill_fused>", "exec"), ns)
    old_fn = ns["_nc_prefill_fused"]

    rows, nc, K, inf, nshard = 512, 640, 256, 5120, 3
    g = build_group(rows, nc, K, tensor_count=nshard)
    flat, meta = ncmod._flatten_groups([g])
    x = torch.randn(batch, inf, device="cuda", dtype=torch.bfloat16)
    total_out = rows * nshard + 128          # pad so slices are not contiguous

    a = torch.empty(batch, total_out, device="cuda", dtype=torch.bfloat16)
    b = torch.empty(batch, total_out, device="cuda", dtype=torch.bfloat16)
    a.fill_(float("nan"))
    b.fill_(float("nan"))
    old_fn(x, x, a, flat, meta, [], [])
    ncmod._nc_prefill_fused(x, x, b, flat, meta, [], [])

    got, ref = b[:, :rows * nshard], a[:, :rows * nshard]
    same = torch.equal(got, ref)
    nan_a = torch.isnan(ref).sum().item()
    nan_b = torch.isnan(got).sum().item()
    d = (got.float() - ref.float())
    finite = torch.isfinite(d)
    dmax = d[finite].abs().max().item() if finite.any() else float("inf")
    ulp = float(ref[finite].abs().max()) * 2.0 ** -8 or 1e-9
    tail = torch.isnan(b[:, rows * nshard:]).all().item()
    ok = (same or dmax <= 2 * ulp) and nan_a == 0 and nan_b == 0 and tail
    print(f"  {nshard} shards, {batch} tokens, padded buffer")
    print(f"  {'OK ' if ok else 'BAD'} bitwise={same} max|d|={dmax:.3e} "
          f"({dmax/ulp:.2f} ULP)  nan_old={nan_a} nan_new={nan_b}  "
          f"padding_untouched={tail}")
    return ok


def part_d_standalone(ncmod, batch=2048):
    """Old body vs new body of `_nc_standalone_forward_impl` (prefill arm)."""
    print("\n== Part D: _nc_standalone_forward_impl, old body vs new body ==")
    src = textwrap.dedent(inspect.getsource(ncmod._nc_standalone_forward_impl))
    new = "torch.mm(x2d, w.t(), out=out)"
    old = "out.copy_(torch.nn.functional.linear(x2d, w))"
    if new not in src:
        raise SystemExit("standalone prefill path has not been patched")
    if old in src:
        raise SystemExit("standalone prefill path still has the copy form")
    ns = dict(ncmod.__dict__)
    exec(compile(src.replace(new, old), "<old standalone>", "exec"), ns)
    old_fn = ns["_nc_standalone_forward_impl"]

    rows, nc, K, inf = 1024, 640, 256, 5120
    g = build_group(rows, nc, K, tensor_count=1)
    flat, meta = ncmod._flatten_groups([g])
    x = torch.randn(batch, inf, device="cuda", dtype=torch.bfloat16)

    a = torch.empty(batch, rows, device="cuda", dtype=torch.bfloat16)
    b = torch.empty(batch, rows, device="cuda", dtype=torch.bfloat16)
    a.fill_(float("nan"))
    b.fill_(float("nan"))
    kw = dict(basis_vectors=None, basis_factor=None, has_basis=0,
              basis_is_dct=0, group_size=1, max_batch=1, use_group_gemv=True)
    old_fn(x, x, a, flat, meta, **kw)
    ncmod._nc_standalone_forward_impl(x, x, b, flat, meta, **kw)

    same = torch.equal(b, a)
    dmax = (b.float() - a.float()).abs().max().item()
    ulp = float(a.abs().max()) * 2.0 ** -8 or 1e-9
    nan = torch.isnan(b).any().item()
    ok = (same or dmax <= 2 * ulp) and not nan
    print(f"  {batch} tokens, {rows} rows, whole `out` written")
    print(f"  {'OK ' if ok else 'BAD'} bitwise={same} max|d|={dmax:.3e} "
          f"({dmax/ulp:.2f} ULP)  unwritten={nan}")
    return ok


def part_c_timing(batch=16384, rows=17408, inf=5120, reps=5):
    """Price both formulations at the shipped prefill geometry."""
    print(f"\n== Part C: timing at batch={batch} rows={rows} in={inf} ==")
    w = torch.randn(rows, inf, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(batch, inf, device="cuda", dtype=torch.bfloat16)
    total = rows * 2
    out = torch.empty(batch, total, device="cuda", dtype=torch.bfloat16)

    def old():
        out[:, rows:2 * rows].copy_(torch.nn.functional.linear(x, w))

    def new():
        torch.mm(x, w.t(), out=out[:, rows:2 * rows])

    def bench(fn):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / reps

    t_old, t_new = bench(old), bench(new)
    moved = batch * rows * 2 * 2 / 1e9       # temp write + slice write, GB
    saving = t_old - t_new
    print(f"  copy_(F.linear(...))  {t_old:8.3f} ms")
    print(f"  mm(x, w.t(), out=)    {t_new:8.3f} ms")
    print(f"  saving                {saving:8.3f} ms  "
          f"({100*saving/t_old:.1f}%)")
    if saving > 0:
        print(f"  temp traffic avoided  {moved:.2f} GB "
              f"({moved/saving*1e3:.0f} GB/s implied)")
    return saving


def main():
    p = argparse.ArgumentParser()
    p.parse_args()
    torch.cuda.init()
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    import vllm.model_executor.layers.quantization.native_codebook as ncmod
    print(f"module: {ncmod.__file__}")
    if NEW_SHARD not in inspect.getsource(ncmod):
        raise SystemExit("module under test has not been patched")

    a = part_a_shapes()
    b = part_b_function(ncmod)
    d = part_d_standalone(ncmod)
    c = part_c_timing()

    print("\n== verdict ==")
    print(f"  formulations agree            : {'PASS' if a else 'FAIL'}")
    print(f"  fused prefill output unchanged: {'PASS' if b else 'FAIL'}")
    print(f"  standalone prefill unchanged  : {'PASS' if d else 'FAIL'}")
    print(f"  in-place saving               : {c:.3f} ms/pass")
    if not (a and b and d):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
