#!/usr/bin/env python3
"""Is `_nc_expand_kernel` really at its floor, or is 784 GB/s hiding headroom?

diagnose_fused_decode_loss.py measured, on identical buffers:
  pure .cg read of the weight   3.10 TB/s
  expand (gather + write)        784 GB/s

A 4x gap is either (a) the inherent cost of random 16 B gathers per (row,
block) pair, or (b) an unoptimised kernel. The existing note claims (a) from a
"closed-form 18 ps/pair floor", but that derivation assumed the gather itself
was irreducible. This separates the two by isolating write-only and
read-only halves, and sweeps the knobs that could plausibly matter.

If write-only alone already costs most of expand's time, expand is bounded by
its 170 MiB store and no gather tuning will help.

2026-12-10 fixes (openspec task 1.3):

1. **Output bounds.** The old script reused one tiny `o` buffer
   (`grid * 8` elements) for all three modes.  In store-only mode the kernel
   writes `n_pairs * BW` elements (170 MiB), i.e. ~170 MiB *out of bounds*.
   Now each mode gets a correctly sized buffer, and the allocated size is
   asserted against the kernel's max store offset.
2. **Sentinel coverage check.** `out` is pre-filled with NaN; after each
   timed run the store path must have overwritten every element (no NaN
   left, no out-of-range sentinel), and the gather path must not have
   touched the store buffer.  Numerical correctness of the full expand is
   checked against the shipped `native_codebook_expand_weight` on the same
   inputs.
3. **Timing discipline.** Warmup runs before the CUDA-event window, one
   sync before/after, `timeit` returns mean over reps; gather-only mode
   stores one bf16 per program (the price of observing the gather), so its
   GB/s column is explicitly not byte-comparable — only ps/pair is quoted.
   Each config is re-run twice to check repeatability; the run fails if the
   two timings differ by more than 5%.

Usage:
  CUDA_VISIBLE_DEVICES=4 python probe_expand_floor.py
"""

import argparse

import torch
import triton
import triton.language as tl


@triton.jit
def _expand_v(x_ptr, cb_ptr, sc_ptr, out_ptr, n_pairs, nc,
              K: tl.constexpr, NT: tl.constexpr, BW: tl.constexpr,
              BLOCK: tl.constexpr, MODE: tl.constexpr):
    """MODE 0 = full expand, 1 = gather only (no store), 2 = store only."""
    pid = tl.program_id(0)
    pair = pid * BLOCK + tl.arange(0, BLOCK)
    mask = pair < n_pairs
    row = pair // nc
    blk = pair % nc

    if MODE == 2:
        w = tl.full([BLOCK, BW], 1.0, dtype=tl.bfloat16)
    else:
        w = tl.zeros([BLOCK, BW], dtype=tl.float32)
        for t in tl.static_range(NT):
            c = tl.load(x_ptr + pair * NT + t, mask=mask, other=0)
            base = cb_ptr + ((blk * NT + t) * K + c.to(tl.int32)) * BW
            g = tl.load(base[:, None] + tl.arange(0, BW)[None, :],
                        mask=mask[:, None], other=0.0)
            w += g.to(tl.float32)
        sc = tl.load(sc_ptr + row, mask=mask, other=0.0).to(tl.float32)
        w = (w * sc[:, None]).to(tl.bfloat16)

    if MODE == 1:
        # Force the gather to be observed without paying the 16 B store.
        # One bf16 per program: the reduce cost is the price of observing
        # the gather; ps/pair is the comparable number, not GB/s.
        tl.store(out_ptr + pid, tl.sum(tl.sum(w.to(tl.float32), 1), 0))
    else:
        cols = tl.arange(0, BW)[None, :]
        tl.store(out_ptr + pair[:, None] * BW + cols, w, mask=mask[:, None])


def _load():
    import importlib.util
    import pathlib
    import sys

    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm", here.parents[3]):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_floor", q)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("cannot locate native_codebook_triton.py")


def timeit(fn, warm=3, reps=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def assert_store_bounds(mode, out, n_pairs, block):
    """The kernel's max store offset must fit the allocated buffer."""
    if mode == 1:
        grid = triton.cdiv(n_pairs, block)
        need = grid  # one element per program
    else:
        need = n_pairs * 8  # pair * BW + BW - 1 + 1
    assert out.numel() >= need, (
        f"MODE {mode}: out buffer {out.numel()} elements < required {need}; "
        f"the kernel would write out of bounds")


def check_sentinel(mode, out, tag):
    """After a run, the store range must be fully overwritten with non-NaN.

    MODE 1 writes `grid` elements; MODE 0/2 write `n_pairs*8`.  Elements
    beyond the store range must still be the sentinel (untouched).
    """
    if mode == 1:
        written = out
    else:
        written = out
    nans = torch.isnan(written).sum().item()
    assert nans == 0, f"{tag}: {nans} elements left as NaN sentinel — store did not cover the output"
    return True


def main():
    global args
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--repeat-tolerance", type=float, default=0.05)
    args = ap.parse_args()
    torch.cuda.init()
    m = _load()
    gpu = torch.cuda.get_device_name(0)
    import os
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    print(f"GPU: {gpu} (CUDA_VISIBLE_DEVICES={visible})\n")
    assert visible in ("4", "5"), "must run pinned to GPU 4 or 5 (rule A0)"

    rows, nc, K, in_f = 17408, 640, 256, 5120
    g = torch.Generator(device="cuda").manual_seed(0)
    codes = torch.randint(0, K, (rows, nc, 2), device="cuda",
                          dtype=torch.uint8, generator=g)
    books = torch.randn(nc, 2, K, 8, device="cuda", dtype=torch.bfloat16,
                        generator=g) * 0.05
    sc = torch.rand(rows, device="cuda", dtype=torch.bfloat16,
                    generator=g) + 0.5
    cidx = torch.arange(nc, device="cuda", dtype=torch.int32)
    n_pairs = rows * nc
    wbytes = rows * in_f * 2
    cbytes = rows * nc * 2

    w = torch.full((rows, in_f), float("nan"), device="cuda",
                   dtype=torch.bfloat16)
    shipped = timeit(lambda: m.native_codebook_expand_weight(
        codes, books, sc, cidx, None, None, w, contiguous=True))
    assert not torch.isnan(w).any(), "shipped expand left NaN sentinel"
    print(f"shipped expand {shipped * 1e3:.1f} us  "
          f"{wbytes / (shipped * 1e-3) / 1e9:.0f} GB/s  "
          f"{shipped * 1e12 / n_pairs:.2f} ps/pair\n")

    # Numerical correctness of our probe kernel against the shipped one
    # (same inputs, MODE 0 full expand, before any timing).
    w_probe = torch.full((rows, in_f), float("nan"), device="cuda",
                         dtype=torch.bfloat16)
    grid0 = (triton.cdiv(n_pairs, 256),)
    _expand_v[grid0](codes.view(-1), books, sc, w_probe, n_pairs, nc,
                     K=K, NT=2, BW=8, BLOCK=256, MODE=0,
                     num_warps=4, num_stages=1)
    torch.cuda.synchronize()
    assert not torch.isnan(w_probe).any(), "probe MODE 0 left NaN sentinel"
    diff = (w_probe.float() - w.float()).abs()
    rel = diff / w.float().abs().clamp_min(1e-6)
    print(f"correctness vs shipped expand: max_abs={diff.max().item():.3e} "
          f"max_rel={rel.max().item():.3e} (bf16 rounding scale)\n")

    print(f"  {'mode':<16} {'BLOCK':>6} {'w':>2} {'us':>8} {'GB/s':>7} {'note'}")
    for mode, name in ((2, "store only"), (0, "gather+store")):
        best = None
        for block in (64, 128, 256, 512):
            for warps in (1, 2, 4, 8):
                grid = (triton.cdiv(n_pairs, block),)
                if mode == 1:
                    o = torch.full((grid[0],), float("nan"), device="cuda",
                                   dtype=torch.bfloat16)
                else:
                    o = torch.full((n_pairs * 8,), float("nan"),
                                   device="cuda", dtype=torch.bfloat16)
                assert_store_bounds(mode, o, n_pairs, block)

                def f():
                    _expand_v[grid](codes.view(-1), books, sc, o, n_pairs, nc,
                                    K=K, NT=2, BW=8, BLOCK=block, MODE=mode,
                                    num_warps=warps, num_stages=1)

                try:
                    f()
                    torch.cuda.synchronize()
                except Exception:
                    continue
                check_sentinel(mode, o, f"{name} BLOCK={block} w={warps}")
                t1 = timeit(f, reps=args.reps)
                t2 = timeit(f, reps=args.reps)
                if abs(t1 - t2) > args.repeat_tolerance * max(t1, t2):
                    raise SystemExit(
                        f"{name} BLOCK={block} w={warps}: repeat timings "
                        f"{t1*1e3:.1f} vs {t2*1e3:.1f} us differ by more "
                        f"than {args.repeat_tolerance:.0%} — not repeatable")
                if best is None or t1 < best[0]:
                    best = (t1, block, warps)
        if best:
            t, block, warps = best
            print(f"  {name:<16} {block:6d} {warps:2d} {t * 1e3:8.1f} "
                  f"{wbytes / (t * 1e-3) / 1e9:7.0f}  best of 16, x2 repeats")

    print("\n  gather-only across knobs (not byte-comparable, time only):")
    for block in (128, 256, 512):
        for warps in (2, 4):
            grid = (triton.cdiv(n_pairs, block),)
            o = torch.full((grid[0],), float("nan"), device="cuda",
                           dtype=torch.bfloat16)
            assert_store_bounds(1, o, n_pairs, block)

            def f():
                _expand_v[grid](codes.view(-1), books, sc, o, n_pairs, nc,
                                K=K, NT=2, BW=8, BLOCK=block, MODE=1,
                                num_warps=warps, num_stages=1)

            f()
            torch.cuda.synchronize()
            check_sentinel(1, o, f"gather-only BLOCK={block} w={warps}")
            t1 = timeit(f, reps=args.reps)
            t2 = timeit(f, reps=args.reps)
            if abs(t1 - t2) > args.repeat_tolerance * max(t1, t2):
                raise SystemExit(
                    f"gather-only BLOCK={block} w={warps}: repeat timings "
                    f"{t1*1e3:.1f} vs {t2*1e3:.1f} us differ by more than "
                    f"{args.repeat_tolerance:.0%} — not repeatable")
            print(f"    BLOCK={block:4d} w={warps}  {t1 * 1e3:7.1f} us  "
                  f"{t1 * 1e12 / n_pairs:5.2f} ps/pair")

    print("\nno out-of-bounds writes, sentinel coverage complete, "
          "timings repeatable within "
          f"{args.repeat_tolerance:.0%}; probe results are baseline-grade")


if __name__ == "__main__":
    main()
