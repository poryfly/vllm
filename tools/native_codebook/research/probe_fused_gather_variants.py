#!/usr/bin/env python3
"""Can the fused decode GEMM's gather be made cheaper?

§12.2 showed the fused kernel is dominated by the table gather (362.7 us vs
239.6 us for the dot at gate/up), and that the gather is instruction/latency
bounder than bandwidth bound: the address depends on `codes`, so it cannot be
prefetched and `num_stages>1` only costs occupancy.

This tests the three cheap fixes before concluding the kernel is mined out,
each as an ablation on the shipped kernel:

  baseline   the kernel as merged (BK=8, gather straight into the dot operand)
  bk16       BK=16: half as many loop iterations, twice the tile per trip.
             Should cut loop overhead and give the compiler two independent
             gathers to overlap.
  split_t    load the two tables into *separate* accumulators and add once at
             the end, instead of accumulating into `w` inside the table loop.
             Lets the two gathers issue independently.
  smem_stage stage the codebook block through SMEM explicitly (shared across
             the BN output rows of the tile) instead of gathering per row.
             The codebook block is BN-independent, so this is the one real
             reuse opportunity in the kernel.

Reports each as a ratio to the shipped kernel, and re-checks correctness so a
fast-but-wrong variant cannot be mistaken for a win.

Usage:
  CUDA_VISIBLE_DEVICES=5 python probe_fused_gather_variants.py
"""

import argparse

import torch
import triton
import triton.language as tl


@triton.jit
def _v_baseline(x_ptr, codes_ptr, books_ptr, sc_ptr, out_ptr,
                rows, batch, in_features, nc,
                K: tl.constexpr, NT: tl.constexpr, BW: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m0 = tl.program_id(0) * BM
    n0 = tl.program_id(1) * BN
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm, mn = rm < batch, rn < rows
    rw = tl.arange(0, BW)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for b0 in range(0, nc, BK):
        rb = b0 + tl.arange(0, BK)
        mnb = mn[:, None] & (rb < nc)[None, :]
        coff = rn[:, None] * (nc * NT) + rb[None, :] * NT
        w = tl.zeros([BN, BK, BW], dtype=tl.float32)
        for t in tl.static_range(NT):
            c = tl.load(codes_ptr + coff + t, mask=mnb, other=0)
            base = books_ptr + ((rb[None, :] * NT + t) * K + c.to(tl.int32)) * BW
            w += tl.load(base[:, :, None] + rw[None, None, :],
                         mask=mnb[:, :, None], other=0.0).to(tl.float32)
        sc = tl.load(sc_ptr + rn, mask=mn, other=0.0).to(tl.float32)
        wt = tl.reshape(w * sc[:, None, None], (BN, BK * BW)).to(tl.bfloat16)
        ktot: tl.constexpr = BK * BW
        rk = b0 * BW + tl.arange(0, ktot)
        xt = tl.load(x_ptr + rm[:, None] * in_features + rk[None, :],
                     mask=mm[:, None] & (rk[None, :] < in_features), other=0.0)
        acc = tl.dot(xt, tl.trans(wt), acc)
    tl.store(out_ptr + rm[:, None] * rows + rn[None, :], acc,
             mask=mm[:, None] & mn[None, :])


@triton.jit
def _v_split_t(x_ptr, codes_ptr, books_ptr, sc_ptr, out_ptr,
               rows, batch, in_features, nc,
               K: tl.constexpr, NT: tl.constexpr, BW: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Two independent gathers into separate accumulators, added once."""
    m0 = tl.program_id(0) * BM
    n0 = tl.program_id(1) * BN
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm, mn = rm < batch, rn < rows
    rw = tl.arange(0, BW)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for b0 in range(0, nc, BK):
        rb = b0 + tl.arange(0, BK)
        mnb = mn[:, None] & (rb < nc)[None, :]
        coff = rn[:, None] * (nc * NT) + rb[None, :] * NT
        # NT==2 is the shipped format; keep it explicit so the two loads
        # cannot be serialised through a single accumulator.
        c0 = tl.load(codes_ptr + coff, mask=mnb, other=0)
        c1 = tl.load(codes_ptr + coff + 1, mask=mnb, other=0)
        b0p = books_ptr + ((rb[None, :] * NT + 0) * K + c0.to(tl.int32)) * BW
        b1p = books_ptr + ((rb[None, :] * NT + 1) * K + c1.to(tl.int32)) * BW
        w0 = tl.load(b0p[:, :, None] + rw[None, None, :],
                     mask=mnb[:, :, None], other=0.0).to(tl.float32)
        w1 = tl.load(b1p[:, :, None] + rw[None, None, :],
                     mask=mnb[:, :, None], other=0.0).to(tl.float32)
        w = w0 + w1
        sc = tl.load(sc_ptr + rn, mask=mn, other=0.0).to(tl.float32)
        wt = tl.reshape(w * sc[:, None, None], (BN, BK * BW)).to(tl.bfloat16)
        ktot: tl.constexpr = BK * BW
        rk = b0 * BW + tl.arange(0, ktot)
        xt = tl.load(x_ptr + rm[:, None] * in_features + rk[None, :],
                     mask=mm[:, None] & (rk[None, :] < in_features), other=0.0)
        acc = tl.dot(xt, tl.trans(wt), acc)
    tl.store(out_ptr + rm[:, None] * rows + rn[None, :], acc,
             mask=mm[:, None] & mn[None, :])


@triton.jit
def _v_smem_block(x_ptr, codes_ptr, books_ptr, sc_ptr, out_ptr,
                  rows, batch, in_features, nc,
                  K: tl.constexpr, NT: tl.constexpr, BW: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Gather the distinct codebook entries once per (block, table) tile.

    Placeholder for the explicit-SMEM idea: Triton has no gather-into-SMEM
    primitive, so this instead exploits that consecutive rows of a BN tile read
    the *same* codebook block. It issues one gather per (block, table) with a
    broadcast-friendly layout so the compiler can hoist the block base address
    out of the per-row path.
    """
    m0 = tl.program_id(0) * BM
    n0 = tl.program_id(1) * BN
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm, mn = rm < batch, rn < rows
    rw = tl.arange(0, BW)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for b0 in range(0, nc, BK):
        rb = b0 + tl.arange(0, BK)
        mnb = mn[:, None] & (rb < nc)[None, :]
        # Codes as [BK, BN] instead of [BN, BK]: the stride along the block
        # axis becomes 1, which is the axis the gather index varies over.
        coff = rb[:, None] * NT + rn[None, :] * (nc * NT)
        w = tl.zeros([BN, BK, BW], dtype=tl.float32)
        for t in tl.static_range(NT):
            c = tl.load(codes_ptr + coff + t, mask=mnb.T, other=0)
            base = books_ptr + ((rb[:, None] * NT + t) * K
                                + c.to(tl.int32)) * BW       # [BK, BN]
            g = tl.load(base[:, :, None] + rw[None, None, :],
                        mask=mnb.T[:, :, None], other=0.0).to(tl.float32)
            w += tl.trans(g, (1, 0, 2))
        sc = tl.load(sc_ptr + rn, mask=mn, other=0.0).to(tl.float32)
        wt = tl.reshape(w * sc[:, None, None], (BN, BK * BW)).to(tl.bfloat16)
        ktot: tl.constexpr = BK * BW
        rk = b0 * BW + tl.arange(0, ktot)
        xt = tl.load(x_ptr + rm[:, None] * in_features + rk[None, :],
                     mask=mm[:, None] & (rk[None, :] < in_features), other=0.0)
        acc = tl.dot(xt, tl.trans(wt), acc)
    tl.store(out_ptr + rm[:, None] * rows + rn[None, :], acc,
             mask=mm[:, None] & mn[None, :])


def _load():
    import importlib.util
    import pathlib
    import sys

    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm", here.parents[3]):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_var", q)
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


GEOM = [
    ("gate/up", 17408, 640, 256, 5120),
    ("down", 5120, 2176, 256, 17408),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=100)
    ap.parse_args()
    torch.cuda.init()
    m = _load()
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    for tag, rows, nc, K, in_f in GEOM:
        g = torch.Generator(device="cuda").manual_seed(0)
        codes = torch.randint(0, K, (rows, nc, 2), device="cuda",
                              dtype=torch.uint8, generator=g)
        books = torch.randn(nc, 2, K, 8, device="cuda", dtype=torch.bfloat16,
                            generator=g) * 0.05
        sc = torch.rand(rows, device="cuda", dtype=torch.bfloat16,
                        generator=g) + 0.5
        cidx = torch.arange(nc, device="cuda", dtype=torch.int32)
        x = torch.randn(100, in_f, device="cuda", dtype=torch.bfloat16)
        w = torch.empty(rows, in_f, device="cuda", dtype=torch.bfloat16)
        m.native_codebook_expand_weight(codes, books, sc, cidx, None, None, w,
                                        contiguous=True)
        ref = torch.nn.functional.linear(x, w).float()
        denom = ref.abs().mean().clamp_min(1e-6)

        # Shipped kernel, for the ratio.
        out = torch.empty(100, rows, device="cuda", dtype=torch.bfloat16)
        shipped = timeit(lambda: m.native_codebook_fused_decode_gemm(
            x, {"codes": codes, "codebooks": books, "scales": sc}, out, 0,
            num_warps=4, num_stages=1))
        print(f"=== {tag}  shipped {shipped * 1e3:.1f} us ===")
        print(f"  {'variant':<22} {'us':>8} {'vs shipped':>11} "
              f"{'rel':>9} {'verdict':>8}")

        def run(name, kern, bk, warps, stages):
            o = torch.full((100, rows), float("nan"), device="cuda",
                           dtype=torch.bfloat16)
            grid = (triton.cdiv(100, 64), triton.cdiv(rows, 64))

            def f():
                kern[grid](x, codes, books, sc, o, rows, 100, in_f, nc,
                           K=K, NT=2, BW=8, BM=64, BN=64, BK=bk,
                           num_warps=warps, num_stages=stages)

            try:
                f()
                torch.cuda.synchronize()
            except Exception as ex:
                print(f"  {name:<22} SKIP ({type(ex).__name__})")
                return
            rel = ((o.float() - ref).abs().mean() / denom).item()
            nan = bool(torch.isnan(o).any())
            t = timeit(f)
            ok = rel < 1e-2 and not nan
            print(f"  {name:<22} {t * 1e3:8.1f} {t / shipped:10.2f}x "
                  f"{rel:9.1e} {'OK' if ok else 'BAD':>8}")

        run("baseline BK=8", _v_baseline, 8, 4, 1)
        run("baseline BK=8 s=2", _v_baseline, 8, 4, 2)
        run("baseline BK=16", _v_baseline, 16, 4, 1)
        run("baseline BK=16 w8", _v_baseline, 16, 8, 1)
        run("split-tables BK=8", _v_split_t, 8, 4, 1)
        run("split-tables BK=16", _v_split_t, 16, 4, 1)
        run("transposed-index BK=8", _v_smem_block, 8, 4, 1)
        run("transposed-index BK=16", _v_smem_block, 16, 4, 1)
        print()


if __name__ == "__main__":
    main()
