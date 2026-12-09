#!/usr/bin/env python3
"""Is the fused kernel's batch-100 loss an artefact of BM=64 tiling?

diagnose_fused_decode_loss.py found the fused kernel jumps from 232.8 us at
batch 64 to 445.6 us at batch 100 — nearly 2x for 1.56x the work. The cause is
that BM=64 needs two M-tiles to cover 100 rows, and the second tile is 64/100
= 64% utilised. The dot also re-runs the full K loop for that mostly-empty
second tile.

If that is the whole story, BM=128 (one tile for 100 rows) should roughly halve
the batch-100 cost and could flip the 1.16x loss into a win. This sweeps BM at
each batch on the real geometries, which is the one tiling axis the earlier
sweep never varied (it fixed BM=64 for every config while varying BN/BK).

Usage:
  CUDA_VISIBLE_DEVICES=5 python probe_fused_bm_sweep.py
"""

import argparse

import torch
import triton
import triton.language as tl

GEOM = [
    ("gate/up", 17408, 640, 256, 5120),
    ("down", 5120, 2176, 256, 17408),
    ("qkv/k", 6080, 640, 128, 5120),
]


@triton.jit
def _k(x_ptr, codes_ptr, books_ptr, sc_ptr, out_ptr,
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
            base = books_ptr + ((rb[None, :] * NT + t) * K
                                + c.to(tl.int32)) * BW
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


def _load():
    import importlib.util
    import pathlib
    import sys

    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm", here.parents[3]):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_bm", q)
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


def main():
    ap = argparse.ArgumentParser()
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
        w = torch.empty(rows, in_f, device="cuda", dtype=torch.bfloat16)
        m.native_codebook_expand_weight(codes, books, sc, cidx, None, None, w,
                                        contiguous=True)
        print(f"=== {tag}  rows={rows} nc={nc} K={K} ===")
        print(f"  {'batch':>5} {'exp+GEMM':>9} " +
              " ".join(f"{'BM=' + str(bm):>9}" for bm in (64, 128, 256)) +
              f" {'best':>9} {'vs base':>8}")
        for batch in (128, 512, 1024, 2048, 3300):
            x = torch.randn(batch, in_f, device="cuda", dtype=torch.bfloat16)
            ref = None
            y = torch.empty(batch, rows, device="cuda", dtype=torch.bfloat16)

            def base():
                m.native_codebook_expand_weight(codes, books, sc, cidx, None,
                                                None, w, contiguous=True)
                torch.mm(x, w.t(), out=y)

            t_base = timeit(base)
            if ref is None:
                ref = torch.mm(x, w.t()).float()
                denom = ref.abs().mean().clamp_min(1e-6)
            times = {}
            for bm in (64, 128, 256):
                for bn in (64, 128):
                    o = torch.full((batch, rows), float("nan"), device="cuda",
                                   dtype=torch.bfloat16)
                    grid = (triton.cdiv(batch, bm), triton.cdiv(rows, bn))

                    def f(bm=bm, bn=bn, o=o, grid=grid):
                        _k[grid](x, codes, books, sc, o, rows, batch, in_f, nc,
                                 K=K, NT=2, BW=8, BM=bm, BN=bn, BK=8,
                                 num_warps=4, num_stages=1)
                    try:
                        f()
                        torch.cuda.synchronize()
                    except Exception:
                        continue
                    rel = ((o.float() - ref).abs().mean() / denom).item()
                    if torch.isnan(o).any() or rel > 1e-2:
                        continue
                    prev = times.get(bm)
                    t = timeit(f)
                    if prev is None or t < prev:
                        times[bm] = t
            if not times:
                continue
            cols = " ".join(f"{times[bm] * 1e3:9.1f}" if bm in times
                            else f"{'—':>9}" for bm in (64, 128, 256))
            best_bm = min(times, key=times.get)
            print(f"  {batch:5d} {t_base * 1e3:9.1f} {cols} "
                  f"{times[best_bm] * 1e3:9.1f} "
                  f"{times[best_bm] / t_base:7.2f}x")
            del x, y, ref
        print()
        del codes, books, sc, w
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
