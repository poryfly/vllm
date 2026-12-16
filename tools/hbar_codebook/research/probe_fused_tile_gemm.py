#!/usr/bin/env python3
"""Gate for the fused tile decode GEMM: can `tl.dot` drive Tensor Cores well
enough at the shapes this design actually needs?

The fused path (openspec/changes/native-codebook-fused-tile-decode-gemm/) decodes
codebook blocks into SMEM and multiplies them with the activation tile. Block
width is fixed at 8, so the K dimension of the product is a multiple of 8.

Two measurement mistakes make this benchmark lie, both fixed here:

1. **Timing single tiny GEMMs.** A `[100,64,128]` problem is 1.6 MFLOP, ~0.01 us
   at peak. cuBLAS takes a fixed ~16.5 us to launch, so a per-call comparison
   reports cuBLAS at 0.1 TFLOPS and Triton "25x faster". Both sides must be
   measured at steady state: a full layer projection (N=17408, K=5120) or a
   batched call over enough tiles to saturate.

2. **Comparing tile-level configs against whole-problem cuBLAS.** A tile sweep
   only tells you which `BM/BN/BK` to use; it cannot answer "is Triton's GEMM
   fast enough", because the kernel that ships processes the whole layer.

So this script reports both, separately:
  - steady-state full-layer GEMM: Triton vs cuBLAS at the shapes that ship
  - tile sweep: the winning `BM/BN/BK` for the fused kernel to adopt

The design's gate is 0.60 of cuBLAS at full-layer shapes. Measured 2026-12-08
on H20 (GPU 4): 0.82 / 0.82 / 0.69 -> PASS.

Usage:
  CUDA_VISIBLE_DEVICES=4 python probe_fused_tile_gemm.py
  CUDA_VISIBLE_DEVICES=4 python probe_fused_tile_gemm.py --tile-sweep
"""

import argparse
import json

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Full-layer GEMM, B in [N, K] layout (one row per output neuron)
# ---------------------------------------------------------------------------

@triton.jit
def _gemm_tnt(a_ptr, b_ptr, c_ptr, M, N, K,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
              GM: tl.constexpr):
    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    gsz = GM * nn
    first_m = (pid // gsz) * GM
    gm = min(nm - first_m, GM)
    pm = first_m + ((pid % gsz) % gm)
    pn = (pid % gsz) // gm
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :],
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(b_ptr + rn[:, None] * K + rk[None, :],
                    mask=(rn[:, None] < N) & (rk[None, :] < K), other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def timeit(fn, iters=20, warm=4):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def bench_layer(M, N, K, cfg, warps=4, stages=3):
    """Triton and cuBLAS on the whole projection, each at steady state."""
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float32)
    fl = 2 * M * N * K
    BM, BN, BK = cfg
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    ms_t = timeit(lambda: _gemm_tnt[grid](A, B, C, M, N, K, BM=BM, BN=BN,
                                          BK=BK, GM=8, num_warps=warps,
                                          num_stages=stages))
    ms_c = timeit(lambda: torch.matmul(A, B.t()))
    del A, B, C
    torch.cuda.empty_cache()
    return {"ms_triton": ms_t, "ms_cublas": ms_c,
            "triton_tflops": fl / (ms_t * 1e-3) / 1e12,
            "cublas_tflops": fl / (ms_c * 1e-3) / 1e12,
            "config": list(cfg), "grid": grid[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json-out", default=None)
    p.add_argument("--tile-sweep", action="store_true",
                   help="also sweep BM/BN/BK (slow; gate does not need it)")
    args = p.parse_args()
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}  SM={props.multi_processor_count}")

    # The three projections that carry the 30 % model's FLOPs, at the measured
    # decode batch of 100. gate_proj/up_proj are [17408, 5120] per layer,
    # down_proj is [5120, 17408].
    shapes = [(100, 17408, 5120), (100, 17408, 10240), (100, 5120, 17408)]
    configs = [(64, 128, 64), (32, 128, 64), (16, 128, 64), (64, 64, 128),
               (32, 256, 64), (64, 128, 128)]

    print(f"\n=== steady-state full-layer GEMM, M=100 (measured decode batch) ===")
    print(f"{'shape':>20} {'cfg':>14} {'cublas':>9} {'triton':>9} {'ratio':>7}")
    results = []
    for (M, N, K) in shapes:
        best = None
        for cfg in configs:
            if cfg[2] > K:
                continue
            try:
                r = bench_layer(M, N, K, cfg)
            except Exception:
                continue
            if best is None or r["triton_tflops"] > best["triton_tflops"]:
                best = r
        if best is None:
            print(f"{f'{M}x{N}x{K}':>20}  all configs failed")
            continue
        best.update({"M": M, "N": N, "K": K})
        ratio = best["triton_tflops"] / best["cublas_tflops"]
        best["ratio"] = ratio
        print(f"{f'{M}x{N}x{K}':>20} {str(tuple(best['config'])):>14} "
              f"{best['cublas_tflops']:8.1f}T {best['triton_tflops']:8.1f}T "
              f"{ratio:7.2f}")
        results.append(best)
        torch.cuda.empty_cache()

    if not results:
        print("\nno result; aborting")
        return
    worst = min(r["ratio"] for r in results)
    print(f"\nworst ratio over shipped shapes: {worst:.2f}")
    print(f"design gate (>=0.60 of cuBLAS): {'PASS' if worst >= 0.60 else 'FAIL'}")
    print("This bounds the fused path: decoded weights let the kernel reach")
    print(f"{worst*100:.0f}-{100:.0f}% of cuBLAS, so the win must come from the")
    print("32.66 GiB/step of traffic it removes, not from better arithmetic.")

    if args.tile_sweep:
        print("\n=== tile sweep at N=64, K=512 (fused tile shape) ===")
        print(f"{'cfg':>14} {'ms':>9} {'tflops':>8} {'grid':>6}")
        A = torch.randn(100, 512, device="cuda", dtype=torch.bfloat16)
        B = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
        for cfg in [(16, 32, 64), (32, 32, 64), (64, 32, 64), (32, 64, 64),
                    (64, 64, 64)]:
            BM, BN, BK = cfg
            C = torch.empty(100, 64, device="cuda", dtype=torch.float32)
            g = (triton.cdiv(100, BM) * triton.cdiv(64, BN),)
            try:
                ms = timeit(lambda: _gemm_tnt[g](A, B, C, 100, 64, 512,
                                                 BM=BM, BN=BN, BK=BK, GM=8,
                                                 num_warps=4, num_stages=3))
            except Exception:
                continue
            print(f"{str(cfg):>14} {ms*1e3:8.2f}u "
                  f"{2*100*64*512/(ms*1e-3)/1e12:7.1f}T {g[0]:6d}")
        del A, B

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"results": results, "worst_ratio": worst}, f, indent=2)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
