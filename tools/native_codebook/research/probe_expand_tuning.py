#!/usr/bin/env python3
"""Is `_nc_expand_kernel` tunable, or is 1 TB/s its floor?

Probe 2 measured the expand kernel at 885.7 ms for 6400 tokens across 4.16 M
(row, block) pairs per token — about 29 ps/pair, or ~1.0 TB/s of DRAM traffic
against a 3.34 TB/s ceiling. The kernel is launched with num_warps=4,
num_stages=2, BLOCK=64, none of which is tuned for a pure streaming store.

This sweeps those knobs on a real gate_proj shape and reports the achieved
write+read bandwidth. If the best point is near the DRAM ceiling, the 14.7 %
expand share in the end-to-end profile is a kernel-tuning problem; if it is
flat at 1 TB/s, something structural is wrong and needs a redesign.

Usage:
  CUDA_VISIBLE_DEVICES=4 python probe_expand_tuning.py
"""

import argparse

import torch
import triton


def _load_triton():
    import importlib.util
    import pathlib
    import sys
    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm", here.parents[2].parent):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_tri_ex", q)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("cannot locate native_codebook_triton.py")


def timeit(fn, iters=20):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=17408)
    p.add_argument("--nc", type=int, default=640)
    p.add_argument("--K", type=int, default=256)
    args = p.parse_args()

    m = _load_triton()
    kern = m._nc_expand_kernel
    dev = "cuda"
    rows, nc, K, BW = args.rows, args.nc, args.K, 8
    codes = torch.randint(0, K, (rows, nc, 2), device=dev, dtype=torch.uint8)
    books = torch.randn(nc, 2, K, BW, device=dev, dtype=torch.bfloat16)
    scales = torch.randn(rows, device=dev, dtype=torch.bfloat16)
    cidx = torch.arange(nc, device=dev, dtype=torch.int32)
    out = torch.empty(rows, nc * BW, device=dev, dtype=torch.bfloat16)
    pairs = rows * nc
    # traffic: write out (16 B/pair) + read 2 codewords (32 B sectors/pair)
    #        + read 2 codes (2 B/pair) + scale
    nbytes = pairs * (16 + 32 + 2)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"shape: rows={rows} nc={nc} K={K}  pairs={pairs/1e6:.1f}M")
    print(f"traffic model: {nbytes/1e9:.2f} GB per launch\n")
    print(f"{'BLOCK':>6} {'warps':>6} {'stages':>7} {'ms':>9} {'TB/s':>7} "
          f"{'ps/pair':>8}")

    best = None
    for block in (32, 64, 128, 256, 512):
        for warps in (1, 2, 4, 8, 16):
            for stages in (1, 2, 3):
                def launch():
                    kern[(triton.cdiv(pairs, block),)](
                        codes, books, scales, cidx, out,
                        pairs, nc, K,
                        TOTAL_BLOCKS=nc, BLOCK_W=BW, NUM_TABLES=2,
                        CONTIG=True, BLOCK=block,
                        num_warps=warps, num_stages=stages,
                    )
                try:
                    ms = timeit(launch, 10)
                except Exception as ex:
                    print(f"{block:6d} {warps:6d} {stages:7d}  FAIL {type(ex).__name__}")
                    continue
                tbs = nbytes / (ms * 1e-3) / 1e12
                ps = ms * 1e9 / pairs
                if best is None or ms < best[0]:
                    best = (ms, block, warps, stages, tbs, ps)
                print(f"{block:6d} {warps:6d} {stages:7d} {ms:9.3f} {tbs:7.2f} "
                      f"{ps:8.2f}")

    ms, block, warps, stages, tbs, ps = best
    print(f"\nbest: BLOCK={block} warps={warps} stages={stages} -> "
          f"{ms:.3f} ms, {tbs:.2f} TB/s, {ps:.2f} ps/pair")
    print(f"current default is BLOCK=64 warps=4 stages=2")
    print(f"DRAM ceiling measured in probe 1: 3.34 TB/s")


if __name__ == "__main__":
    main()
