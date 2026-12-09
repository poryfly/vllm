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

Usage:
  CUDA_VISIBLE_DEVICES=5 python probe_expand_floor.py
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
        tl.store(out_ptr + pid, tl.sum(tl.sum(w.to(tl.float32), 1), 0))
    else:
        for i in tl.static_range(BW):
            tl.store(out_ptr + pair * BW + i, w[:, i], mask=mask)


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


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    torch.cuda.init()
    m = _load()
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    rows, nc, K, in_f = 17408, 640, 256, 5120
    g = torch.Generator(device="cuda").manual_seed(0)
    codes = torch.randint(0, K, (rows, nc, 2), device="cuda",
                          dtype=torch.uint8, generator=g)
    books = torch.randn(nc, 2, K, 8, device="cuda", dtype=torch.bfloat16,
                        generator=g) * 0.05
    sc = torch.rand(rows, device="cuda", dtype=torch.bfloat16,
                    generator=g) + 0.5
    cidx = torch.arange(nc, device="cuda", dtype=torch.int32)
    w = torch.empty(rows, in_f, device="cuda", dtype=torch.bfloat16)
    n_pairs = rows * nc
    wbytes = rows * in_f * 2
    cbytes = rows * nc * 2

    shipped = timeit(lambda: m.native_codebook_expand_weight(
        codes, books, sc, cidx, None, None, w, contiguous=True))
    print(f"shipped expand {shipped * 1e3:.1f} us  "
          f"{wbytes / (shipped * 1e-3) / 1e9:.0f} GB/s  "
          f"{shipped * 1e12 / n_pairs:.2f} ps/pair\n")

    # Is the store alone already most of the cost?
    print(f"  {'mode':<16} {'BLOCK':>6} {'w':>2} {'us':>8} {'GB/s':>7} {'note'}")
    for mode, name in ((2, "store only"), (1, "gather only"),
                       (0, "gather+store")):
        best = None
        for block in (64, 128, 256, 512):
            for warps in (1, 2, 4, 8):
                grid = (triton.cdiv(n_pairs, block),)
                o = torch.empty(max(grid[0], 1) * 8, device="cuda",
                                dtype=torch.bfloat16)

                def f():
                    _expand_v[grid](codes.view(-1), books, sc, o, n_pairs, nc,
                                    K=K, NT=2, BW=8, BLOCK=block, MODE=mode,
                                    num_warps=warps, num_stages=1)

                try:
                    f()
                    torch.cuda.synchronize()
                except Exception:
                    continue
                t = timeit(f)
                if mode == 1:
                    continue           # gather-only is not comparable by bytes
                if best is None or t < best[0]:
                    best = (t, block, warps)
        if best:
            t, block, warps = best
            print(f"  {name:<16} {block:6d} {warps:2d} {t * 1e3:8.1f} "
                  f"{wbytes / (t * 1e-3) / 1e9:7.0f}  best of 16")

    print("\n  gather-only across knobs (not byte-comparable, time only):")
    for block in (128, 256, 512):
        for warps in (2, 4):
            grid = (triton.cdiv(n_pairs, block),)
            o = torch.empty(max(grid[0], 1) * 8, device="cuda",
                            dtype=torch.bfloat16)

            def f():
                _expand_v[grid](codes.view(-1), books, sc, o, n_pairs, nc,
                                K=K, NT=2, BW=8, BLOCK=block, MODE=1,
                                num_warps=warps, num_stages=1)

            f()
            torch.cuda.synchronize()
            t = timeit(f)
            print(f"    BLOCK={block:4d} w={warps}  {t * 1e3:7.1f} us  "
                  f"{t * 1e12 / n_pairs:5.2f} ps/pair")


if __name__ == "__main__":
    main()
