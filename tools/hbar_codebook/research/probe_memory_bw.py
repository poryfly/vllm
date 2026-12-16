#!/usr/bin/env python3
"""Measure DRAM and L2 read bandwidth with a large grid, and report R = L2/DRAM.

Small grids measure launch overhead instead of bandwidth: a 512-CTA kernel over a
2 MB buffer returns the same 10 us regardless of size. The grid here is 8192 CTAs
and every program streams a contiguous slice, so the number is a real ceiling.

Usage:
  python probe_memory_bw.py            # default buffer sweep
"""

import argparse

import torch
import triton
import triton.language as tl


@triton.jit
def _read_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr, GRID: tl.constexpr,
                 REPS: tl.constexpr):
    """Grid-stride stream: every program walks the whole buffer each rep.

    A per-program contiguous slice would be re-read from L1 across reps (a 32 MB
    buffer over 8192 CTAs is 4 KB per CTA), which measures L1, not DRAM/L2.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    step = GRID * BLOCK
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for r in tl.static_range(REPS):
        # Rotate each program's starting offset per rep. Without this a program
        # re-reads its own slice from L1 across reps (4-64 KB), which measures
        # L1 and reports bandwidth above the GPU's physical DRAM ceiling.
        start = ((pid + r) % GRID) * BLOCK
        for off in tl.range(start, n, step):
            acc += tl.load(x_ptr + off + lane)
    tl.store(out_ptr + pid, tl.sum(acc))


def measure(size_mb: int, grid: int, reps: int, iters: int = 20):
    n = size_mb * 1024 * 1024 // 4
    assert n % grid == 0, (n, grid)
    share = n // grid
    block = 1
    while block * 2 <= min(1024, share) and share % (block * 2) == 0:
        block *= 2
    assert n % (grid * block) == 0, (n, grid, block)
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty(grid, device="cuda", dtype=torch.float32)
    nbytes = n * 4 * reps

    def launch():
        _read_kernel[(grid,)](x, out, n, BLOCK=block, GRID=grid, REPS=reps)

    for _ in range(5):
        launch()
    torch.cuda.synchronize()

    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        launch()
    end.record()
    torch.cuda.synchronize()
    secs = start.elapsed_time(end) / 1000.0 / iters
    return nbytes / secs / 1e12


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--grid", type=int, default=8192)
    p.add_argument("--iters", type=int, default=20)
    args = p.parse_args()

    print(f"GPU: {torch.cuda.get_device_name(0)}  grid={args.grid}")
    print(f"{'buffer MB':>10} {'reps':>6} {'TB/s':>8}")
    rows = []
    for mb, reps in [(8, 384), (16, 192), (32, 96), (48, 64),
                     (128, 32), (256, 16), (512, 8), (1024, 4)]:
        bw = measure(mb, args.grid, reps, args.iters)
        rows.append((mb, bw))
        print(f"{mb:>10} {reps:>6} {bw:>8.2f}")

    l2 = max(bw for mb, bw in rows if mb <= 32)
    dram = min(bw for mb, bw in rows if mb >= 128)
    print(f"\nL2   (<=32 MB) : {l2:.2f} TB/s")
    print(f"DRAM (>=128 MB): {dram:.2f} TB/s")
    print(f"R = L2/DRAM    : {l2 / dram:.2f}")


if __name__ == "__main__":
    main()
