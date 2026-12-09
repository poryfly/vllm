#!/usr/bin/env python3
"""Probe 1: is the decode codebook kernel at a hard ceiling, and which one?

Every optimisation idea for the decode path (restructure the per-block loop,
retune BLOCK_BLOCKS / warps / stages, split-K, SMEM staging, coefficient-domain
LUT) only pays if the kernel is *not* already saturating the resource it is
bound by. This script measures that directly instead of assuming it.

Four independent measurements, selectable with --part:

  a  baseline DRAM and L2 read bandwidth, reusing probe_memory_bw's kernel
     (grid-stride with per-rep rotation so it measures the cache, not L1).
     Establishes the two candidate ceilings.

  b  faithful random gather at the real access pattern: 2 tables x K entries x
     8-wide bf16, 1-byte codes, random entry per (row, block) pair. Run twice,
     once with the codebook L2-resident (one projection: 5.24 MB) and once at
     whole-model size (699 MB). The ratio says whether the real kernel already
     enjoys L2 reuse or streams from DRAM.

  c  knob sweep over the *real* `_nc_group_kernel` on a real projection shape:
     BLOCK_BLOCKS, num_warps, num_stages, and CTA count. If every point lands
     within a few percent of the best, the kernel is bandwidth-bound and loop
     restructuring cannot help.

  d  bytes-per-pair floor: the same gather with the sector-amplification term
     removed by giving each pair 32 B of contiguous data instead of a 16 B
     random read. This isolates how much of the 64 B/pair cost is format
     (16 B codeword) versus access granularity (32 B sector).

Reference geometry (Qwen3.8-27B, from the converted checkpoint):
  - sum(out * nc) = 723.5 M pairs/token at 20 %, 1095.8 M at 30 %
  - sum(nc) = 50,048 blocks at 20 %, 85,376 at 30 %
  - 67 shards of (K=256, nc=640) carry 1.07 M of the 1.51 M rows
  - one projection's codebook = 640 * 2 * 256 * 8 * 2 B = 5.24 MB

Usage:
  CUDA_VISIBLE_DEVICES=4 python probe_decode_ceiling.py --part all
  CUDA_VISIBLE_DEVICES=4 python probe_decode_ceiling.py --part b --json-out b.json
"""

import argparse
import json

import torch
import triton
import triton.language as tl

BW = 8          # block width, fixed by the format


# ---------------------------------------------------------------------------
# Part a: DRAM / L2 read bandwidth (same kernel as probe_memory_bw.py)
# ---------------------------------------------------------------------------

@triton.jit
def _read_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr, GRID: tl.constexpr,
                 REPS: tl.constexpr):
    """Sequential stream, repeated in-kernel so launch cost amortizes.

    `cache_modifier=".cg"` bypasses L1. Without it a program re-reads its own
    slice from L1 and the probe reports above the DRAM ceiling (measured: 8.7
    TB/s for a 128 MB buffer on a 3.6 TB/s part), which silently invalidates
    every ratio derived from it.

    Start offsets rotate by a stride coprime with GRID so consecutive reps do
    not all begin on the same cache-line boundary.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    step = GRID * BLOCK
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for r in tl.static_range(REPS):
        start = ((pid * 7919 + r * 131) % GRID) * BLOCK
        for off in tl.range(start, n, step):
            acc += tl.load(x_ptr + off + lane, cache_modifier=".cg")
    tl.store(out_ptr + pid * BLOCK + lane, acc)


def measure_bw(size_mb, grid, reps, block=256, iters=15):
    """All points use the same BLOCK, so codegen is identical across the sweep.

    Letting the block size fall back to fit `n` changes the unrolled width and
    the result stops being comparable (measured: 32 MB at BLOCK=1024 reported
    7.03 TB/s while 40 MB fell back to BLOCK=256 and reported 4.61).
    """
    span = grid * block
    n = (size_mb * 1024 * 1024 // 4) // span * span
    actual_mb = n * 4 / 2**20
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    out = torch.empty(span, device="cuda", dtype=torch.float32)
    nbytes = n * 4 * reps

    def launch():
        _read_kernel[(grid,)](x, out, n, BLOCK=block, GRID=grid, REPS=reps,
                              num_warps=8)

    for _ in range(4):
        launch()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        launch()
    end.record()
    torch.cuda.synchronize()
    secs = start.elapsed_time(end) / 1000.0 / iters
    del x, out
    torch.cuda.empty_cache()
    return nbytes / secs / 1e12, actual_mb


def part_a(args):
    print(f"\n=== P1a: read bandwidth (.cg, launch-amortized, grid={args.grid}) ===")
    print(f"{'buffer MB':>10} {'reps':>6} {'TB/s':>8}")
    rows = []
    sweep = [(8, 128), (16, 96), (24, 96), (32, 64), (40, 64), (48, 48),
             (56, 48), (128, 16), (256, 8), (512, 4), (1024, 2), (2048, 1)]
    for mb, reps in sweep:
        bw, actual = measure_bw(mb, args.grid, reps)
        rows.append((actual, bw))
        print(f"{actual:>10.0f} {reps:>6} {bw:>8.2f}")

    l2 = max(bw for mb, bw in rows if 24 <= mb <= 48)
    dram = min(bw for mb, bw in rows if mb >= 512)
    print(f"\nL2   (peak of 24-48 MB): {l2:.2f} TB/s")
    print(f"DRAM (asymptote >=512) : {dram:.2f} TB/s")
    print(f"R = L2/DRAM            : {l2 / dram:.2f}")
    print("  Note: the L2 figure is a *sequential* ceiling. A random 32 B")
    print("  sector gather cannot reach it; P1b measures that case.")
    return {"l2_tbs": l2, "dram_tbs": dram, "sweep": rows}


# ---------------------------------------------------------------------------
# Part b/d: faithful pair gather
# ---------------------------------------------------------------------------

@triton.jit
def _pair_gather(codes_ptr, books_ptr, out_ptr, num_pairs, nblk,
                 K: tl.constexpr, BWID: tl.constexpr, BLOCK: tl.constexpr,
                 GRID: tl.constexpr):
    """One 2-table codeword pair per (row, block) item — `_nc_group_kernel`'s
    inner body with the x multiply removed.

    Accumulation matches the real kernel: a [BLOCK, BWID] tile reduced once at
    the end. Reducing inside the loop instead costs 1.75x (measured: 25.1 vs
    14.3 ps/pair) and would understate the ceiling.

    Block ids are drawn from a fixed set of `nblk` and wrap, so the working set
    is nblk * 2 * K * BWID * 2 bytes and every CTA shares it.
    nblk=640 => one projection's codebook (5.24 MB) — the real case, since all
    17 K rows of a shard read that shard's 640 blocks.
    nblk=85376 => whole model at once (699 MB), which launch order prevents.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, BWID)
    off = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK, BWID], dtype=tl.float32)
    step = GRID * BLOCK
    for i0 in tl.range(pid * BLOCK, num_pairs, step):
        idx = i0 + off
        mask = idx < num_pairs
        blk = ((i0 // BLOCK) % nblk + off).to(tl.int64)
        base = books_ptr + blk * (2 * K * BWID)
        i64 = idx.to(tl.int64) * 2
        c0 = tl.load(codes_ptr + i64, mask=mask, other=0).to(tl.int32)
        c1 = tl.load(codes_ptr + i64 + 1, mask=mask, other=0).to(tl.int32)
        w = tl.load(base[:, None] + c0[:, None] * BWID + lane[None, :],
                    mask=mask[:, None], other=0.0).to(tl.float32)
        w += tl.load(base[:, None] + (K + c1[:, None]) * BWID + lane[None, :],
                     mask=mask[:, None], other=0.0).to(tl.float32)
        acc += w
    tl.store(out_ptr + pid * BWID + lane, tl.sum(tl.sum(acc, 1), 0))


def pair_gather_ms(num_pairs, nblk, K, block, grid, warps, iters=10):
    codes = torch.randint(0, K, (num_pairs * 2,), device="cuda",
                          dtype=torch.uint8)
    books = torch.randn(nblk * 2 * K * BW, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(grid * BW, device="cuda", dtype=torch.float32)

    def launch():
        _pair_gather[(grid,)](codes, books, out, num_pairs, nblk,
                              K=K, BWID=BW, BLOCK=block, GRID=grid,
                              num_warps=warps)

    for _ in range(3):
        launch()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        launch()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    del codes, books, out
    torch.cuda.empty_cache()
    return ms


def _gather_row(tag, num_pairs, nblk, K, ms):
    """Print and return one row under both byte accountings."""
    logical = num_pairs * (2 * BW * 2 + 2)          # 16 B codeword + 2 B code
    sector = num_pairs * 64                          # 2 x 32 B sectors/pair
    ps = ms * 1e9 / num_pairs
    t_log = logical / (ms * 1e-3) / 1e12
    t_sec = sector / (ms * 1e-3) / 1e12
    ws = nblk * 2 * K * BW * 2
    print(f"  {tag:30} nblk={nblk:>6} ws={ws / 2**20:6.1f} MB "
          f"{ms:8.2f} ms {ps:6.2f} ps/pair  "
          f"logical {t_log:5.2f}  sector {t_sec:5.2f} TB/s")
    return {"tag": tag, "nblk": nblk, "ms": ms, "ps_per_pair": ps,
            "logical_tbs": t_log, "sector_tbs": t_sec}


def part_b(args):
    print("\n=== P1b: faithful 2-table gather, L2-resident vs whole-model codebook ===")
    print("  same pair count on both rows; only the working set differs")
    print(f"  {'case':30} {'':11} {'':15} {'time':>11} {'unit':>12}  "
          f"{'TB/s':>5} {'TB/s':>5}")
    res = []
    pairs = 1095_800_000
    for nblk, tag in [(640, "one projection (L2)"),
                      (85376, "whole model (DRAM)")]:
        ms = pair_gather_ms(pairs, nblk, 256, args.block, args.grid, args.warps)
        res.append(_gather_row(tag, pairs, nblk, 256, ms))

    # Scale to the two real models at the L2-resident working set.
    for pairs2, tag in [(723_500_000, "20% model, 723.5M pairs"),
                        (1095_800_000, "30% model, 1095.8M pairs")]:
        ms = pair_gather_ms(pairs2, 640, 256, args.block, args.grid, args.warps)
        res.append(_gather_row(tag, pairs2, 640, 256, ms))

    l2 = res[0]["sector_tbs"]
    dram = res[1]["sector_tbs"]
    print(f"\n  sector rate L2-resident {l2:.2f} vs streaming {dram:.2f} TB/s "
          f"=> {l2 / dram:.2f}x")
    print("  ratio ~1 => no reuse available, the kernel already streams")
    print("  ratio >1.5 => reuse exists; launch order already exploits it")
    return {"cases": res, "ratio": l2 / dram}


# ---------------------------------------------------------------------------
# Part d: SMEM coefficient-LUT gather throughput
# ---------------------------------------------------------------------------

@triton.jit
def _smem_lut_gather(codes_ptr, lut_ptr, out_ptr, nrows, nc,
                     BB: tl.constexpr, K: tl.constexpr, T: tl.constexpr,
                     RPER: tl.constexpr, REPS: tl.constexpr):
    """Gather 8 B/pair from a block-tile-sized coefficient LUT.

    The decoding identity this tests:

        out[row] = sum_b ( s0[b][c0] + s1[b][c1] )   with s_t[b][c] = <x_b, T_t[b][c]>

    `s` depends only on (block, entry), never on the row, so it can be built
    once per tile and then each pair costs T gathers of 4 B instead of T
    gathers of 32 B sectors. The LUT is BB*T*K*4 B — 16-128 KB here, so it is
    L1/L2 resident and the gather becomes *instruction*-bound, not
    bandwidth-bound. That is the whole point: the real kernel pays L2 bytes,
    this pays index arithmetic.

    REPS repeats the whole row sweep in-kernel so the measurement is not
    dominated by the ~10 us launch floor.
    """
    pid = tl.program_id(0)
    lane_t = tl.arange(0, T)
    acc = tl.zeros([RPER], dtype=tl.float32)
    for r in tl.static_range(REPS):
        row0 = (pid * RPER + r * 4099 * RPER) % nrows
        rows = row0 + tl.arange(0, RPER)
        row_mask = rows < nrows
        for b in range(0, BB):
            base = b * T * K
            c = tl.load(codes_ptr + rows[:, None] * (nc * T)
                        + (b * T + lane_t)[None, :],
                        mask=row_mask[:, None], other=0).to(tl.int32)
            v = tl.load(lut_ptr + base + c, mask=row_mask[:, None], other=0.0)
            acc += tl.sum(v, axis=1)
    tl.store(out_ptr + pid * RPER + tl.arange(0, RPER), acc)


@triton.jit
def _fma_kernel(x_ptr, out_ptr, n, REPS: tl.constexpr, BLOCK: tl.constexpr):
    """fp32 FMA throughput: the cost side of building a coefficient LUT."""
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    a = tl.load(x_ptr + lane)
    b = tl.load(x_ptr + BLOCK + lane)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for _ in tl.static_range(REPS):
        acc = acc * 1.0000001 + a * b
    tl.store(out_ptr + pid * BLOCK + lane, acc)


def part_d(args):
    print("\n=== P1d: coefficient-LUT decode — is 8 B/pair reachable? ===")
    print("  out[row] = sum_b (s0[b][c0] + s1[b][c1]); s_t[b][c] = <x_b, T_t[b][c]>")
    print("  Per pair the kernel reads T x 4 B of coefficients instead of T x 32 B")
    print("  sectors. Full model = 2191.6 M lookups (1095.8 M pairs x T=2).")
    print("  Reference: the real kernel does 20.3 ms at 30 % / 15.63 ms at 20 %.\n")
    print("  Work volume is the real 30 % model (2191.6 M lookups) so the")
    print("  measurement is bandwidth-bound, not launch-bound.\n")

    rows = args.rows               # 17408 = one gate_proj
    nc, K, T = 640, 256, 2
    RPER = 256
    REPS = 64
    total_lookups = 2_191_600_000
    grid = (rows + RPER - 1) // RPER
    results = []
    print(f"  {'tile BB':>8} {'lut KB':>7} {'grid':>5} {'ms':>8} "
          f"{'Glk/s':>8} {'TB/s':>6} {'full ms':>8}")
    for BB in (4, 8, 16, 32, 64):
        lut = torch.randn(BB * T * K, device="cuda", dtype=torch.float32)
        codes = torch.randint(0, K, (rows, nc * T), device="cuda",
                              dtype=torch.uint8)
        out = torch.empty(grid * RPER, device="cuda", dtype=torch.float32)

        def launch():
            _smem_lut_gather[(grid,)](codes, lut, out, rows, BB,
                                      BB=BB, K=K, T=T, RPER=RPER, REPS=REPS,
                                      num_warps=4)

        for _ in range(3):
            launch()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(20):
            launch()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / 20

        lookups = rows * BB * T * REPS
        glk = lookups / (ms * 1e-3) / 1e9
        tbs = lookups * 4 / (ms * 1e-3) / 1e12
        full_ms = total_lookups / (glk * 1e9) * 1e3
        print(f"  {BB:>8} {BB * T * K * 4 / 1024:7.0f} {grid:5d} {ms:8.3f} "
              f"{glk:8.1f} {tbs:6.2f} {full_ms:8.2f}")
        results.append({"BB": BB, "ms": ms, "glookup_s": glk, "tbs": tbs,
                        "full_ms": full_ms})
        del lut, codes, out
        torch.cuda.empty_cache()

    # Price the rebuild side: LUT entries per tile = BB*T*K, each 8 MACs.
    # A CTA covers RPER rows x BB blocks x T = RPER*BB*T lookups.
    print("\n  rebuild cost (each LUT entry is one 8-MAC dot with x_b):")
    x = torch.randn(2 * 1024, device="cuda", dtype=torch.float32)
    fo = torch.empty(1024 * 1024, device="cuda", dtype=torch.float32)
    reps = 1000

    def flaunch():
        _fma_kernel[(1024,)](x, fo, 2048, REPS=reps, BLOCK=1024, num_warps=4)

    for _ in range(3):
        flaunch()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(20):
        flaunch()
    end.record()
    torch.cuda.synchronize()
    fms = start.elapsed_time(end) / 20
    flops = 1024 * 1024 * reps * 2
    tflops = flops / (fms * 1e-3) / 1e12
    print(f"  fp32 FMA throughput: {tflops:.1f} TFLOP/s")
    print(f"  {'tile BB':>8} {'RPER':>6} {'MAC/lookup':>11} {'rebuild ms':>11}")
    for r in results:
        for rper in (64, 256):
            macs = r["BB"] * T * K * 8
            look = rper * r["BB"] * T
            ratio = macs / look
            rebuild_ms = 2191_600_000 * ratio * 2 / (tflops * 1e12) * 1e3
            print(f"  {r['BB']:>8} {rper:>6} {ratio:11.1f} {rebuild_ms:11.2f}")

    best = min(r["full_ms"] for r in results)
    print(f"\n  best gather-only 30 % extrapolation: {best:.1f} ms "
          f"vs 20.3 ms measured for the real kernel")
    return {"results": results, "best_full_ms": best, "fp32_tflops": tflops}


# ---------------------------------------------------------------------------
# Part c: knob sweep on the real kernel
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Part c: knob sweep on the real kernel
# ---------------------------------------------------------------------------

def _build_real_layer(rows, nc, K, bw=BW, in_features=5120):
    """A real-shaped single-shard group: gate_proj of one layer.

    Every index tensor is sized to what the kernel actually reads — `nc` entries
    for `coded_block_indices`, one entry each for the per-shard bases. Passing
    1-element dummies instead makes the kernel read out of bounds and scatter
    its stores, which measured 47x slow and resembled a bandwidth result.
    """
    dev = "cuda"
    codes = torch.randint(0, K, (rows, nc, 2), device=dev, dtype=torch.uint8)
    books = torch.randn(nc, 2, K, bw, device=dev, dtype=torch.bfloat16)
    scales = torch.randn(rows, device=dev, dtype=torch.bfloat16)
    cidx = torch.arange(nc, device=dev, dtype=torch.int32)
    zero1 = torch.zeros(1, device=dev, dtype=torch.int32)
    ph_bf = torch.zeros(1, device=dev, dtype=torch.bfloat16)
    x = torch.randn(1, in_features, device=dev, dtype=torch.bfloat16)
    out = torch.empty(1, rows, device=dev, dtype=torch.bfloat16)
    return dict(x=x, codes=codes, books=books, scales=scales, cidx=cidx,
                zero1=zero1, ph_bf=ph_bf, out=out)


_TRITON_MOD = None


def _load_triton_module():
    """Load `native_codebook_triton.py` standalone, once.

    `import vllm...` pulls in `vllm._C_stable_libtorch`, which only exists in a
    built tree; this repo's copy is not built. The Triton module imports
    nothing but torch and triton, so it loads directly — same approach as
    microbench_block_width.py.

    The result is cached: reloading per launch builds a new JITFunction and
    recompiles on every iteration, which measured 31 ms of host time per launch
    and made every ps/pair number in this file meaningless.
    """
    global _TRITON_MOD
    if _TRITON_MOD is not None:
        return _TRITON_MOD
    import importlib.util
    import pathlib
    import sys

    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm",
                 here.parents[2].parent):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_triton_pr", q)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            _TRITON_MOD = mod
            return mod
    raise SystemExit(f"cannot locate native_codebook_triton.py from {here}")


def _launch_real(L, rows, nc, K, blk_blocks, warps, stages):
    """Call `_nc_group_kernel` directly with explicit knobs."""
    _nc_group_kernel = _load_triton_module()._nc_group_kernel
    zero1 = L["zero1"]
    _nc_group_kernel[(rows, 1, 1)](
        L["x"], L["codes"], L["books"], L["scales"], L["cidx"],
        L["ph_bf"], zero1,
        zero1, zero1, zero1, zero1,
        L["ph_bf"], L["out"], L["ph_bf"],
        in_features=L["x"].shape[1],
        total_rows=rows,
        total_out=rows,
        num_coded_blocks=nc,
        K=K,
        num_dense_blocks=0,
        NUM_SHARDS=1,
        NUM_TABLES=2,
        SPLIT=1,
        HAS_DENSE=False,
        HAS_BIAS=False,
        BLOCK_BLOCKS=blk_blocks,
        BLOCK_W=BW,
        GROUP_SIZE=1,
        num_warps=warps,
        num_stages=stages,
    )


def _time(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def part_c(args):
    print("\n=== P1c: knob sweep on the real `_nc_group_kernel` ===")
    rows, nc, K = args.rows, 640, 256
    L = _build_real_layer(rows, nc, K)
    pairs = rows * nc
    base = (64, 4, 2)

    def run(bb, w, s):
        ms = _time(lambda: _launch_real(L, rows, nc, K, bb, w, s), 20)
        return ms, ms * 1e9 / pairs

    ms0, ps0 = run(*base)
    print(f"  reference: ({rows} rows, nc={nc}, K={K}) "
          f"BLOCK_BLOCKS=64 warps=4 stages=2 -> {ms0:.3f} ms, {ps0:.2f} ps/pair, "
          f"{pairs * 64 / (ms0 * 1e-3) / 1e12:.2f} TB/s(sector)")

    results = []
    print(f"\n  {'knob':>18} {'ms':>9} {'ps/pair':>9} {'vs ref':>8}")
    for bb in (16, 32, 64, 128, 256):
        if bb > nc:
            continue
        ms, ps = run(bb, 4, 2)
        results.append(("BLOCK_BLOCKS=%d" % bb, ms, ps))
        print(f"  {'BLOCK_BLOCKS=%d' % bb:>18} {ms:9.3f} {ps:9.2f} "
              f"{ms / ms0:8.3f}")
    for w in (2, 8):
        ms, ps = run(64, w, 2)
        results.append(("warps=%d" % w, ms, ps))
        print(f"  {'num_warps=%d' % w:>18} {ms:9.3f} {ps:9.2f} {ms / ms0:8.3f}")
    for s in (1, 3, 4):
        ms, ps = run(64, 4, s)
        results.append(("stages=%d" % s, ms, ps))
        print(f"  {'num_stages=%d' % s:>18} {ms:9.3f} {ps:9.2f} {ms / ms0:8.3f}")

    # CTA-count scaling. 17408 rows at nc=640 is 11.1 M pairs per launch, which
    # at 14.3 ps/pair should take 0.16 ms — a third of the ~0.48 ms launch
    # floor. So this measures launch overhead, not bandwidth; it is reported to
    # show that *per-launch* granularity is not the lever.
    print("\n  CTA-count scaling (same total work, grid = rows):")
    print(f"  {'rows':>8} {'grid':>7} {'ms':>8} {'launch floor?':>14}")
    for r in (1088, 2176, 4352, 8704, 17408):
        Lr = _build_real_layer(r, nc, K)
        ms = _time(lambda: _launch_real(Lr, r, nc, K, 64, 4, 2), 20)
        ideal = r * nc * 14.3e-12 * 1e3
        print(f"  {r:>8} {r:>7} {ms:8.3f}   ideal {ideal:.3f} ms")
        del Lr
        torch.cuda.empty_cache()

    spread = max(r[2] for r in results) / min(r[2] for r in results)
    print(f"\n  best/worst ps-per-pair spread over knobs: {spread:.2f}x")
    print("  <1.10 => bandwidth-bound, loop restructuring has no room")
    print("  >1.25 => latency-bound, real headroom exists")
    del L
    return {"reference_ms": ms0, "reference_ps": ps0,
            "sweep": [{"knob": k, "ms": m, "ps": p} for k, m, p in results],
            "spread": spread}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", default="all", help="a,b,c,d or all")
    p.add_argument("--grid", type=int, default=8192)
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--warps", type=int, default=4)
    p.add_argument("--rows", type=int, default=17408,
                   help="output rows for the real-kernel sweep (gate_proj=17408)")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}  SM={props.multi_processor_count}  "
          f"L2={getattr(props, 'L2_cache_size', 0) / 2**20:.0f} MB  "
          f"clock={props.clock_rate / 1e6:.0f} MHz")

    parts = args.part.split(",") if args.part != "all" else ["a", "b", "c", "d"]
    out = {"gpu": props.name, "sm": props.multi_processor_count}
    fns = {"a": part_a, "b": part_b, "c": part_c, "d": part_d}
    for k in parts:
        out[k] = fns[k](args)
        torch.cuda.empty_cache()

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
