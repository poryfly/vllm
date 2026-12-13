#!/usr/bin/env python3
"""Local (per-projection) coefficient-domain LUT probe (task 4.1).

Fixes vs the archived `probe_lut_gemv.py`:

1. **Per-projection buffer reuse** (design D5): one LUT buffer
   (`nc * 2 * K * 4 B`) is allocated per geometry and reused for every
   build+gather cycle — never a whole-model LUT resident at once.
2. **Real geometries incl. K=128**: gate/up (17408x640, K=256, 80 projs),
   down (5120x2176, K=256, 11), and the K=128 k_proj geometry (1024x640).
3. **Configurable tile/warp/stage**: `--block-e`, `--block-blocks`,
   `--warps-build`, `--warps-gather`, `--stages` sweep the knobs the old
   probe hard-coded.
4. **Per-element error statistics**: max / mean / p99 abs error and ULP
   against BOTH the decoded-weight reference and the production group GEMV.
5. **Buffer boundary checks**: outputs pre-filled with a NaN sentinel;
   every run asserts full overwrite (no OOB store, no unwritten element)
   before any timing is trusted.

The LUT depends on x (activations), so it is rebuilt every decode step per
projection: this probe times build, gather, and the full path separately.

Usage (GPU 4/5, exclusive):
  CUDA_VISIBLE_DEVICES=4 python probe_lut_local.py --json-out lut.json
  CUDA_VISIBLE_DEVICES=4 python probe_lut_local.py --block-e 32 --warps-gather 8
"""

import argparse
import importlib.util
import statistics
import json
import pathlib
import sys

import torch
import triton
import triton.language as tl

GEOMETRIES = [
    ("gate/up", 17408, 640, 5120, 80, 256),
    ("down", 5120, 2176, 17408, 11, 256),
    ("k_proj_K128", 1024, 640, 5120, 2, 128),
]
TOTAL_PAIRS = 1_095_760_384


def _load():
    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm",
                 here.parents[2].parent):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_lut_local", q)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("cannot locate native_codebook_triton.py")


def make_shard(rows, nc, K, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return {
        "codes": torch.randint(0, K, (rows, nc, 2), device="cuda",
                               dtype=torch.uint8, generator=g),
        "codebooks": torch.randn(nc, 2, K, 8, device="cuda",
                                 dtype=torch.bfloat16, generator=g) * 0.05,
        "scales": torch.rand(rows, device="cuda", dtype=torch.bfloat16,
                             generator=g) + 0.5,
        "coded_block_indices": torch.arange(nc, device="cuda",
                                            dtype=torch.int32),
    }


@triton.jit
def _lut_build(x_ptr, books_ptr, cidx_ptr, lut_ptr, K,
               BLOCK_W: tl.constexpr, BLOCK_E: tl.constexpr):
    blk = tl.program_id(0)
    col = tl.load(cidx_ptr + blk).to(tl.int32)
    lane = tl.arange(0, BLOCK_W)
    x = tl.load(x_ptr + col * BLOCK_W + lane).to(tl.float32)
    for e0 in range(0, K, BLOCK_E):
        e = e0 + tl.arange(0, BLOCK_E)
        em = e < K
        base = books_ptr + blk * 2 * K * BLOCK_W
        t0 = tl.load(base + e[:, None] * BLOCK_W + lane[None, :],
                     mask=em[:, None], other=0.).to(tl.float32)
        t1 = tl.load(base + (K + e[:, None]) * BLOCK_W + lane[None, :],
                     mask=em[:, None], other=0.).to(tl.float32)
        tl.store(lut_ptr + blk * 2 * K + e, tl.sum(t0 * x[None, :], 1), mask=em)
        tl.store(lut_ptr + blk * 2 * K + K + e, tl.sum(t1 * x[None, :], 1),
                 mask=em)


@triton.jit
def _lut_gather(codes_ptr, lut_ptr, scales_ptr, out_ptr, nc, K,
                BLOCK_BLOCKS: tl.constexpr, NUM_TABLES: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros([BLOCK_BLOCKS], dtype=tl.float32)
    for b0 in range(0, nc, BLOCK_BLOCKS):
        offs = b0 + tl.arange(0, BLOCK_BLOCKS)
        mask = offs < nc
        c0 = tl.load(codes_ptr + row * nc * NUM_TABLES + offs * NUM_TABLES,
                     mask=mask, other=0).to(tl.int32)
        c1 = tl.load(codes_ptr + row * nc * NUM_TABLES + offs * NUM_TABLES + 1,
                     mask=mask, other=0).to(tl.int32)
        base = lut_ptr + offs * NUM_TABLES * K
        s0 = tl.load(base + c0, mask=mask, other=0.)
        s1 = tl.load(base + K + c1, mask=mask, other=0.)
        acc += s0 + s1
    dot = tl.sum(acc, axis=0)
    scale = tl.load(scales_ptr + row).to(tl.float32)
    tl.store(out_ptr + row, (dot * scale).to(tl.bfloat16))


def build_group(shard, rows):
    def i32(vals):
        return torch.tensor(vals, device="cuda", dtype=torch.int32)
    return {
        "codes": shard["codes"], "codebooks": shard["codebooks"],
        "scales": shard["scales"],
        "coded_block_indices": shard["coded_block_indices"],
        "dense_values": None, "dense_block_indices": None,
        "num_coded_blocks": shard["codes"].shape[1],
        "num_dense_blocks": 0, "num_shards": 1, "has_dense": False,
        "total_rows": rows, "K": shard["codebooks"].shape[2],
        "row_offsets": i32([0]), "row_ends": i32([rows]),
        "blk_bases": i32([0]), "dense_blk_bases": i32([0]),
        "col_starts": i32([0]), "col_ends": i32([rows]),
    }


def time_launch(fn, warm=3, reps=20):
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


def time_graph(fn, reps=20):
    """CUDA-graph capture + replay timing (deployment-representative)."""
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(reps):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def error_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a.float() - b.float()).abs()
    return {"max": d.max().item(), "mean": d.mean().item(),
            "p99": torch.quantile(d.float().flatten().float().float(), 0.99).item()
            if d.numel() < 2**24 else d.max().item()}


def run_geometry(m, label, rows, nc, inf, cnt, K, cfg):
    shard = make_shard(rows, nc, K)
    x = torch.randn(1, inf, device="cuda", dtype=torch.bfloat16)
    out = torch.full((1, rows), float("nan"), device="cuda",
                     dtype=torch.bfloat16)
    # Per-projection reused temp: LUT fp32 + gather scratch live only within
    # this projection's lifecycle (design D5).
    lut = torch.full((nc * 2 * K,), float("nan"), device="cuda",
                     dtype=torch.float32)
    assert lut.numel() * 4 >= nc * 2 * K
    group = build_group(shard, rows)

    be, bb = cfg["block_e"], cfg["block_blocks"]
    wb, wg, st = cfg["warps_build"], cfg["warps_gather"], cfg["stages"]

    def lut_path():
        _lut_build[(nc,)](x[0], shard["codebooks"],
                          shard["coded_block_indices"], lut, K,
                          BLOCK_W=8, BLOCK_E=be, num_warps=wb,
                          num_stages=st)
        _lut_gather[(rows,)](shard["codes"], lut, shard["scales"], out[0],
                             nc, K, BLOCK_BLOCKS=bb, NUM_TABLES=2,
                             num_warps=wg, num_stages=st)

    def build_only():
        _lut_build[(nc,)](x[0], shard["codebooks"],
                          shard["coded_block_indices"], lut, K,
                          BLOCK_W=8, BLOCK_E=be, num_warps=wb,
                          num_stages=st)

    def gather_only():
        _lut_gather[(rows,)](shard["codes"], lut, shard["scales"], out[0],
                             nc, K, BLOCK_BLOCKS=bb, NUM_TABLES=2,
                             num_warps=wg, num_stages=st)

    def group_path():
        m.native_codebook_group_gemv(x, group, out, group_size=1)

    # Sentinel / boundary checks before timing anything.
    lut.fill_(float("nan"))
    out.fill_(float("nan"))
    lut_path()
    torch.cuda.synchronize()
    nans_lut = torch.isnan(lut).sum().item()
    nans_out = torch.isnan(out).sum().item()
    assert nans_lut == 0, f"{label}: LUT left {nans_lut} NaN — store incomplete/OOB"
    assert nans_out == 0, f"{label}: out left {nans_out} NaN — gather incomplete/OOB"

    # References.
    cb = shard["codebooks"].float()
    block_idx = torch.arange(nc, device="cuda")
    w = (cb[:, 0][block_idx, shard["codes"][:, :, 0].long()]
         + cb[:, 1][block_idx, shard["codes"][:, :, 1].long()])
    w = w.reshape(rows, -1) * shard["scales"][:, None].float()
    ref = (w @ x[0].float()).bfloat16()

    group_path()
    torch.cuda.synchronize()
    out_group = out.clone()
    lut_path()
    torch.cuda.synchronize()
    out_lut = out.clone()
    stats_ref = error_stats(out_lut, ref)
    stats_group = error_stats(out_lut, out_group)
    ulp = float(ref.abs().max()) * 2 ** -8

    # Task 4.2: measure under CUDA-graph replay (deployment path), plus an
    # eager cross-check; three alternating rounds each (median).
    t_lut = statistics.median([time_graph(lut_path) for _ in range(3)])
    t_build = statistics.median([time_graph(build_only) for _ in range(3)])
    t_gather = statistics.median([time_graph(gather_only) for _ in range(3)])
    t_group = statistics.median([time_graph(group_path) for _ in range(3)])
    t_lut_eager = time_launch(lut_path)
    t_group_eager = time_launch(group_path)

    print(f"  {label:14s} LUT {t_lut:6.3f} ms (build {t_build:6.3f} + "
          f"gather {t_gather:6.3f})  group {t_group:6.3f} ms  "
          f"ratio {t_lut/t_group:5.2f}x  [graph replay; eager lut "
          f"{t_lut_eager:.3f} / group {t_group_eager:.3f}]")
    print(f"    err vs ref: max {stats_ref['max']:.2e} mean {stats_ref['mean']:.2e} "
          f"p99 {stats_ref['p99']:.2e} ({stats_ref['max']/ulp:.2f} ULP); "
          f"vs group: max {stats_group['max']:.2e} ({stats_group['max']/ulp:.2f} ULP)")

    return {"label": label, "rows": rows, "nc": nc, "K": K, "count": cnt,
            "config": cfg, "lut_ms": t_lut, "build_ms": t_build,
            "gather_ms": t_gather, "group_ms": t_group,
            "lut_ms_eager": t_lut_eager, "group_ms_eager": t_group_eager,
            "ratio": t_lut / t_group,
            "err_vs_ref": stats_ref, "err_vs_group": stats_group,
            "err_vs_ref_ulp": stats_ref["max"] / ulp,
            "err_vs_group_ulp": stats_group["max"] / ulp,
            "sentinel_checks": "passed"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json-out", default=None)
    p.add_argument("--block-e", type=int, default=64)
    p.add_argument("--block-blocks", type=int, default=64)
    p.add_argument("--warps-build", type=int, default=2)
    p.add_argument("--warps-gather", type=int, default=4)
    p.add_argument("--stages", type=int, default=1)
    p.add_argument("--reps", type=int, default=20)
    args = p.parse_args()
    cfg = {"block_e": args.block_e, "block_blocks": args.block_blocks,
           "warps_build": args.warps_build,
           "warps_gather": args.warps_gather, "stages": args.stages}
    torch.cuda.init()
    free, total = torch.cuda.mem_get_info()
    import os
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    print(f"GPU: {torch.cuda.get_device_name(0)} "
          f"(CUDA_VISIBLE_DEVICES={visible}) free {free/2**30:.1f} GiB")
    assert visible in ("4", "5"), "must run pinned to GPU 4 or 5 (rule A0)"
    if total - free > 4 * 2**30:
        raise SystemExit("GPU not idle (methodology A0)")
    m = _load()

    results = []
    for label, rows, nc, inf, cnt, K in GEOMETRIES:
        results.append(run_geometry(m, label, rows, nc, inf, cnt, K, cfg))

    tot_lut = sum(r["lut_ms"] * r["count"] for r in results)
    tot_group = sum(r["group_ms"] * r["count"] for r in results)
    print(f"\nwhole-model estimate: LUT {tot_lut:.2f} ms  group {tot_group:.2f} ms "
          f"ratio {tot_lut/tot_group:.2f}x")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"config": cfg, "results": results,
                       "total_lut_ms": tot_lut,
                       "total_group_ms": tot_group}, f, indent=2)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
