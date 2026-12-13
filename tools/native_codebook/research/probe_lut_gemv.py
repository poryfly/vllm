#!/usr/bin/env python3
"""Prototype: coefficient-domain LUT for the batch=1 codebook GEMV.

Current path (`_nc_group_kernel`): per (row, block) pair it reads 2 codes and
gathers 2 bf16 table entries (32 B logical) and dots them with the 8-wide x
slice. The LUT variant precomputes per (block, table, entry) the scalar
s = <x_block, T[entry]> and then each pair reads 2 fp32 coefficients (8 B).
The LUT depends on x, so it is rebuilt per step per projection; build cost is
nc * 2 * K * 8 MACs (~3% of the projection's own dot work) and the LUT itself
is nc * 2 * K * 4 B (1.3 MB for gate/up) which stays L2-resident.

This probe is the go/no-go for integration: it measures, per real geometry at
batch=1, (a) numerics of the LUT path vs the decoded-weight reference and the
production kernel, (b) build+gather time vs the production group GEMV, and
(c) the whole-model estimate weighted by the checkpoint's geometry shares.

Usage:
  CUDA_VISIBLE_DEVICES=4 python probe_lut_gemv.py
  CUDA_VISIBLE_DEVICES=4 python probe_lut_gemv.py --json-out lut.json
"""

import argparse
import importlib.util
import json
import pathlib
import sys

import torch
import triton
import triton.language as tl

# (label, rows, nc, in_features, tensor count) — checkpoint geometries and
# pair shares (sum = 1095.76M pairs), same weighting as probe_fused_batch_sweep.
GEOMETRIES = [
    ("gate/up  17408x640 ", 17408, 640, 5120, 80),
    ("down      5120x2176", 5120, 2176, 17408, 11),
    ("attn_qkv 10240x640 ", 10240, 640, 5120, 5),
    ("attn_out 12288x640 ", 12288, 640, 5120, 4),
    ("attn_z    6144x640 ", 6144, 640, 5120, 4),
    ("qkv_small 1024x640 ", 1024, 640, 5120, 3),
]
TOTAL_PAIRS = 1095_760_384


def _load():
    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm",
                 here.parents[2].parent):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_lut_probe", q)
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
    """One program per block: s[t][e] = <x_block, T_t[e]> for all entries."""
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
    """One program per output row (batch=1): accumulate 2 fp32 coeffs/pair."""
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


def time_launch(fn, warm=3, reps=10):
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


def run_geometry(m, label, rows, nc, inf, cnt, K=256):
    shard = make_shard(rows, nc, K)
    x = torch.randn(1, inf, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(1, rows, device="cuda", dtype=torch.bfloat16)
    lut = torch.empty(nc * 2 * K, device="cuda", dtype=torch.float32)
    group = build_group(shard, rows)

    def lut_path():
        _lut_build[(nc,)](x[0], shard["codebooks"],
                          shard["coded_block_indices"], lut, K,
                          BLOCK_W=8, BLOCK_E=64, num_warps=2)
        _lut_gather[(rows,)](shard["codes"], lut, shard["scales"], out[0],
                             nc, K, BLOCK_BLOCKS=64, NUM_TABLES=2,
                             num_warps=4)

    def build_only():
        _lut_build[(nc,)](x[0], shard["codebooks"],
                          shard["coded_block_indices"], lut, K,
                          BLOCK_W=8, BLOCK_E=64, num_warps=2)

    def gather_only():
        _lut_gather[(rows,)](shard["codes"], lut, shard["scales"], out[0],
                             nc, K, BLOCK_BLOCKS=64, NUM_TABLES=2,
                             num_warps=4)

    def group_path():
        m.native_codebook_group_gemv(x, group, out, group_size=1)

    # Reference: decoded weights @ x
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
    d_group = (out_group.float() - ref.float()).abs().max().item()
    d_lut = (out_lut.float() - ref.float()).abs().max().item()
    d_pair = (out_lut.float() - out_group.float()).abs().max().item()
    ulp = float(ref.abs().max()) * 2 ** -8

    t_lut, t_build, t_gather = (time_launch(lut_path), time_launch(build_only),
                                time_launch(gather_only))
    t_group = time_launch(group_path)

    print(f"  {label}  LUT {t_lut:6.3f} ms (build {t_build:6.3f} + "
          f"gather {t_gather:6.3f})   group {t_group:6.3f} ms   "
          f"ratio {t_lut/t_group:5.2f}x")
    print(f"    max|d| vs ref: group {d_group:.3e}  lut {d_lut:.3e}   "
          f"lut-vs-group {d_pair:.3e} ({d_pair/ulp:.1f} ULP)")
    return {"label": label.strip(), "rows": rows, "nc": nc, "count": cnt,
            "lut_ms": t_lut, "build_ms": t_build, "gather_ms": t_gather,
            "group_ms": t_group, "ratio": t_lut / t_group,
            "d_group": d_group, "d_lut": d_lut, "d_pair_ulp": d_pair / ulp}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    torch.cuda.init()
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)}  free {free/2**30:.1f} GiB")
    if total - free > 4 * 2**30:
        raise SystemExit("GPU not idle (methodology A0)")
    m = _load()

    results = []
    for label, rows, nc, inf, cnt in GEOMETRIES:
        results.append(run_geometry(m, label, rows, nc, inf, cnt))

    tot_lut = sum(r["lut_ms"] * r["count"] for r in results)
    tot_group = sum(r["group_ms"] * r["count"] for r in results)
    print(f"\nwhole-model estimate (107 coded projections): "
          f"LUT {tot_lut:.2f} ms  group {tot_group:.2f} ms  "
          f"ratio {tot_lut/tot_group:.2f}x")
    print(f"  -> batch=1 decode step: 28.37 ms would become "
          f"~{28.37 - tot_group + tot_lut:.1f} ms "
          f"(dense 16.15), if group_ms here matches production 15.8")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"results": results, "total_lut_ms": tot_lut,
                       "total_group_ms": tot_group}, f, indent=2)
        print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
