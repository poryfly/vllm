#!/usr/bin/env python3
"""Compare expand+GEMM with fused decode GEMM over a batch sweep.

For the fused kernel, grid m-dim = cdiv(batch, BM), n-dim = cdiv(rows, BN).
Each M-tile program rebuilds the weight tile for its N/K tiles; therefore the
logical codebook gather requests scale with cdiv(batch, BM), even though L2
may serve repeated addresses. This is not a measurement of physical HBM bytes.

The sweep covers the checkpoint's projection geometries, weighted by their
share of the codebook-pair count. It measures kernel time only, not end-to-end
serving throughput, and does not include CUDA-graph/scheduler overhead.

    per 8-weight block: dense bf16             16 B read
                        expand + GEMM          16 B write + 16 B read
                        fused logical gather   32 B x cdiv(batch, BM)

Usage:
  CUDA_VISIBLE_DEVICES=4 python probe_fused_batch_sweep.py
  CUDA_VISIBLE_DEVICES=4 python probe_fused_batch_sweep.py --json-out s.json
"""

import argparse
import importlib.util
import json
import pathlib
import sys

import torch

# (rows, nc, in_features, tensor count) straight from the checkpoint's
# `*.codes` / `*.codebooks` headers. Pair share = rows*nc*count / 1095.76M.
GEOMETRIES = [
    # (label,           rows,   nc,  in,   count)
    ("gate/up  17408x640 ", 17408, 640, 5120, 80),
    ("down      5120x2176", 5120, 2176, 17408, 11),
    ("attn_qkv 10240x640 ", 10240, 640, 5120, 5),
    ("attn_out 12288x640 ", 12288, 640, 5120, 4),
    ("attn_z    6144x640 ", 6144, 640, 5120, 4),
    ("qkv_small 1024x640 ", 1024, 640, 5120, 3),
]
TOTAL_PAIRS = sum(rows * nc * count
                  for _, rows, nc, _, count in GEOMETRIES)

BATCHES = [1, 2, 4, 8, 16, 32, 64, 100]

# (BM, BN, BK, warps, stages)
CONFIGS = [
    (16, 64, 8, 4, 2), (16, 64, 16, 4, 2),
    (16, 128, 8, 4, 2), (16, 128, 16, 8, 2),
    (32, 64, 8, 4, 2), (32, 128, 8, 4, 2), (32, 128, 16, 8, 2),
    (64, 64, 8, 4, 2), (64, 128, 8, 4, 2), (64, 128, 16, 8, 2),
    (64, 256, 8, 8, 2), (128, 128, 8, 8, 2),
]


def _load():
    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm",
                 here.parents[2].parent):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_sweep", q)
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


def time_launch(fn, warm=3, reps=15):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json-out", default=None)
    p.add_argument("--batches", default=",".join(map(str, BATCHES)))
    args = p.parse_args()
    batches = [int(x) for x in args.batches.split(",")]

    torch.cuda.init()
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("Weighted by each geometry's share of the checkpoint's codebook "
          "traffic (1095.76M pairs).\n")
    m = _load()

    shards = {}
    for label, rows, nc, inf, cnt in GEOMETRIES:
        shards[label] = (make_shard(rows, nc, 256), rows, nc, inf, cnt)

    results = {}          # batch -> {"expand": ms, "fused": ms, "cfg": ..}

    for batch in batches:
        print(f"########## batch = {batch} ##########")
        tot_exp = tot_fus = 0.0
        best_rows = []
        for label, rows, nc, inf, cnt in GEOMETRIES:
            shard, rows, nc, inf, cnt = shards[label]
            x = torch.randn(batch, inf, device="cuda", dtype=torch.bfloat16)
            out = torch.empty(batch, rows, device="cuda",
                              dtype=torch.bfloat16)
            w = torch.empty(rows, inf, device="cuda", dtype=torch.bfloat16)

            def expand_arm():
                m.native_codebook_expand_weight(
                    shard["codes"], shard["codebooks"], shard["scales"],
                    shard["coded_block_indices"], None, None, w, contiguous=True)
                torch.nn.functional.linear(x, w, out=out)

            m.native_codebook_expand_weight(
                shard["codes"], shard["codebooks"], shard["scales"],
                shard["coded_block_indices"], None, None, w, contiguous=True)
            ref = torch.nn.functional.linear(x, w).float()
            denom = ref.abs().mean().clamp_min(1e-6)

            t_exp = time_launch(expand_arm)
            best = None
            for bm, bn, bk, warps, stages in CONFIGS:
                if bm > max(16, 4 * batch):
                    continue
                out.fill_(float("nan"))
                try:
                    m.native_codebook_fused_decode_gemm(
                        x, shard, out, 0, bm=bm, bn=bn, bk=bk,
                        num_warps=warps, num_stages=stages)
                    torch.cuda.synchronize()
                except Exception:
                    continue
                rel = ((out.float() - ref).abs().mean() / denom).item()
                if torch.isnan(out).any() or rel > 1e-2:
                    continue

                def arm(bm=bm, bn=bn, bk=bk, warps=warps, stages=stages):
                    m.native_codebook_fused_decode_gemm(
                        x, shard, out, 0, bm=bm, bn=bn, bk=bk,
                        num_warps=warps, num_stages=stages)

                ms = time_launch(arm)
                if best is None or ms < best[0]:
                    best = (ms, (bm, bn, bk, warps, stages))

            if best is None:
                print(f"  {label}  expand {t_exp:7.2f} ms   fused: no valid cfg")
                continue
            share = rows * nc * cnt / TOTAL_PAIRS
            tot_exp += t_exp * cnt
            tot_fus += best[0] * cnt
            best_rows.append((label, t_exp, best[0], best[1], share, cnt))
            print(f"  {label}  expand {t_exp:7.2f} ms  fused {best[0]:7.2f} ms "
                  f" {best[1]}  ratio {best[0]/t_exp:5.2f}x  share {100*share:4.1f}%")

            del x, out, w, ref
            torch.cuda.empty_cache()

        print("  --- weighted estimate for 107 coded projections ---")
        print(f"      expand+F.linear {tot_exp:7.2f} ms")
        print(f"      fused (best)    {tot_fus:7.2f} ms   "
              f"{tot_fus/tot_exp:.2f}x of expand")
        results[batch] = {"expand_ms": tot_exp, "fused_ms": tot_fus,
                          "ratio": tot_fus / tot_exp,
                          "per_geom": [{"label": l, "expand_ms": e,
                                        "fused_ms": f, "cfg": list(c),
                                        "share": s} for l, e, f, c, s, _ in best_rows]}
        print()

    print("########## summary: fused vs expand, whole decode step ##########")
    print(f"  {'batch':>6} {'expand':>9} {'fused':>9} {'ratio':>7}  "
          f"{'logical GB/s':>12}")
    pairs_by_label = {label: rows * nc * count
                      for label, rows, nc, _, count in GEOMETRIES}
    for batch in batches:
        r = results.get(batch)
        if not r:
            continue
        gbytes = sum(
            pairs_by_label[g["label"]] * 32
            * ((batch + g["cfg"][0] - 1) // g["cfg"][0])
            for g in r["per_geom"]
        )
        r["logical_gather_bytes"] = gbytes
        print(f"  {batch:6d} {r['expand_ms']:9.2f} {r['fused_ms']:9.2f} "
              f"{r['ratio']:7.2f}x {gbytes/(r['fused_ms']*1e-3)/1e9:12.0f}")
    print("\n  Logical table loads include M-tile repetition; "
          "this is not measured DRAM bandwidth.")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"total_pairs": TOTAL_PAIRS, "results": results}, f, indent=2)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
