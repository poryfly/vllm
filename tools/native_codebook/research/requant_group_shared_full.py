#!/usr/bin/env python3
"""Full-model plan-B (group-shared codes) checkpoint builder — G=2 only.

Single-tier run per the lookup-optimization program decision: the 2.1
prototype showed G=4/8 strictly worse on the L2 diagnostic (0.855/0.921 vs
G=2's 0.715 on gate_proj), and the 1-cos^2 sharing floor is monotonic in G,
so G=2 is the branch's best case; its PPL decides the branch.

phase 1 (GPU): per coded projection, group rows in weight space into pairs,
    quantize the pair centers with the batched two-table scheme, fit per-row
    scales by least squares. Per-projection K follows the nc03 config (no
    config value changes).
phase 2 (CPU): rebuild shards from the nc03 base, replacing the four coded
    tensors; config gets a `codes_group_size` informational marker (the
    loader ignores unknown keys; shapes are nc03-identical, codes carry
    G-way duplicate rows).

Split phase 1 across two GPUs with --split i/2.

Usage:
  CUDA_VISIBLE_DEVICES=4 python requant_group_shared_full.py ... --split 0/2
  CUDA_VISIBLE_DEVICES=5 python requant_group_shared_full.py ... --split 1/2
  python requant_group_shared_full.py ... --phase2-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from requant_full_model import coded_roots, phase2  # noqa: E402
from requant_from_bf16 import load_dense_projection  # noqa: E402
from requant_group_shared import quantize_projection_grouped  # noqa: E402


def proj_K(qcfg: dict, root: str) -> int:
    """model.language_model.layers.<i>.mlp.gate_proj -> configured K."""
    parts = root.split(".")
    layer, proj = parts[3], parts[5]
    entry = qcfg["layers"][layer][proj]
    return int(entry.get("codebook_size", 256))


def phase1(dense_dir: str, roots: list[str], qcfg: dict, bw: int, G: int,
           tmp_dir: str, device: str) -> None:
    os.makedirs(tmp_dir, exist_ok=True)
    t0 = time.time()
    for i, root in enumerate(roots):
        pt = os.path.join(tmp_dir, root.replace(".", "_") + ".pt")
        if os.path.exists(pt):
            print(f"[{i + 1}/{len(roots)}] {root}: cached", flush=True)
            continue
        K = proj_K(qcfg, root)
        w = load_dense_projection(dense_dir, root)
        r = quantize_projection_grouped(w, bw, K, G, device)
        out_f = w.shape[0]
        torch.save({
            "codes": r["codes"].contiguous(),
            "books": r["books"].contiguous(),
            "scales": r["scales"].contiguous(),
            "coded_idx": torch.arange(w.shape[1] // bw, dtype=torch.int32),
        }, pt)
        Path(pt + ".json").write_text(json.dumps({
            "K": K, "G": G,
            "recon_l2_rel": r["recon_l2_rel"],
            "cos_to_centroid_mean": r["cos_to_centroid_mean"],
            "codes_shared": r["codes_shared_within_group"],
        }))
        el = time.time() - t0
        print(f"[{i + 1}/{len(roots)}] {root}: out={out_f} K={K} "
              f"L2 {r['recon_l2_rel']:.4f} cos {r['cos_to_centroid_mean']:.3f}"
              f" ({el:.0f}s)", flush=True)


def write_config_and_index(nc_base: str, out_dir: str, G: int) -> None:
    import shutil
    import struct
    cfg = json.load(open(os.path.join(nc_base, "config.json")))
    cfg["quantization_config"]["codes_group_size"] = G
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    idx = json.load(open(os.path.join(nc_base,
                                      "model.safetensors.index.json")))
    total = 0
    for shard in sorted(set(idx["weight_map"].values())):
        p = os.path.join(out_dir, shard)
        with open(p, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
        total += os.path.getsize(p) - 8 - n
    idx["metadata"]["total_size"] = total
    json.dump(idx, open(os.path.join(out_dir,
                                     "model.safetensors.index.json"), "w"),
              indent=2)
    for fn in os.listdir(nc_base):
        if fn.endswith(".safetensors") or fn in (
                "model.safetensors.index.json", "config.json"):
            continue
        src = os.path.join(nc_base, fn)
        if os.path.isfile(src) and not os.path.exists(
                os.path.join(out_dir, fn)):
            shutil.copy(src, os.path.join(out_dir, fn))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--nc-base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--G", type=int, default=2)
    ap.add_argument("--bw", type=int, default=8)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--split", default="0/1", help="i/n: run roots[i::n]")
    ap.add_argument("--phase2-only", action="store_true")
    ap.add_argument("--workers", type=int, default=11)
    args = ap.parse_args()

    idx = json.load(open(os.path.join(args.nc_base,
                                      "model.safetensors.index.json")))
    qcfg = json.load(open(os.path.join(args.nc_base,
                                       "config.json")))["quantization_config"]
    roots = coded_roots(idx["weight_map"])
    i, n = (int(s) for s in args.split.split("/"))
    my_roots = roots[i::n]
    print(f"split {i}/{n}: {len(my_roots)} of {len(roots)} projections",
          flush=True)

    if not args.phase2_only:
        phase1(args.dense, my_roots, qcfg, args.bw, args.G, args.tmp_dir,
               "cuda")
        return

    # phase2-only: expects all .pt files present (both halves done)
    missing = [r for r in roots if not os.path.exists(
        os.path.join(args.tmp_dir, r.replace(".", "_") + ".pt"))]
    if missing:
        raise SystemExit(f"{len(missing)} projections missing in tmp-dir, "
                         f"e.g. {missing[0]}")
    phase2(args.nc_base, args.out, args.tmp_dir, args.workers)
    write_config_and_index(args.nc_base, args.out, args.G)

    l2s, coss = [], []
    for r in roots:
        meta = json.loads(Path(os.path.join(
            args.tmp_dir, r.replace(".", "_") + ".pt.json")).read_text())
        l2s.append(meta["recon_l2_rel"])
        coss.append(meta["cos_to_centroid_mean"])
    summary = {"G": args.G, "bw": args.bw, "dense": args.dense,
               "nc_base": args.nc_base, "out": args.out,
               "n_projections": len(roots),
               "recon_l2_rel_mean": sum(l2s) / len(l2s),
               "recon_l2_rel_max": max(l2s),
               "cos_to_centroid_mean": sum(coss) / len(coss)}
    Path(args.summary).write_text(json.dumps(summary, indent=2))
    print(f"G={args.G} recon L2 mean {summary['recon_l2_rel_mean']:.4f} "
          f"max {summary['recon_l2_rel_max']:.4f} -> {args.summary}",
          flush=True)


if __name__ == "__main__":
    main()
