#!/usr/bin/env python3
"""Full-model from-BF16 requantization (task 6.2, candidate C).

Quantizes all 107 coded projections of the 27B model directly from the
original BF16 dense weights (two-table additive K-means per block column,
same algorithm as the `requant_from_bf16.py` single-projection prototype),
then rebuilds a loadable nc-format checkpoint:

  phase 1 (GPU):   per projection, learn codes/codebooks, save to --tmp-dir
  phase 2 (CPU):   parallel per-shard rebuild; coded tensors are replaced,
                   every other tensor copied byte-identical from the nc03
                   base; config.json codebook_size overridden to --K.

scales are stored as 1.0 (the quantizer operates on raw W, matching the
prototype's measured L2 numbers). codes dtype follows the loader rule:
uint8 for K<=256, int16 for K<=32768.

Usage (CUDA_VISIBLE_DEVICES picks the GPU):
  python requant_full_model.py \
      --dense /data2/.cache/modelscope/models/Qwen/Qwen3.8-27B \
      --nc-base .../qwen38-27b-nc03-hf \
      --out .../qwen38-27b-nc03-candC-bw8k512 --K 512 --bw 8 \
      --tmp-dir .../requant_tmp_k512 --summary summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from requant_batched import quantize_projection_batched  # noqa: E402

CODED_SUFFIXES = (".codes", ".codebooks", ".scales", ".coded_block_indices")


def coded_roots(wm: dict) -> list[str]:
    return sorted(k[: -len(".codes")] for k in wm if k.endswith(".codes"))


def proj_short(root: str) -> tuple[str, str]:
    """model.language_model.layers.<i>.mlp.gate_proj -> ("<i>", "gate_proj")."""
    parts = root.split(".")
    return parts[3], parts[5] if parts[4] == "mlp" else parts[5]


def phase1(dense_dir: str, roots: list[str], bw: int, K: int, device: str,
           tmp_dir: str, summary: dict) -> None:
    from requant_from_bf16 import load_dense_projection
    os.makedirs(tmp_dir, exist_ok=True)
    per_proj = {}
    t0 = time.time()
    for i, root in enumerate(roots):
        pt = os.path.join(tmp_dir, root.replace(".", "_") + ".pt")
        if os.path.exists(pt):
            per_proj[root] = json.loads(Path(pt + ".json").read_text())
            continue
        w = load_dense_projection(dense_dir, root)
        r = quantize_projection_batched(w, bw, K, device)
        torch.save(
            {k: r[k] for k in ("codes", "books", "scales", "coded_idx")}, pt)
        meta = {k: r[k] for k in ("recon_l2_rel", "mean_abs", "max_abs")}
        Path(pt + ".json").write_text(json.dumps(meta))
        per_proj[root] = meta
        el = time.time() - t0
        print(f"[{i + 1}/{len(roots)}] {root}: L2 rel {r['recon_l2_rel']:.4f} "
              f"({el:.0f}s elapsed, {el / (i + 1):.1f}s/proj)", flush=True)
    summary["per_projection"] = per_proj


def _rebuild_shard(shard: str, nc_base: str, out_dir: str, tmp_dir: str) -> int:
    torch.set_num_threads(8)
    idx = json.load(open(os.path.join(nc_base, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    roots = {k[: -len(".codes")]: k for k in wm
             if k.endswith(".codes") and wm[k] == shard}
    tensors = {}
    with safe_open(os.path.join(nc_base, shard), framework="pt") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    for root in roots:
        pt = torch.load(os.path.join(tmp_dir, root.replace(".", "_") + ".pt"),
                        map_location="cpu", weights_only=True)
        tensors[root + ".codes"] = pt["codes"].contiguous()
        tensors[root + ".codebooks"] = pt["books"].contiguous()
        tensors[root + ".scales"] = pt["scales"].contiguous()
        tensors[root + ".coded_block_indices"] = pt["coded_idx"].contiguous()
    save_file(tensors, os.path.join(out_dir, shard),
              metadata={"format": "pt"})
    return len(roots)


def phase2(nc_base: str, out_dir: str, tmp_dir: str, workers: int) -> None:
    idx = json.load(open(os.path.join(nc_base, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    shards = sorted(set(wm.values()))
    os.makedirs(out_dir, exist_ok=True)
    args_list = [(s, nc_base, out_dir, tmp_dir) for s in shards]
    # spawn: the parent has a CUDA context from phase1; forked children
    # sharing it is unsafe even if they never call CUDA themselves.
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        n = sum(ex.map(_rebuild_shard_args, args_list))
    print(f"phase2 rebuilt {n} projections across {len(shards)} shards",
          flush=True)


def _rebuild_shard_args(a):
    return _rebuild_shard(*a)


def write_config_and_index(nc_base: str, out_dir: str, K: int) -> None:
    cfg = json.load(open(os.path.join(nc_base, "config.json")))
    qcfg = cfg["quantization_config"]
    idx = json.load(open(os.path.join(nc_base, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    for root in coded_roots(wm):
        layer, proj = proj_short(root)
        entry = qcfg["layers"].setdefault(layer, {}).setdefault(proj, {})
        if entry.get("mode", "coded") == "coded" or "codebook_size" in entry:
            entry["codebook_size"] = K
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    # total_size = sum of raw tensor bytes across shards
    # (file size minus the 8-byte length prefix and the JSON header).
    import struct
    total = 0
    for shard in sorted(set(wm.values())):
        p = os.path.join(out_dir, shard)
        with open(p, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
        total += os.path.getsize(p) - 8 - n
    idx["metadata"]["total_size"] = total
    json.dump(idx, open(os.path.join(out_dir, "model.safetensors.index.json"),
                        "w"), indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--nc-base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--bw", type=int, default=8)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--workers-torch-threads", type=int, default=8)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} K={args.K} bw={args.bw}", flush=True)
    idx = json.load(open(os.path.join(args.nc_base,
                                      "model.safetensors.index.json")))
    roots = coded_roots(idx["weight_map"])
    print(f"coded projections: {len(roots)}", flush=True)

    summary = {"K": args.K, "bw": args.bw, "dense": args.dense,
               "nc_base": args.nc_base, "out": args.out}
    phase1(args.dense, roots, args.bw, args.K, device, args.tmp_dir, summary)

    l2s = [v["recon_l2_rel"] for v in summary["per_projection"].values()]
    summary["recon_l2_rel_mean"] = sum(l2s) / len(l2s)
    summary["recon_l2_rel_max"] = max(l2s)

    phase2(args.nc_base, args.out, args.tmp_dir, args.workers)
    write_config_and_index(args.nc_base, args.out, args.K)

    for fn in os.listdir(args.nc_base):
        if fn.endswith(".safetensors") or fn in (
                "model.safetensors.index.json", "config.json"):
            continue
        src = os.path.join(args.nc_base, fn)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(args.out, fn))
    size_gib = sum(os.path.getsize(os.path.join(args.out, f))
                   for f in os.listdir(args.out)
                   if f.endswith(".safetensors")) / 2**30
    summary["checkpoint_gib"] = size_gib
    Path(args.summary).write_text(json.dumps(summary, indent=2))
    print(f"checkpoint {size_gib:.3f} GiB; recon L2 mean "
          f"{summary['recon_l2_rel_mean']:.4f} max {summary['recon_l2_rel_max']:.4f}",
          flush=True)
    print(f"wrote {args.summary}", flush=True)


if __name__ == "__main__":
    main()
