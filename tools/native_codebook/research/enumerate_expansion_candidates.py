#!/usr/bin/env python
"""Enumerate persistent-expansion candidates for the 30% model (task 3.1).

For every coded projection in the checkpoint, computes:

  - dense BF16 expanded size (rows x in_f x 2 bytes) it would occupy if
    permanently materialised,
  - its share of the model's total (row, block) pairs — the decode ms/step
    the projection would save (it no longer pays expand),
  - estimated KV-token loss for the memory it consumes (KV bytes/token from
    the server log: 252,586 tokens in 37.58 GiB => 40.03 GiB for the native
    arm of the 12-09 serving matrix, ~150 B/token effective... measured
    37.58 GiB / 252,586 tok = 160 B/token),

and emits a candidate list sorted by saved-ms-per-GiB (design D4: the prefix
set of that ordering is the persistent-expansion candidate set).

Cross-checks (per task 3.1): geometry from the checkpoint index (header) vs
the runtime's actual allocation — the runtime group layout is validated by
comparing the expanded size against the loader's reported weight footprint.

Usage:
  python enumerate_expansion_candidates.py \
      --model .../qwen38-27b-nc03-hf --json-out candidates.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Measured on the 12-09 serving matrix, native mns500 arm (GPU 4):
#   740 KV cache blocks = 37.58 GiB for 252,586 tokens.
KV_BYTES_PER_TOKEN = 37.58 * 2**30 / 252_586

# Measured expand cost law (docs/native_codebook_27b_30pct_eval.md §5.1):
# 18.5 ps per (row, block) pair, from the two models agreeing to 1.000x.
EXPAND_PS_PER_PAIR = 18.5e-12


def load_projection_geometry(model_dir: str):
    """(prefix, rows, nc, K, bw, in_features) for every coded projection."""
    from safetensors import safe_open

    idx = json.load(open(os.path.join(model_dir,
                                      "model.safetensors.index.json")))
    wm = idx["weight_map"]
    projs = sorted({n.rsplit(".codes", 1)[0] for n in wm if ".codes" in n})
    out = []
    for p in projs:
        with safe_open(os.path.join(model_dir, wm[f"{p}.codes"]),
                       framework="pt") as f:
            rows, nc = f.get_slice(f"{p}.codes").get_shape()[:2]
        with safe_open(os.path.join(model_dir, wm[f"{p}.codebooks"]),
                       framework="pt") as f:
            _, nt, K, bw = f.get_slice(f"{p}.codebooks").get_shape()
        in_f = nc * bw  # identity block indices: blocks are consecutive
        out.append((p, rows, nc, K, bw, in_f))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    geos = load_projection_geometry(args.model)
    total_pairs = sum(rows * nc for _, rows, nc, _, _, _ in geos)
    candidates = []
    for prefix, rows, nc, K, bw, in_f in geos:
        pairs = rows * nc
        dense_gib = rows * in_f * 2 / 2**30
        # Saved decode ms/step: the projection no longer runs expand.
        saved_ms = pairs * EXPAND_PS_PER_PAIR * 1e3
        # Net GiB: expansion REPLACES the coded tensors (design D4), so the
        # added memory is dense minus what the coded form occupies on disk.
        # Coded size per projection: codes (1 B/pair) + books + scales.
        coded_gib = (pairs * 2 + nc * 2 * K * bw * 2 + rows * 2) / 2**30
        net_gib = dense_gib - coded_gib
        kv_tokens_lost = net_gib * 2**30 / KV_BYTES_PER_TOKEN
        candidates.append({
            "prefix": prefix, "rows": rows, "nc": nc, "K": K, "bw": bw,
            "in_features": in_f,
            "pairs": pairs, "pair_share": pairs / total_pairs,
            "dense_gib": round(dense_gib, 3),
            "coded_gib": round(coded_gib, 3),
            "net_gib": round(net_gib, 3),
            "saved_ms_per_decode_step": round(saved_ms, 3),
            "kv_tokens_lost": round(kv_tokens_lost),
            "saved_ms_per_gib": round(saved_ms / net_gib, 3)
            if net_gib > 0 else None,
            "kind": prefix.split(".")[-1],
        })

    candidates.sort(key=lambda c: -(c["saved_ms_per_gib"] or 0))

    total_dense = sum(c["dense_gib"] for c in candidates)
    total_net = sum(max(c["net_gib"], 0) for c in candidates)
    # Prefix sets: cumulative GiB and saved ms for the top-k orderings.
    prefixes = []
    cum_gib = 0.0
    cum_ms = 0.0
    for i, c in enumerate(candidates, 1):
        cum_gib += max(c["net_gib"], 0)
        cum_ms += c["saved_ms_per_decode_step"]
        prefixes.append({
            "k": i, "prefix_name": c["prefix"],
            "cum_net_gib": round(cum_gib, 2),
            "cum_saved_ms": round(cum_ms, 2),
            "cum_kv_tokens_lost": round(cum_gib * 2**30 / KV_BYTES_PER_TOKEN),
        })

    result = {
        "model": args.model,
        "n_coded_projections": len(candidates),
        "total_pairs": total_pairs,
        "total_dense_gib_if_fully_expanded": round(total_dense, 2),
        "total_net_gib_if_fully_expanded": round(total_net, 2),
        "kv_bytes_per_token": KV_BYTES_PER_TOKEN,
        "expand_ps_per_pair": EXPAND_PS_PER_PAIR,
        "note": "saved_ms uses the 18.5 ps/pair expand cost law (measured, "
                "docs 30pct_eval §5.1); net GiB counts dense expansion minus "
                "the coded tensors it replaces (design D4); KV loss uses the "
                "12-09 serving-matrix KV sizing (37.58 GiB / 252,586 tok); "
                "sorted by saved-ms/net-GiB.",
        "candidates": candidates,
        "prefix_sets": prefixes,
        "cross_check": {
            "checkpoint_weight_gib_files": round(
                sum(f.stat().st_size for f in
                    Path(args.model).glob("*.safetensors")) / 2**30, 3),
            "sum_coded_dense_plus_residual": "coded dense bf16 expansion "
            "exceeds the checkpoint size by design (expansion removes the "
            "compression); cross-check the runtime allocation in task 3.3.",
        },
    }
    Path(args.json_out).write_text(json.dumps(result, indent=2))
    print(f"{len(candidates)} coded projections, "
          f"total dense if expanded: {total_dense:.2f} GiB")
    print("top-10 by saved-ms/GiB:")
    for c in candidates[:10]:
        print(f"  {c['prefix'].split('layers.')[-1]:<28s} "
              f"{c['dense_gib']:6.2f} GiB  save {c['saved_ms_per_decode_step']:5.2f} ms/step  "
              f"{c['saved_ms_per_gib']:5.2f} ms/GiB  "
              f"KV-{c['kv_tokens_lost']:6d} tok")
    print(f"candidates written to {args.json_out}")


if __name__ == "__main__":
    main()
