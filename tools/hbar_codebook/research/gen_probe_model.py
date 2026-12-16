#!/usr/bin/env python3
"""Generate a PROBE model for performance measurement only.

Two structural knobs, applied in either order:

  --K      expand the codebook to a larger K (existing entries kept, new ones
           random). Index values stay in range, so the gather pattern and the
           number of gathers per block are unchanged — only the table size is.
  --bw     merge adjacent blocks into wider ones (no K-means, K'=K).

The weights these produce are NOT numerically meaningful. They exist solely to
measure the decode access pattern and kernel time. Never quote their accuracy
or use them outside a performance experiment.

Usage:
  python gen_probe_model.py --model-dir models/qwen3.8-27b-native-codebook-hf \
      --out-dir models/qwen3.8-27b-bw16-k4096-probe --bw 16 --K 4096
"""

import argparse
import hashlib
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from requantize_block_width import (load_index, load_quant_config, load_tensor,
                                    save_model)


def merge_blocks(codebooks: torch.Tensor, codes: torch.Tensor, merge: int):
    """Concat `merge` adjacent bw-wide codewords into one merge*bw-wide one."""
    num_blocks, n_tables, K, bw = codebooks.shape
    if num_blocks % merge != 0:
        return None
    num_new = num_blocks // merge
    cb = codebooks.reshape(num_new, merge, n_tables, K, bw)
    cb = cb.permute(0, 2, 3, 1, 4).reshape(num_new, n_tables, K, bw * merge)
    codes_new = codes[:, 0::merge, :].contiguous()
    return cb.contiguous(), codes_new


def expand_k(codebooks: torch.Tensor, new_k: int, seed: int = 0):
    """Pad the codebook to `new_k` entries; existing indices stay valid."""
    num_blocks, n_tables, K, bw = codebooks.shape
    if new_k <= K:
        return codebooks
    g = torch.Generator(device="cpu").manual_seed(seed)
    cb = torch.empty(num_blocks, n_tables, new_k, bw, dtype=codebooks.dtype)
    cb[:, :, :K] = codebooks
    cb[:, :, K:] = torch.randn(num_blocks, n_tables, new_k - K, bw,
                               dtype=torch.float32, generator=g).to(codebooks.dtype)
    return cb


def expand_tables(codebooks: torch.Tensor, codes: torch.Tensor, new_t: int,
                  seed: int = 0):
    """Widen the table axis to `new_t`; existing tables keep their indices."""
    num_blocks, n_tables, K, bw = codebooks.shape
    if new_t <= n_tables:
        return codebooks[:, :new_t].contiguous(), codes[:, :, :new_t].contiguous()
    g = torch.Generator(device="cpu").manual_seed(seed)
    cb = torch.empty(num_blocks, new_t, K, bw, dtype=codebooks.dtype)
    cb[:, :n_tables] = codebooks
    cb[:, n_tables:] = torch.randn(num_blocks, new_t - n_tables, K, bw,
                                   dtype=torch.float32, generator=g).to(codebooks.dtype)
    cdt = torch.uint8 if K <= 256 else (torch.int16 if K <= 32768 else torch.int32)
    extra = torch.randint(0, K, (codes.shape[0], codes.shape[1],
                                 new_t - n_tables), generator=g).to(codes.dtype)
    codes_new = torch.cat([codes, extra], dim=2).to(cdt)
    return cb, codes_new


def decode_to_dense(codebooks: torch.Tensor, codes: torch.Tensor,
                    scales: torch.Tensor) -> torch.Tensor:
    """Materialise the coded projection as a dense bf16 [out, in] weight."""
    num_blocks, n_tables, K, bw = codebooks.shape
    out_features = codes.shape[0]
    block_idx = torch.arange(num_blocks)
    decoded = torch.zeros(out_features, num_blocks, bw, dtype=torch.float32)
    for t in range(n_tables):
        table_t = codebooks[block_idx, t]                    # [nc, K, bw]
        decoded += table_t[block_idx[None, :], codes[:, :, t].long()]
    return (decoded.reshape(out_features, -1) * scales.float()[:, None]).to(
        torch.bfloat16)


def stable_rank(key: str) -> int:
    """Deterministic, layer-interleaved ordering for subset selection."""
    return int(hashlib.md5(key.encode()).hexdigest(), 16)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--bw", type=int, default=0, help="target block width; 0 = keep")
    p.add_argument("--K", type=int, default=0, dest="new_k",
                   help="target codebook size; 0 = keep")
    p.add_argument("--T", type=int, default=0, dest="new_T",
                   help="target number of tables; 0 = keep")
    p.add_argument("--coverage", type=float, default=1.0,
                   help="fraction of coded projections kept coded; the remainder "
                        "are materialised back to dense .weight (memory/latency "
                        "Pareto)")
    p.add_argument("--keep-codes", action="store_true",
                   help="keep original indices after expanding K (leaves the new "
                        "entries unused, so table size no longer affects residency)")
    args = p.parse_args()

    merge = args.bw // 8 if args.bw else 1
    if args.bw and (args.bw % 8 or merge < 1):
        raise SystemExit("--bw must be a multiple of 8")

    print("=" * 70)
    print("PROBE MODEL — reconstructed weights are NOT numerically correct.")
    print("Use for decode timing only; do not quote accuracy from this model.")
    print("=" * 70)

    wm = load_index(args.model_dir)
    qcfg = load_quant_config(args.model_dir)
    requantized: dict[str, dict] = {}
    final_k = args.new_k or None
    skipped = 0

    coded_keys = sorted(k[: -len(".codebooks")] for k in wm
                        if k.endswith(".codebooks"))
    if not coded_keys:
        raise SystemExit("no coded projections found")

    revert: set[str] = set()
    if args.coverage < 1.0:
        if not 0.0 <= args.coverage <= 1.0:
            raise SystemExit("--coverage must be in [0, 1]")
        n_revert = int(round((1.0 - args.coverage) * len(coded_keys)))
        revert = set(sorted(coded_keys, key=stable_rank)[:n_revert])
        print(f"[coverage] {len(coded_keys)} coded projections -> "
              f"{len(coded_keys) - n_revert} coded / {n_revert} dense")

    for key in sorted(wm):
        if not key.endswith(".codebooks"):
            continue
        proj_key = key[: -len(".codebooks")]
        parts = proj_key.split(".")
        meta = qcfg["layers"][parts[parts.index("layers") + 1]][parts[-1]]
        num_coded = meta["num_coded_blocks"]
        num_dense = meta.get("num_dense_blocks", 0)

        codebooks = load_tensor(args.model_dir, wm, key)
        codes = load_tensor(args.model_dir, wm, f"{proj_key}.codes")
        cbi = load_tensor(args.model_dir, wm, f"{proj_key}.coded_block_indices")
        K = codebooks.shape[2]

        if proj_key in revert:
            scales = load_tensor(args.model_dir, wm, f"{proj_key}.scales")
            w = decode_to_dense(codebooks, codes, scales)
            requantized[proj_key] = {
                "weight": w,
                "drop": ["codes", "codebooks", "scales", "coded_block_indices",
                         "dense_values", "dense_block_indices"],
                "meta_update": {"mode": "dense"},
            }
            print(f"[dense] {proj_key}: {tuple(w.shape)} "
                  f"(was {codes.shape[0]}x{num_coded}x{codebooks.shape[3]})")
            continue

        if num_dense > 0 or (merge > 1 and num_coded % merge):
            # Mixed or non-divisible: rebuild as pure coded with random content.
            out = codes.shape[0]
            bw_new = args.bw or codebooks.shape[3]
            k_new = args.new_k or K
            num_new = max(1, (num_coded + num_dense) // merge)
            cb = torch.randn(num_new, codebooks.shape[1], k_new, bw_new,
                             dtype=torch.bfloat16)
            cdt = (torch.uint8 if k_new <= 256
                   else torch.int16 if k_new <= 32768 else torch.int32)
            codes_new = torch.randint(0, k_new, (out, num_new, codes.shape[2])
                                      ).to(cdt)
            if args.new_T and args.new_T != codes_new.shape[2]:
                cb, codes_new = expand_tables(cb, codes_new, args.new_T)
            requantized[proj_key] = {
                "codebooks": cb,
                "codes": codes_new,
                "coded_block_indices": torch.arange(num_new, dtype=torch.int32),
                "drop": ["dense_values", "dense_block_indices"],
                "meta_update": {"mode": "coded", "num_coded_blocks": num_new,
                                "num_dense_blocks": 0, "codebook_size": k_new},
            }
            final_k = k_new
            skipped += 1
            print(f"[rebuilt] {proj_key}: {num_coded}c+{num_dense}d -> "
                  f"{num_new} coded, K={k_new}, bw={bw_new}, T={cb.shape[1]}")
            continue

        cb = codebooks
        if merge > 1:
            merged = merge_blocks(cb, codes, merge)
            if merged is None:
                raise SystemExit(f"{proj_key}: {num_coded} not divisible by {merge}")
            cb, codes = merged
            cbi = cbi[::merge] // merge
        if args.new_k and args.new_k > K:
            cb = expand_k(cb, args.new_k)
            if not args.keep_codes:
                # Respread the indices across the whole table. Keeping the
                # original ones (all < K) would leave (new_k - K) entries never
                # touched, so the table size would have no effect on residency
                # and the probe would silently measure nothing.
                cdt = (torch.uint8 if args.new_k <= 256
                       else torch.int16 if args.new_k <= 32768 else torch.int32)
                codes = torch.randint(0, args.new_k, codes.shape).to(cdt)
        elif args.new_k:
            cb = expand_k(cb, args.new_k)
        if args.new_T and args.new_T != codes.shape[2]:
            cb, codes = expand_tables(cb, codes, args.new_T)
        final_k = cb.shape[2]

        meta_update = {}
        if merge > 1:
            meta_update["num_coded_blocks"] = cb.shape[0]
        if args.new_k:
            meta_update["codebook_size"] = cb.shape[2]
        requantized[proj_key] = {"codebooks": cb, "codes": codes,
                                 "coded_block_indices": cbi,
                                 "meta_update": meta_update}
        print(f"[probe] {proj_key}: -> K={cb.shape[2]} bw={cb.shape[3]} "
              f"T={cb.shape[1]} nc={cb.shape[0]}")

    if final_k is None:
        # Full dense revert leaves no codebook to read K from; save_model only
        # uses target_K on the non-meta_update path, so any coded K will do.
        final_k = next((m["codebook_size"] for layer in qcfg["layers"].values()
                        for m in layer.values() if m.get("mode") == "coded"), 256)

    save_model(args.model_dir, args.out_dir, requantized, target_K=final_k,
               block_width=args.bw or qcfg.get("block_width", 8),
               num_tables=args.new_T or None)
    print(f"\ndone: {args.out_dir}  ({skipped} projections rebuilt randomly, "
          f"{len(revert)} reverted to dense)")


if __name__ == "__main__":
    main()
