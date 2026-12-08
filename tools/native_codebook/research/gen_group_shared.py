#!/usr/bin/env python3
"""Generate a group-shared model for speed benchmarking only.

Randomly partitions output rows into G groups and broadcasts the group-level
codes to all rows in each group (weights are NOT numerically correct). Only
`codes` changes; codebooks/scales/coded_block_indices are unchanged.

Usage:
  python gen_group_shared.py --model-dir models/qwen3.8-27b-native-codebook-hf \
      --out-dir models/qwen3.8-27b-gs8 --group-size 8
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from requantize_block_width import (load_index, load_quant_config, load_tensor,
                                    save_model)
from shared_codeword import assign_group_codes, random_groups


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--group-size", type=int, default=8, dest="G")
    args = p.parse_args()

    wm = load_index(args.model_dir)
    qcfg = load_quant_config(args.model_dir)
    requantized: dict[str, dict] = {}
    K = None
    for key in sorted(wm):
        if key.endswith(".codebooks"):
            proj_key = key[: -len(".codebooks")]
            codebooks = load_tensor(args.model_dir, wm, key)
            codes = load_tensor(args.model_dir, wm, f"{proj_key}.codes")
            K = codebooks.shape[2]
            out = codes.shape[0]
            if out % args.G != 0:
                print(f"[skip] {proj_key}: out={out} not divisible by G={args.G}")
                continue
            rg = random_groups(out, args.G)
            gc = assign_group_codes(codes, codebooks, rg, args.G)
            # 连续分组：组 g 的 out//G 行是连续的，共享 gc[g]
            codes_full = gc.repeat_interleave(out // args.G, dim=0).contiguous()
            requantized[proj_key] = {
                "codes": codes_full,
                "meta_update": {},  # keep codebook_size/num_coded_blocks unchanged
            }
            print(f"[group] {proj_key}: out={out} -> {args.G} groups")

    assert K is not None
    save_model(args.model_dir, args.out_dir, requantized, target_K=K,
               block_width=qcfg.get("block_width", 8))


if __name__ == "__main__":
    main()
