#!/usr/bin/env python3
"""Fast block-width-N model generation for speed benchmarking only.

Adjacent block codewords are concatenated (K'=K, no K-means) and codes reuse
the left block's index. The resulting weights are NOT numerically correct —
only the access pattern (N-byte codeword gather vs 16B) matters for the speed
benchmark.

Usage:
  python gen_block_width_16.py \
      --model-dir models/qwen3-32b-native-codebook-hf \
      --out-dir /tmp/qwen3-32b-bw32 --bw 32
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from requantize_block_width import (load_index, load_quant_config, load_tensor,
                                    save_model)


def fast_requantize(codebooks: torch.Tensor, codes: torch.Tensor,
                    merge: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Concat `merge` adjacent block-8 codewords into one block-8*merge codeword."""
    num_blocks, n_tables, K, bw = codebooks.shape
    assert bw == 8 and n_tables == 2 and num_blocks % merge == 0, codebooks.shape
    num_new = num_blocks // merge
    cb = codebooks.reshape(num_new, merge, n_tables, K, bw)
    cb = cb.permute(0, 2, 3, 1, 4).reshape(num_new, n_tables, K, bw * merge)
    cb = cb.contiguous()
    # Reuse the left block's index (K'=K fits uint8).
    codes_new = codes[:, 0::merge, :].contiguous()
    return cb, codes_new


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--bw", type=int, default=16,
                   help="target block width (16/32/64)")
    args = p.parse_args()

    merge = args.bw // 8
    assert args.bw % 8 == 0 and merge >= 2, "bw must be a multiple of 8"

    wm = load_index(args.model_dir)
    qcfg = load_quant_config(args.model_dir)
    requantized: dict[str, dict] = {}
    K = None
    for key in sorted(wm):
        if key.endswith(".codebooks"):
            proj_key = key[: -len(".codebooks")]
            parts = proj_key.split(".")
            meta = qcfg["layers"][parts[parts.index("layers") + 1]][parts[-1]]
            num_coded = meta["num_coded_blocks"]
            num_dense = meta.get("num_dense_blocks", 0)
            codebooks = load_tensor(args.model_dir, wm, key)
            codes = load_tensor(args.model_dir, wm, f"{proj_key}.codes")
            cbi = load_tensor(args.model_dir, wm, f"{proj_key}.coded_block_indices")
            K = codebooks.shape[2]
            if num_dense > 0 or num_coded % merge != 0:
                # Mixed/odd block count: rewrite as pure coded block-width-N with
                # random content. Weights are wrong; only the N-byte-codeword
                # access pattern matters for the speed benchmark.
                out = codes.shape[0]
                num_new = (num_coded + num_dense) // merge
                cb = torch.randn(num_new, 2, K, args.bw, dtype=torch.bfloat16)
                codes_new = torch.randint(0, K, (out, num_new, 2), dtype=torch.uint8)
                cbi_new = torch.arange(num_new, dtype=torch.int32)
                requantized[proj_key] = {
                    "codebooks": cb,
                    "codes": codes_new,
                    "coded_block_indices": cbi_new,
                    "drop": ["dense_values", "dense_block_indices"],
                    "meta_update": {
                        "mode": "coded",
                        "num_coded_blocks": num_new,
                        "num_dense_blocks": 0,
                    },
                }
                print(f"[mixed->coded] {proj_key}: {num_coded}c+{num_dense}d "
                      f"-> {num_new} coded (random)")
            else:
                cb, codes_new = fast_requantize(codebooks, codes, merge)
                requantized[proj_key] = {
                    "codebooks": cb,
                    "codes": codes_new,
                    "coded_block_indices": cbi[::merge] // merge,
                    "meta_update": {"num_coded_blocks": num_coded // merge},
                }
                print(f"[fast] {proj_key}: {tuple(codebooks.shape)} -> {tuple(cb.shape)}")

    assert K is not None
    save_model(args.model_dir, args.out_dir, requantized, target_K=K)


if __name__ == "__main__":
    main()
