#!/usr/bin/env python
"""From-BF16 joint requantization prototype (task 6.2, candidate C).

Unlike `requantize_block_width.py` (which recombines the *existing* bw8
codebooks and lost 42–70% accuracy), this quantizes **directly from the
original BF16 weights**:

  W [out, in] -> blocks [out, in/bw, bw] -> per (block, table) additive
  codebooks via K-means (two-table additive quantization, per-row scales).

Prototype scope: one representative projection (gate_proj L0), sweep
bw ∈ {8, 16} × K ∈ {256, 512}, reporting reconstruction L2 (relative, weight
domain — explicitly NOT PPL; the PPL gate runs on the full model in the 6.2
GPU phase).  GPU-optional (defaults to cuda when free, else cpu).

Usage:
  python requant_from_bf16.py --dense /path/Qwen3.8-27B \
      --proj model.language_model.layers.0.mlp.gate_proj \
      --json-out recon.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from requantize_block_width import kmeans  # noqa: E402


def load_dense_projection(model_dir: str, proj: str) -> torch.Tensor:
    import os

    from safetensors import safe_open

    idx = json.load(open(os.path.join(model_dir,
                                      "model.safetensors.index.json")))
    wm = idx["weight_map"]
    name = f"{proj}.weight"
    with safe_open(os.path.join(model_dir, wm[name]), framework="pt") as f:
        return f.get_tensor(name).float()


def quantize_additive(w: torch.Tensor, bw: int, K: int,
                      device: str = "cuda",
                      kmeans_iters: int = 30) -> dict:
    """Two-table additive quantization of W blocks, straight from BF16.

    W [out, in] -> blocks [out, n_blocks, bw].  Per block column b, learn
    T0, T1 in [K, bw] (K-means over the block column), codes per (row, b)
    as the best (c0, c1) pair (closed-form greedy: given T0 assignments,
    residual matches T1), per-row scale folded into the codes' contribution.

    Returns dict with reconstruction error relative to W (L2).
    """
    out, in_f = w.shape
    assert in_f % bw == 0
    n_blocks = in_f // bw
    blocks = w.reshape(out, n_blocks, bw).to(device)

    # K > 255 overflows uint8 (wrap-around corrupts reconstruction);
    # the native format stores such codes as int32 (see requantize_block_width).
    codes_dtype = torch.uint8 if K <= 256 else torch.int32
    codes = torch.zeros(out, n_blocks, 2, dtype=codes_dtype, device=device)
    books = torch.zeros(n_blocks, 2, K, bw, dtype=torch.bfloat16,
                        device=device)

    for b in range(n_blocks):
        col = blocks[:, b, :]  # [out, bw]
        # Table 0: K-means over the whole column.
        t0 = kmeans(col, K, n_init=1, max_iter=kmeans_iters)  # [K, bw]
        # Assign each row its nearest t0 entry.
        lab0 = torch.cdist(col, t0).argmin(dim=1)  # [out]
        # Table 1: K-means over the residuals.
        resid = col - t0[lab0]
        t1 = kmeans(resid, K, n_init=1, max_iter=kmeans_iters)
        lab1 = torch.cdist(resid, t1).argmin(dim=1)
        codes[:, b, 0] = lab0.to(codes_dtype)
        codes[:, b, 1] = lab1.to(codes_dtype)
        books[b, 0] = t0.to(torch.bfloat16)
        books[b, 1] = t1.to(torch.bfloat16)

    rows_i = torch.arange(out, device=device)[:, None]  # [out,1]
    blocks_i = torch.arange(n_blocks, device=device)[None, :]  # [1,nb]
    t0_sel = books[blocks_i, 0, codes[..., 0].long()]  # [out,nb,bw]
    t1_sel = books[blocks_i, 1, codes[..., 1].long()]
    recon = (t0_sel + t1_sel)  # [out, nb, bw]
    err = (recon - blocks).norm() / blocks.norm()
    # Fidelity of the quantized weight vs BF16.
    return {
        "bw": bw, "K": K,
        "recon_l2_rel": float(err),
        "mean_abs": float((recon - blocks).abs().mean()),
        "max_abs": float((recon - blocks).abs().max()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--proj",
                    default="model.language_model.layers.0.mlp.gate_proj")
    ap.add_argument("--json-out", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    w = load_dense_projection(args.dense, args.proj)
    print(f"{args.proj}: shape {tuple(w.shape)}, device {device}")

    results = []
    for bw in (8, 16):
        for K in (256, 512):
            r = quantize_additive(w, bw, K, device=device)
            r["proj"] = args.proj
            results.append(r)
            print(f"  bw={bw:2d} K={K:4d}: recon L2 rel {r['recon_l2_rel']:.4f}"
                  f" mean|d| {r['mean_abs']:.5f} max|d| {r['max_abs']:.4f}")

    Path(args.json_out).write_text(json.dumps(
        {"proj": args.proj, "source": args.dense, "results": results},
        indent=2))
    print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
