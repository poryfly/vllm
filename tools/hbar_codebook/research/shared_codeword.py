#!/usr/bin/env python3
"""Offline grouped-shared-codebook requantization (方案 A: 复用现有码本).

Groups output rows into G groups and assigns group-level codes so that rows in
a group share the same codeword indices (随机 gather 变广播). Keeps the shared
codebook unchanged; only reassigns group-level indices. Reports reconstruction
error vs the per-row baseline.

Usage:
  python shared_codeword.py --model-dir models/qwen3-32b-native-codebook-hf \
      --proj model.layers.0.mlp.down_proj --scan 2,4,8,16
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from requantize_block_width import (decode_weight, kmeans, load_projection,
                                    reconstruction_error)


def random_groups(out: int, G: int, seed: int = 0) -> torch.Tensor:
    """Randomly partition `out` rows into G equal-sized groups."""
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(out, generator=gen)
    row_groups = torch.empty(out, dtype=torch.int32)
    for g in range(G):
        row_groups[perm[g::G]] = g
    return row_groups


def cluster_groups(decoded: torch.Tensor, G: int, device: str = "cuda",
                   n_init: int = 2, max_iter: int = 20) -> torch.Tensor:
    """Group rows by K-means over decoded weight rows (similar rows together).

    `decoded` is ``[out, num_coded * 8]`` (already on device).
    """
    centers = kmeans(decoded, G, n_init=n_init, max_iter=max_iter, seed=0)
    labels = torch.cdist(decoded, centers).argmin(dim=1)
    return labels.to(torch.int32)


def assign_group_codes(codes: torch.Tensor, codebooks: torch.Tensor,
                       row_groups: torch.Tensor, G: int,
                       device: str = "cuda") -> torch.Tensor:
    """Assign group-level codes: for each group/block pick the (i,j) from the
    existing codebook closest to the group's mean decoded block.

    Returns codes[G, num_coded, 2] uint8.
    """
    out, num_coded, _ = codes.shape
    K = codebooks.shape[2]
    w = decode_weight(codes, codebooks, device=device).reshape(out, num_coded, -1)
    cb = codebooks.to(device).to(torch.float32)
    group_codes = torch.empty(G, num_coded, 2, dtype=torch.uint8, device=device)

    # Precompute the K^2 candidate sums per block: [num_coded, K*K, 8].
    S = (cb[:, 0].unsqueeze(2) + cb[:, 1].unsqueeze(1)).reshape(num_coded, K * K, -1)

    for g in range(G):
        mask = row_groups == g
        center = w[mask].mean(dim=0)  # [num_coded, 8]
        # dist[g,b,:] = ||S[b,:,:] - center[b,:]||^2
        d = ((S - center.unsqueeze(1)) ** 2).sum(dim=2)  # [num_coded, K*K]
        idx = d.argmin(dim=1)  # [num_coded]
        group_codes[g, :, 0] = (idx // K).to(torch.uint8)
        group_codes[g, :, 1] = (idx % K).to(torch.uint8)
    return group_codes


def group_reconstruction_error(codes: torch.Tensor, codebooks: torch.Tensor,
                               row_groups: torch.Tensor, group_codes: torch.Tensor,
                               device: str = "cuda") -> dict:
    """Reconstruction error of group-shared decode vs per-row decode."""
    w_orig = decode_weight(codes, codebooks, device=device).cpu()
    w_group = decode_weight(group_codes[row_groups], codebooks, device=device).cpu()
    return reconstruction_error(w_orig, w_group)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--proj", required=True, help="e.g. model.layers.0.mlp.down_proj")
    p.add_argument("--scan", default="2,4,8,16", help="comma-separated G values")
    p.add_argument("--method", default="both", choices=["random", "cluster", "both"])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    proj = load_projection(args.model_dir, args.proj)
    codes = proj["codes"]
    codebooks = proj["codebooks"]
    out = codes.shape[0]
    print(f"[proj] {args.proj}: codes {tuple(codes.shape)}, "
          f"codebooks {tuple(codebooks.shape)}")

    for G in [int(x) for x in args.scan.split(",")]:
        if args.method in ("random", "both"):
            rg = random_groups(out, G)
            gc = assign_group_codes(codes, codebooks, rg, G, args.device)
            err = group_reconstruction_error(codes, codebooks, rg, gc, args.device)
            print(f"G={G:3d} random:  max_rel={err['max_rel']:.4%} "
                  f"mean_rel={err['mean_rel']:.4%} frob_rel={err['frob_rel']:.4%}")
        if args.method in ("cluster", "both"):
            decoded = decode_weight(codes, codebooks, device=args.device)
            rg = cluster_groups(decoded, G, args.device)
            gc = assign_group_codes(codes, codebooks, rg, G, args.device)
            err = group_reconstruction_error(codes, codebooks, rg, gc, args.device)
            print(f"G={G:3d} cluster: max_rel={err['max_rel']:.4%} "
                  f"mean_rel={err['mean_rel']:.4%} frob_rel={err['frob_rel']:.4%}")


if __name__ == "__main__":
    main()
