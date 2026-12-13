#!/usr/bin/env python3
"""Batched two-table additive quantization from BF16 (task 6.2 candidate C).

Algorithmically identical to `requant_full_model.quantize_projection`
(per-block-column independent two-table K-means), but every block column of
a projection is clustered **in one batched pass** — the sequential version
spends ~172 s/projection on Python/kernel-launch overhead (640 blocks × 512
kmeans++ steps), this runs the same math as batched tensor ops.

Not bit-identical to the sequential version (different RNG stream for
kmeans++ init), same quality class. Validate with `--validate` on one
projection before trusting the full run.
"""
from __future__ import annotations

import torch


def _d2_to_centers(x: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Squared distances [B, N, K] via ||x||^2 + ||c||^2 - 2 x.c^T."""
    x2 = (x * x).sum(-1, keepdim=True)              # [B, N, 1]
    c2 = (centers * centers).sum(-1, keepdim=True)  # [B, K, 1]
    cross = torch.bmm(x, centers.transpose(1, 2))   # [B, N, K]
    return (x2 + c2.transpose(1, 2) - 2 * cross).clamp_(min=0)


def _kmeans_pp_init_batched(x: torch.Tensor, K: int,
                            generator: torch.Generator) -> torch.Tensor:
    """Batched kmeans++ over [B, N, D] -> centers [B, K, D].

    Exact proportional sampling via the Gumbel-top trick:
    P(i) ∝ w_i  <=>  argmax_i log(u_i) / w_i.
    """
    B, N, D = x.shape
    device = x.device
    b_idx = torch.arange(B, device=device)
    first = torch.randint(0, N, (B,), device=device, generator=generator)
    centers = torch.empty(B, K, D, device=device, dtype=x.dtype)
    centers[:, 0] = x[b_idx, first]
    d2 = ((x - centers[:, 0:1]) ** 2).sum(-1)     # [B, N]
    for k in range(1, K):
        u = torch.rand(B, N, device=device, generator=generator)
        w = d2.clamp(min=1e-20)
        pick = (torch.log(u) / w).argmax(dim=1)   # [B] ∝ w sampling
        new_c = x[b_idx, pick]                     # [B, D]
        centers[:, k] = new_c
        d2 = torch.minimum(d2, ((x - new_c[:, None]) ** 2).sum(-1))
    return centers


def _assign_chunked(x: torch.Tensor, centers: torch.Tensor,
                    chunk: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked assignment over N. Returns (labels [B, N], min d2 [B, N]).

    The full d2 tensor [B, N, K] can exceed 20 GiB for big projections
    (B=640, N=17408, K=512, fp32); chunking keeps peak memory at
    [B, chunk, K].
    """
    B, N, _ = x.shape
    labels = torch.empty(B, N, dtype=torch.long, device=x.device)
    mind2 = torch.empty(B, N, dtype=x.dtype, device=x.device)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        d2 = _d2_to_centers(x[:, s:e], centers)
        lab = d2.argmin(dim=2)
        labels[:, s:e] = lab
        mind2[:, s:e] = d2.gather(2, lab.unsqueeze(-1)).squeeze(-1)
    return labels, mind2


def kmeans_batched(x: torch.Tensor, K: int, iters: int = 30,
                   tol: float = 1e-6,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Lloyd K-means, each batch element independently. x: [B, N, D] fp32.

    Returns centers [B, K, D]. Empty clusters are refilled with the
    farthest points, mirroring the sequential helper's policy: for each
    batch element b with e_b empty clusters, its e_b farthest points
    (by topk over min-distance) fill b's empty slots in order.
    """
    assert x.dtype == torch.float32
    B, N, D = x.shape
    device = x.device
    if generator is None:
        generator = torch.Generator(device=device)
        generator.manual_seed(0)
    centers = _kmeans_pp_init_batched(x, K, generator)

    for _ in range(iters):
        labels, mind2 = _assign_chunked(x, centers)
        counts = torch.zeros(B, K, device=device)
        counts.scatter_add_(1, labels, torch.ones_like(labels, dtype=counts.dtype))
        sums = torch.zeros(B, K, D, device=device)
        sums.scatter_add_(1, labels.unsqueeze(-1).expand(B, N, D), x)
        new_centers = sums / counts.clamp(min=1).unsqueeze(-1)

        empty = counts == 0                        # [B, K]
        if empty.any():
            n_empty = int(empty.sum(dim=1).max().item())
            far = mind2.topk(n_empty, dim=1).indices  # [B, n_empty]
            # For each empty slot (b, k), its rank among b's empty slots:
            # number of empty clusters in b with index < k.
            rank = empty.long().cumsum(dim=1) - 1    # [B, K]
            far_sel = far.gather(1, torch.where(
                empty, rank, torch.zeros_like(rank)))  # [B, K]
            fill = x[torch.arange(B, device=device).unsqueeze(-1), far_sel]
            new_centers = torch.where(empty.unsqueeze(-1), fill, new_centers)
        shift = (new_centers - centers).abs().amax(dim=(1, 2))
        centers = new_centers
        if bool((shift < tol).all()):
            break
    return centers


def quantize_projection_batched(w: torch.Tensor, bw: int, K: int,
                                device: str, iters: int = 30,
                                seed: int = 0) -> dict:
    """Two-table additive quantization of one projection, batched over blocks.

    Same IO as `requant_full_model.quantize_projection`.
    """
    out, in_f = w.shape
    assert in_f % bw == 0
    n_blocks = in_f // bw
    blocks = w.reshape(out, n_blocks, bw).to(device=device).float()
    x = blocks.permute(1, 0, 2).contiguous()       # [nb, out, bw]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    t0 = kmeans_batched(x, K, iters=iters, generator=gen)  # [nb, K, bw]
    lab0, _ = _assign_chunked(x, t0)                # [nb, out]
    resid = x - t0.gather(1, lab0.unsqueeze(-1).expand(n_blocks, out, bw))
    t1 = kmeans_batched(resid, K, iters=iters, generator=gen)
    lab1, _ = _assign_chunked(resid, t1)            # [nb, out]

    codes_dtype = torch.uint8 if K <= 256 else torch.int16
    codes = torch.stack([lab0, lab1], dim=-1).permute(1, 0, 2)  # [out, nb, 2]
    codes = codes.to(codes_dtype).cpu()

    books = torch.stack([t0, t1], dim=1).to(torch.bfloat16).cpu()  # [nb,2,K,bw]

    # reconstruction error (weight domain, NOT PPL)
    blk_i = torch.arange(n_blocks, device=device)[:, None]
    recon = (t0[blk_i, lab0] + t1[blk_i, lab1])    # [nb, out, bw]
    err = (recon - x).norm() / x.norm()

    return {
        "codes": codes,
        "books": books,
        "scales": torch.ones(out, dtype=torch.bfloat16),
        "coded_idx": torch.arange(n_blocks, dtype=torch.int32),
        "recon_l2_rel": float(err),
        "mean_abs": float((recon - x).abs().mean()),
        "max_abs": float((recon - x).abs().max()),
    }
