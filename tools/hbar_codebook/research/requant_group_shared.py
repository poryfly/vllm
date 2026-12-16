#!/usr/bin/env python3
"""Plan-B single-projection prototype: group-shared codes from BF16 (task 2.1).

Unlike the failed plan A (reassign codes on the EXISTING codebook), this
quantizes from the original BF16 weights with sharing built into the
objective:

  1. rows -> balanced groups of exactly G members, clustered in weight space
     (recursive median split on the top principal component of each subset;
     cheap, deterministic, exactly balanced, no giant-K kmeans++)
  2. per group, a center row (raw mean or normalized mean) is quantized with
     the existing batched two-table additive scheme -> codes [ng, nb, 2]
     shared by all G members, codebooks [nb, 2, K, 8] learned from centers
  3. per-row scales are least-squares fit against the shared decode:
     scale[r] = <W[r], D[g]> / ||D[g]||^2  (scales absorb within-group
     magnitude spread; this is the format's degree of freedom)

Reports per-G reconstruction L2 (same-pipeline G=1 is the baseline), the
within-group variance diagnostic, and verifies the codes semantics (all
members of a group carry identical codes).

Usage (GPU 4/5 only):
  CUDA_VISIBLE_DEVICES=5 python requant_group_shared.py \
      --dense /data2/.cache/modelscope/models/Qwen/Qwen3.8-27B \
      --proj model.language_model.layers.0.mlp.gate_proj --K 256 \
      --G 1,2,4,8 --json-out out.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from requant_batched import quantize_projection_batched  # noqa: E402
from requant_from_bf16 import load_dense_projection  # noqa: E402


def _pc1(x: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """Top right singular direction of mean-centered x [n, d], power iter."""
    v = torch.randn(x.shape[1], device=x.device, dtype=x.dtype,
                    generator=_PC1_GEN)
    xc = x - x.mean(dim=0, keepdim=True)
    for _ in range(iters):
        v = xc.T @ (xc @ v)
        v = v / v.norm().clamp_min(1e-12)
    return v


_PC1_GEN = None


def recursive_median_groups(wn: torch.Tensor, G: int) -> torch.Tensor:
    """Balanced grouping: recursively split at the PC1 median until each
    leaf has exactly G members. Returns assign [out] (group id per row);
    members are NOT necessarily consecutive rows.

    Every split is forced to a multiple-of-G half via argsort (tie-safe), so
    every node stays a multiple of G and leaves are exactly G.
    """
    out = wn.shape[0]
    ng = out // G
    assert ng * G == out
    device = wn.device
    assign = torch.empty(out, dtype=torch.long, device=device)
    next_gid = 0
    stack = [torch.arange(out, device=device)]
    while stack:
        idx = stack.pop()
        if len(idx) == G:
            assign[idx] = next_gid
            next_gid += 1
            continue
        v = _pc1(wn[idx])
        proj = wn[idx] @ v
        order = proj.argsort()
        half = (len(idx) // (2 * G)) * G
        stack.extend([idx[order[:half]], idx[order[half:]]])
    assert next_gid == ng and torch.bincount(assign).eq(G).all()
    return assign


def refine_swaps(wn: torch.Tensor, assign: torch.Tensor, G: int,
                 passes: int = 2, seed: int = 0) -> torch.Tensor:
    """Local search: swap members between groups when it lowers total
    within-group SSE (sum of squared distances to group centroid)."""
    dev = wn.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = wn.shape[0]
    ng = out // G
    for _ in range(passes):
        improved = 0
        cent = torch.zeros(ng, wn.shape[1], device=dev)
        cent.index_add_(0, assign, wn)
        cent /= G
        order = torch.randperm(ng, generator=gen, device=dev)
        for g in order.tolist():
            members = (assign == g).nonzero().squeeze(-1)
            others = torch.randint(0, ng, (8,), generator=gen, device=dev)
            for h in others.tolist():
                if h == g:
                    continue
                mh = (assign == h).nonzero().squeeze(-1)
                for a in members.tolist():
                    for b in mh.tolist():
                        da = (wn[a] - cent[g]).pow(2).sum()
                        db = (wn[b] - cent[h]).pow(2).sum()
                        na = (wn[a] - cent[h]).pow(2).sum()
                        nb = (wn[b] - cent[g]).pow(2).sum()
                        if na + nb < da + db - 1e-9:
                            assign[a], assign[b] = h, g
                            improved += 1
                            cent[g] += (wn[b] - wn[a]) / G
                            cent[h] += (wn[a] - wn[b]) / G
        if not improved:
            break
    return assign


def group_variance_report(wn: torch.Tensor, assign: torch.Tensor,
                          G: int) -> dict:
    """Within-group spread of normalized rows: mean/max over groups of the
    mean squared distance to the group centroid, and mean cosine sim."""
    ng = wn.shape[0] // G
    cent = torch.zeros(ng, wn.shape[1], device=wn.device)
    cent.index_add_(0, assign.to(wn.device), wn)
    cent /= G
    d2 = (wn - cent[assign.to(wn.device)]).pow(2).sum(dim=1)  # [out]
    per_group = torch.zeros(ng, device=wn.device)
    per_group.index_add_(0, assign.to(wn.device), d2)
    per_group /= G
    cos = torch.nn.functional.cosine_similarity(
        wn, cent[assign.to(wn.device)], dim=1)
    return {
        "within_group_mse_mean": float(per_group.mean()),
        "within_group_mse_max": float(per_group.max()),
        "cos_to_centroid_mean": float(cos.mean()),
        "cos_to_centroid_min": float(cos.min()),
    }


def decode_rows(codes: torch.Tensor, books: torch.Tensor) -> torch.Tensor:
    """codes [n, nb, 2], books [nb, 2, K, bw] -> decoded rows [n, nb*bw]."""
    nb, _, K, bw = books.shape
    dev = books.device
    t0 = books[:, 0].float()   # [nb, K, bw]
    t1 = books[:, 1].float()
    blk = torch.arange(nb, device=dev)
    c0 = codes[..., 0].long().to(dev)
    c1 = codes[..., 1].long().to(dev)
    d = t0[blk[None, :], c0] + t1[blk[None, :], c1]   # [n, nb, bw]
    return d.reshape(codes.shape[0], nb * bw)


def quantize_projection_grouped(w: torch.Tensor, bw: int, K: int, G: int,
                                device: str, iters: int = 30, seed: int = 0,
                                center: str = "raw",
                                refine: bool = False) -> dict:
    """Group-shared two-table quantization of one projection from BF16.

    Returns codes [out, nb, 2] (group members carry identical rows),
    books [nb, 2, K, bw], scales [out] (least-squares per row), plus
    diagnostics.
    """
    global _PC1_GEN
    _PC1_GEN = torch.Generator(device=device).manual_seed(seed)
    out, in_f = w.shape
    assert out % G == 0 and in_f % bw == 0
    ng = out // G
    wf = w.to(device=device).float()
    wn = wf / wf.norm(dim=1, keepdim=True).clamp_min(1e-12)

    t0 = time.time()
    assign = recursive_median_groups(wn, G)
    if refine and G > 1:
        assign = refine_swaps(wn, assign, G)
    t_group = time.time() - t0

    if center == "raw":
        cw = torch.zeros(ng, in_f, device=device)
        cw.index_add_(0, assign, wf)
        cw /= G
    else:  # normalized mean; the quantizer sees the mean direction as-is
        cw = torch.zeros(ng, in_f, device=device)
        cw.index_add_(0, assign, wn)
        cw /= G

    r = quantize_projection_batched(cw.cpu(), bw, K, device, iters=iters,
                                    seed=seed)
    codes_g = r["codes"]                    # [ng, nb, 2]
    books = r["books"].to(device)           # [nb, 2, K, bw]

    D = decode_rows(codes_g, books)         # [ng, in_f] fp32
    Drows = D[assign]                       # [out, in_f]
    scale = ((wf * Drows).sum(dim=1)
             / Drows.pow(2).sum(dim=1).clamp_min(1e-12))
    w_hat = scale[:, None] * Drows
    err = float((w_hat - wf).norm() / wf.norm())

    codes_full = codes_g[assign.cpu()]      # [out, nb, 2]
    # semantics: sorted by group, every member row equals the group's first
    nb = in_f // bw
    order = assign.argsort()
    cs = codes_full[order.cpu()].view(ng, G, nb, 2)
    same = bool((cs == cs[:, :1]).all())

    var = group_variance_report(wn, assign, G) if G > 1 else {
        "within_group_mse_mean": 0.0, "within_group_mse_max": 0.0,
        "cos_to_centroid_mean": 1.0, "cos_to_centroid_min": 1.0}

    return {
        "codes": codes_full, "books": books.cpu(),
        "scales": scale.to(torch.bfloat16).cpu(),
        "assign": assign.cpu(), "recon_l2_rel": err,
        "codes_shared_within_group": same,
        "group_time_s": t_group,
        **var,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense", required=True)
    ap.add_argument("--proj", action="append", required=True,
                    help="dense proj root; repeat for multiple geometries")
    ap.add_argument("--K", type=int, action="append", required=True,
                    help="codebook size per --proj (same order)")
    ap.add_argument("--G", type=str, default="1,2,4,8")
    ap.add_argument("--bw", type=int, default=8)
    ap.add_argument("--center", choices=("raw", "norm"), default="raw")
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    assert len(args.proj) == len(args.K)
    Gs = [int(s) for s in args.G.split(",")]
    report = {"proj_results": [], "center": args.center, "bw": args.bw}
    for proj, K in zip(args.proj, args.K):
        w = load_dense_projection(args.dense, proj)
        out, in_f = w.shape
        print(f"\n=== {proj}: out={out} in={in_f} K={K} ===", flush=True)
        base = None
        for G in Gs:
            t0 = time.time()
            r = quantize_projection_grouped(
                w, args.bw, K, G, args.device, iters=args.iters,
                center=args.center, refine=args.refine)
            if G == 1:
                base = r["recon_l2_rel"]
            rec = {
                "proj": proj, "K": K, "G": G, "out": out, "in": in_f,
                "recon_l2_rel": r["recon_l2_rel"],
                "l2_ratio_vs_g1": (r["recon_l2_rel"] / base) if base else 1.0,
                "codes_shared_within_group":
                    r["codes_shared_within_group"],
                "group_time_s": r["group_time_s"],
                "total_time_s": time.time() - t0,
                "within_group_mse_mean": r["within_group_mse_mean"],
                "within_group_mse_max": r["within_group_mse_max"],
                "cos_to_centroid_mean": r["cos_to_centroid_mean"],
                "cos_to_centroid_min": r["cos_to_centroid_min"],
            }
            report["proj_results"].append(rec)
            print(f"  G={G}: L2 {r['recon_l2_rel']:.4f} "
                  f"(x{rec['l2_ratio_vs_g1']:.2f} vs G=1) "
                  f"cos_cent {r['cos_to_centroid_mean']:.3f} "
                  f"shared={r['codes_shared_within_group']} "
                  f"({rec['total_time_s']:.0f}s)", flush=True)
    Path(args.json_out).write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
