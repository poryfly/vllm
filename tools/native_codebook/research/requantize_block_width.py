#!/usr/bin/env python
"""Offline codebook block-width requantization for native_codebook HF models.

Recombines block-width-8 codebooks into block-width-16 codebooks without
touching the original BF16 weights: for each adjacent block pair, the two
tables' K codewords are concatenated into K^2 16-wide candidates, compressed to
K' centers by K-means, then every output row's indices are reassigned by
nearest-neighbor search over the K'^2 (table0, table1) combinations.

Produces an HF-compatible output model and reports the reconstruction error
relative to the block-width-8 baseline (per-row relative L2, plus the global
Frobenius ratio).

This is an experiment tool: it does not modify the vLLM inference kernels, and
block-width-16 codes are written as int32 because K' can exceed 255 (uint8
would overflow).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "chat_template.jinja",
]


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_quant_config(model_dir: Path) -> dict:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    return cfg["quantization_config"]


def load_index(model_dir: Path) -> dict[str, str]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        return json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    # Single-shard model: no index.json, infer from the one safetensors file.
    single = model_dir / "model.safetensors"
    names = []
    with safe_open(single, framework="pt", device="cpu") as f:
        names = list(f.keys())
    return {k: "model.safetensors" for k in names}


def load_tensor(model_dir: Path, weight_map: dict[str, str], key: str) -> torch.Tensor:
    fname = weight_map[key]
    with safe_open(model_dir / fname, framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def load_projection(model_dir: Path, proj_key: str) -> dict:
    """Load coded params for one projection (e.g. ``model.layers.0.mlp.down_proj``).

    Returns ``{codebooks, codes, scales, coded_block_indices, meta}`` where
    ``meta`` is the per-projection entry from ``quantization_config.layers``.
    """
    model_dir = Path(model_dir)
    qcfg = load_quant_config(model_dir)
    parts = proj_key.split(".")
    # model.layers.{i}.{scope}.{name}, or with a prefix such as
    # model.language_model.layers.{i}.{scope}.{name} (Qwen3.8 checkpoints).
    layer_idx = int(parts[parts.index("layers") + 1])
    proj_name = parts[-1]
    meta = qcfg["layers"][str(layer_idx)][proj_name]

    wm = load_index(model_dir)
    out: dict = {}
    for suffix in (
        "codebooks",
        "codes",
        "scales",
        "coded_block_indices",
        "dense_values",
        "dense_block_indices",
    ):
        key = f"{proj_key}.{suffix}"
        if key in wm:
            out[suffix] = load_tensor(model_dir, wm, key)
    out["meta"] = meta
    return out


# ---------------------------------------------------------------------------
# Decode and error
# ---------------------------------------------------------------------------

def decode_weight(codes: torch.Tensor, codebooks: torch.Tensor,
                  device: str = "cuda") -> torch.Tensor:
    """Decode coded weight blocks: returns ``[out, num_blocks * block_width]``."""
    num_blocks, n_tables, K, bw = codebooks.shape
    assert n_tables == 2
    cb = codebooks.to(device).to(torch.float32)
    codes_l = codes.to(device).long()
    block_idx = torch.arange(num_blocks, device=device)
    t0 = cb[block_idx, 0]  # [num_blocks, K, bw]
    t1 = cb[block_idx, 1]
    decoded = t0[block_idx, codes_l[:, :, 0]] + t1[block_idx, codes_l[:, :, 1]]
    # decoded: [out, num_blocks, bw]
    return decoded.reshape(codes.shape[0], -1)


def reconstruction_error(w8: torch.Tensor, w16: torch.Tensor) -> dict:
    """Per-row relative L2 error of ``w16`` against ``w8`` (same shape).

    Returns ``{max_rel, mean_rel, frob_rel}``.
    """
    assert w8.shape == w16.shape
    diff = (w16 - w8).norm(dim=1)
    denom = w8.norm(dim=1).clamp(min=1e-12)
    rel = diff / denom
    frob = (w16 - w8).norm() / w8.norm().clamp(min=1e-12)
    return {
        "max_rel": rel.max().item(),
        "mean_rel": rel.mean().item(),
        "frob_rel": frob.item(),
    }


# ---------------------------------------------------------------------------
# K-means (Lloyd + k-means++ init, multiple restarts)
# ---------------------------------------------------------------------------

def _kmeans_pp_init(X: torch.Tensor, k: int) -> torch.Tensor:
    n, d = X.shape
    centers = torch.empty(k, d, dtype=X.dtype, device=X.device)
    centers[0] = X[torch.randint(0, n, (1,), device=X.device)[0]]
    for i in range(1, k):
        d2 = torch.cdist(X, centers[:i]).pow(2).min(dim=1).values
        d2 = d2.clamp(min=1e-12)
        centers[i] = X[torch.multinomial(d2 / d2.sum(), 1)[0]]
    return centers


def kmeans(X: torch.Tensor, k: int, n_init: int = 3, max_iter: int = 50,
           tol: float = 1e-6, seed: int = 0) -> torch.Tensor:
    """K-means clustering of ``X`` ``[N, D]`` into ``k`` centers ``[k, D]``."""
    n, d = X.shape
    k = min(k, n)
    X = X.to(torch.float32)
    best_centers: torch.Tensor | None = None
    best_inertia = float("inf")

    for restart in range(n_init):
        torch.manual_seed(seed + restart)
        centers = _kmeans_pp_init(X, k)
        for _ in range(max_iter):
            labels = torch.cdist(X, centers).argmin(dim=1)
            counts = torch.bincount(labels, minlength=k).to(torch.float32)
            sums = torch.zeros(k, d, dtype=torch.float32, device=X.device)
            sums.index_add_(0, labels, X)
            new_centers = sums / counts.clamp(min=1).unsqueeze(1)
            empty = counts == 0
            if empty.any():
                # Refill empty clusters with the farthest remaining points.
                d2 = torch.cdist(X, new_centers).pow(2).min(dim=1).values
                _, top_idx = d2.topk(int(empty.sum()))
                new_centers[empty] = X[top_idx]
            shift = (new_centers - centers).abs().max().item()
            centers = new_centers
            if shift < tol:
                break
        dists = torch.cdist(X, centers)
        inertia = dists.gather(1, dists.argmin(dim=1, keepdim=True)).sum().item()
        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers

    return best_centers


# ---------------------------------------------------------------------------
# Requantization (concatenate + K-means + index reassignment)
# ---------------------------------------------------------------------------

def _reassign_codes(decoded: torch.Tensor, codebooks16: torch.Tensor,
                    target_K: int, chunk_rows: int = 128) -> torch.Tensor:
    """Nearest (I, J) over K'^2 combinations per row, per block pair.

    ``decoded`` is ``[out, num_blocks, 8]``; ``codebooks16`` is
    ``[num_blocks//2, 2, K', 16]``. Returns ``codes16`` ``[out, num_blocks//2, 2]``
    int32 (K' may exceed 255).
    """
    out, num_blocks, _ = decoded.shape
    num_blocks16 = num_blocks // 2
    Kp = target_K
    device = decoded.device
    codes16 = torch.empty(out, num_blocks16, 2, dtype=torch.int32, device=device)

    for B in range(num_blocks16):
        target = torch.cat([decoded[:, 2 * B], decoded[:, 2 * B + 1]], dim=1)  # [out,16]
        C1 = codebooks16[B, 0]  # [Kp, 16]
        C2 = codebooks16[B, 1]
        S = (C1.unsqueeze(1) + C2.unsqueeze(0)).reshape(Kp * Kp, 16)  # [Kp^2, 16]

        t_norm = (target * target).sum(dim=1, keepdim=True)  # [out, 1]
        s_norm = (S * S).sum(dim=1).reshape(1, -1)  # [1, Kp^2]
        best = torch.empty(out, dtype=torch.int64, device=device)
        for r0 in range(0, out, chunk_rows):
            r1 = min(r0 + chunk_rows, out)
            ip = target[r0:r1] @ S.T  # [chunk, Kp^2]
            d2 = t_norm[r0:r1] + s_norm - 2.0 * ip
            best[r0:r1] = d2.argmin(dim=1)
        codes16[:, B, 0] = (best // Kp).to(torch.int32)
        codes16[:, B, 1] = (best % Kp).to(torch.int32)

    return codes16


def requantize_projection(codebooks: torch.Tensor, codes: torch.Tensor,
                          target_K: int, device: str = "cuda",
                          n_init: int = 2, max_iter: int = 20,
                          seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Recombine block-width-8 codebooks into block-width-16.

    Args:
        codebooks: ``[num_blocks, 2, K, 8]`` bf16.
        codes: ``[out, num_blocks, 2]`` uint8.
        target_K: per-table codebook size K' after requantization.

    Returns:
        ``(codebooks16 [num_blocks//2, 2, K', 16] bf16,
           codes16 [out, num_blocks//2, 2] int32)``.
    """
    num_blocks, n_tables, K, bw = codebooks.shape
    assert bw == 8 and n_tables == 2, f"expected block-width-8 dual-table, got {codebooks.shape}"
    assert num_blocks % 2 == 0, "block-width-16 recombination needs an even block count"
    out = codes.shape[0]
    num_blocks16 = num_blocks // 2

    cb = codebooks.to(device).to(torch.float32)
    codes_l = codes.to(device).long()
    block_idx = torch.arange(num_blocks, device=device)

    # Baseline decode (target for index reassignment).
    t0 = cb[block_idx, 0]
    t1 = cb[block_idx, 1]
    decoded = t0[block_idx, codes_l[:, :, 0]] + t1[block_idx, codes_l[:, :, 1]]
    # decoded: [out, num_blocks, 8]

    codebooks16 = torch.empty(num_blocks16, 2, target_K, 16,
                              dtype=torch.float32, device=device)
    for B in range(num_blocks16):
        for t in range(2):
            a = cb[2 * B, t]      # [K, 8]
            b = cb[2 * B + 1, t]  # [K, 8]
            # Cartesian concatenation: C[i*K + i'] = [a[i], b[i']].
            C = torch.cat([
                a.unsqueeze(1).expand(K, K, 8),
                b.unsqueeze(0).expand(K, K, 8),
            ], dim=2).reshape(K * K, 16)
            codebooks16[B, t] = kmeans(
                C, target_K, n_init=n_init, max_iter=max_iter, seed=seed + B * 2 + t,
            )

    codes16 = _reassign_codes(decoded, codebooks16, target_K)

    return codebooks16.to(torch.bfloat16).cpu(), codes16.cpu()


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_model(src_dir: Path, dst_dir: Path, requantized: dict[str, dict],
               target_K: int, shard_bytes: int = 4_000_000_000,
               verbose: bool = True, block_width: int | None = None,
               num_tables: int | None = None) -> None:
    """Stream-copy ``src_dir`` to ``dst_dir``, replacing requantized projections.

    ``requantized`` maps a projection key to ``{"codebooks", "codes",
    "coded_block_indices"}``. Non-requantized tensors are copied verbatim; the
    quantization config's top-level ``block_width`` and each requantized
    projection's ``codebook_size``/``num_coded_blocks`` are updated.

    ``num_tables`` overrides the top-level ``num_tables`` when the table axis
    changed. A replacement key that is absent from the source index (a coded
    projection materialised back into a dense ``.weight``) is appended.
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    wm = load_index(src_dir)
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    qcfg = cfg["quantization_config"]

    # Update per-projection metadata.
    for proj_key, new_tensors in requantized.items():
        parts = proj_key.split(".")
        layer_idx = int(parts[parts.index("layers") + 1])
        proj_name = parts[-1]
        meta = qcfg["layers"][str(layer_idx)][proj_name]
        meta_update = new_tensors.get("meta_update")
        if meta_update is not None:
            meta.update(meta_update)
        else:
            assert meta["mode"] != "dense", f"{proj_key} is dense, cannot requantize"
            meta["codebook_size"] = target_K
            meta["num_coded_blocks"] = meta["num_coded_blocks"] // 2
    if block_width is None:
        for new_tensors in requantized.values():
            if "codebooks" in new_tensors:
                block_width = new_tensors["codebooks"].shape[3]
                break
        else:
            block_width = 16
    qcfg["block_width"] = block_width
    if num_tables is not None:
        qcfg["num_tables"] = num_tables

    # Flatten the replacement map: tensor key -> new tensor, plus dropped keys.
    replace_map: dict[str, torch.Tensor] = {}
    drop_keys: set[str] = set()
    for proj_key, new_tensors in requantized.items():
        for suffix, t in new_tensors.items():
            if suffix in ("drop", "meta_update"):
                continue
            replace_map[f"{proj_key}.{suffix}"] = t
        for suffix in new_tensors.get("drop", []):
            drop_keys.add(f"{proj_key}.{suffix}")

    # Stream tensors in sorted-key order, splitting into shards.
    shards: list[dict[str, torch.Tensor]] = []
    current: dict[str, torch.Tensor] = {}
    current_size = 0

    def _flush() -> None:
        nonlocal current, current_size
        if current:
            shards.append(current)
            current = {}
            current_size = 0

    # Keys absent from the source index still need writing (a coded projection
    # materialised back to dense gains a ``.weight`` key that never existed).
    extra_keys = sorted(k for k in replace_map if k not in wm)

    for key in sorted(k for k in wm if k not in drop_keys) + extra_keys:
        t = replace_map.get(key)
        if t is None:
            t = load_tensor(src_dir, wm, key)
        nbytes = t.nbytes
        if current and current_size + nbytes > shard_bytes:
            _flush()
        current[key] = t
        current_size += nbytes
    _flush()

    index: dict[str, str] = {}
    if len(shards) == 1:
        save_file(shards[0], str(dst_dir / "model.safetensors"))
        for k in shards[0]:
            index[k] = "model.safetensors"
    else:
        total = len(shards)
        for i, shard in enumerate(shards, 1):
            fname = f"model-{i:05d}-of-{total:05d}.safetensors"
            if verbose:
                print(f"[write] shard {i}/{total}: {fname}")
            save_file(shard, str(dst_dir / fname))
            for k in shard:
                index[k] = fname
        (dst_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {
                    "total_size": sum(t.nbytes for shard in shards
                                      for t in shard.values())},
                 "weight_map": index},
                indent=2,
            ),
            encoding="utf-8",
        )

    out_cfg = dict(cfg)
    out_cfg["quantization_config"] = qcfg
    (dst_dir / "config.json").write_text(
        json.dumps(out_cfg, indent=2), encoding="utf-8",
    )
    # Copy every remaining non-safetensors config file (tokenizer, preprocessor,
    # generation, chat template, etc.), preserving multimodal models. The shard
    # index must NOT be copied: this run rewrites the tensors, so the source
    # index names a different number of shards than the ones written above.
    for p in src_dir.iterdir():
        if (p.is_file() and not p.name.endswith(".safetensors")
                and p.name not in ("config.json",
                                   "model.safetensors.index.json")):
            shutil.copy2(p, dst_dir / p.name)
    if verbose:
        print(f"[done] wrote {len(index)} tensors to {dst_dir}")


# ---------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------

def verify_synthetic(device: str = "cuda") -> None:
    """Sanity-check K-means + reassignment on a tiny synthetic codebook (K=4)."""
    torch.manual_seed(0)
    num_blocks, K = 4, 4
    codebooks = torch.randn(num_blocks, 2, K, 8, dtype=torch.bfloat16)
    codes = torch.randint(0, K, (16, num_blocks, 2), dtype=torch.uint8)

    w8 = decode_weight(codes, codebooks, device=device)
    cb16, codes16 = requantize_projection(codebooks, codes, target_K=K, device=device)
    w16 = decode_weight(codes16, cb16, device=device)

    err = reconstruction_error(w8.cpu(), w16.cpu())
    print("[verify] synthetic K=4, K'=4:")
    print(f"  shapes: codebooks16 {tuple(cb16.shape)}, codes16 {tuple(codes16.shape)}")
    print(f"  error: {err}")

    # Identity recombination (K'=K, no compression) should be near-zero.
    cb16_id, codes16_id = requantize_projection(
        codebooks, codes, target_K=K * K, device=device,
    )
    w16_id = decode_weight(codes16_id, cb16_id, device=device)
    err_id = reconstruction_error(w8.cpu(), w16_id.cpu())
    print(f"[verify] identity (K'=K^2={K * K}) error: {err_id} (expect ~0)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model-dir", type=Path,
                        help="Input HF model directory")
    parser.add_argument("--proj", action="append", default=[],
                        help="Projection key, e.g. model.layers.0.mlp.down_proj "
                             "(repeatable)")
    parser.add_argument("--K", type=int, default=None,
                        help="Target codebook size K'")
    parser.add_argument("--scan", type=str, default=None,
                        help="Comma-separated K values to scan, e.g. 256,512,1024")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory for the requantized model")
    parser.add_argument("--verify", action="store_true",
                        help="Run the synthetic-codebook sanity check and exit")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Compute device (cuda/cpu)")
    parser.add_argument("--n-init", type=int, default=2,
                        help="K-means restarts per block pair")
    parser.add_argument("--max-iter", type=int, default=20,
                        help="K-means Lloyd iterations per restart")
    args = parser.parse_args()

    if args.verify:
        verify_synthetic(args.device)
        return

    if args.model_dir is None or not args.proj:
        parser.error("--model-dir and --proj are required (or use --verify)")

    ks = [int(x) for x in args.scan.split(",")] if args.scan else [args.K]

    requantized_out: dict[str, dict] = {}
    for proj_key in args.proj:
        proj = load_projection(args.model_dir, proj_key)
        meta = proj["meta"]
        codebooks = proj["codebooks"]
        codes = proj["codes"]
        print(f"[proj] {proj_key}: codebooks {tuple(codebooks.shape)}, "
              f"codes {tuple(codes.shape)}, K={meta['codebook_size']}, "
              f"num_coded={meta['num_coded_blocks']}")

        w8 = decode_weight(codes, codebooks, device=args.device).cpu()
        for K in ks:
            print(f"[requantize] K'={K} ...")
            cb16, codes16 = requantize_projection(codebooks, codes, K,
                                                  device=args.device,
                                                  n_init=args.n_init,
                                                  max_iter=args.max_iter)
            w16 = decode_weight(codes16, cb16, device=args.device).cpu()
            err = reconstruction_error(w8, w16)
            print(f"  K'={K}: max_rel={err['max_rel']:.4%} "
                  f"mean_rel={err['mean_rel']:.4%} frob_rel={err['frob_rel']:.4%}")
            if args.out_dir is not None and K == ks[-1]:
                # Keep only the last K for the output model.
                requantized_out[proj_key] = {
                    "codebooks": cb16,
                    "codes": codes16,
                    "coded_block_indices": proj["coded_block_indices"][::2] // 2,
                }

    if args.out_dir is not None and requantized_out:
        save_model(args.model_dir, args.out_dir, requantized_out, ks[-1])


if __name__ == "__main__":
    main()
