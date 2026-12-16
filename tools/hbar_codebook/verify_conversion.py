#!/usr/bin/env python3
"""Verify numerical consistency between native source and converted HF output.

For each projection in each layer, reconstructs the weight matrix from both
the native source and the converted safetensors, then checks:
  - Dense projections: exact bitwise match (max absolute error == 0)
  - Coded projections: BF16 round-trip consistency (max abs error == 0 after
    both sides are reconstructed in FP32 and compared)

Usage:
  # 0.6B full verification
  python verify_conversion.py --src models/qwen3-0.6b-50-native-public \
      --dst models/qwen3-0.6b-native-codebook-hf

  # 32B spot-check layers 0, 10, 40, 63
  python verify_conversion.py --src models/qwen3-32b-50-native-public \
      --dst models/qwen3-32b-native-codebook-hf --layers 0,10,40,63
"""

import argparse
import json
import math
import sys
from pathlib import Path

import safetensors
import torch
from safetensors.torch import load_file

PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SCOPE = {
    "q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn",
    "o_proj": "self_attn",
    "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp",
}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _load_hf_tensors(dst: Path) -> dict[str, torch.Tensor]:
    index_path = dst / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_bytes())["weight_map"]
        shards: set[str] = set(index.values())
        tensors: dict[str, torch.Tensor] = {}
        for shard in shards:
            tensors.update(load_file(str(dst / shard), device="cpu"))
        return tensors
    return load_file(str(dst / "model.safetensors"), device="cpu")


def _decode_coded_hf(hf: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    """Reconstruct weight from packed HF tensors (identity basis, coded-only)."""
    codes = hf[f"{prefix}.codes"].long()       # [out, num_blocks, 2]
    codebooks = hf[f"{prefix}.codebooks"]      # [num_blocks, 2, K, 8]
    scales = hf[f"{prefix}.scales"].float()    # [out]

    out, num_blocks, _ = codes.shape
    K, width = codebooks.shape[2], codebooks.shape[3]

    block_idx = torch.arange(num_blocks)
    t0 = codebooks[block_idx, 0, :, :]  # [num_blocks, K, 8]
    t1 = codebooks[block_idx, 1, :, :]

    c0 = codes[:, :, 0]  # [out, num_blocks]
    c1 = codes[:, :, 1]

    # gather: [out, num_blocks, 8]
    decoded = t0[block_idx, c0].float() + t1[block_idx, c1].float()
    # [out, num_blocks * 8]
    weight = decoded.reshape(out, num_blocks * width)
    return (weight * scales[:, None]).to(torch.bfloat16)


def _decode_mixed_hf(hf: dict[str, torch.Tensor], prefix: str,
                     basis_vectors: torch.Tensor | None,
                     basis_type: str) -> torch.Tensor:
    """Reconstruct weight from packed HF tensors (32B mixed/coded projection)."""
    codes = hf[f"{prefix}.codes"].long()
    codebooks = hf[f"{prefix}.codebooks"]
    scales = hf[f"{prefix}.scales"].float()
    coded_block_indices = hf[f"{prefix}.coded_block_indices"]

    out, num_coded, _ = codes.shape
    block_idx = torch.arange(num_coded)

    t0 = codebooks[block_idx, 0]  # [num_coded, K, 8]
    t1 = codebooks[block_idx, 1]
    decoded = t0[block_idx, codes[:, :, 0]].float() + t1[block_idx, codes[:, :, 1]].float()

    # Determine full input dimension from partition (all blocks width=8)
    if f"{prefix}.dense_values" in hf:
        dense_vals = hf[f"{prefix}.dense_values"].float()
        dense_block_indices = hf[f"{prefix}.dense_block_indices"]
        num_dense = len(dense_block_indices)
        total_blocks = num_coded + num_dense
    else:
        dense_vals = None
        total_blocks = num_coded

    in_dim = total_blocks * 8
    coefficients = torch.zeros(out, in_dim, dtype=torch.float32)

    for i, blk_idx in enumerate(coded_block_indices.tolist()):
        col_start = blk_idx * 8
        coefficients[:, col_start:col_start + 8] = decoded[:, i, :]

    if dense_vals is not None:
        for i, blk_idx in enumerate(dense_block_indices.tolist()):
            col_start = blk_idx * 8
            coefficients[:, col_start:col_start + 8] = dense_vals[:, i * 8:(i + 1) * 8]

    # Apply basis Q^T: for 32B DCT+Householder, Q^T on coefficient domain
    if basis_vectors is not None:
        coefficients = _apply_qt(basis_vectors, coefficients, basis_type)

    return (coefficients * scales[:, None]).to(torch.bfloat16)


def _dct(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    n = x.shape[-1]
    angle = torch.arange(n, dtype=x.dtype, device=x.device) * (math.pi / (2 * n))
    spectrum = torch.fft.rfft(torch.cat((x, x.flip(-1)), dim=-1), dim=-1)[..., :n]
    result = (spectrum * torch.polar(torch.ones_like(angle), -angle)).real
    scale = torch.full_like(angle, math.sqrt(2 / n) / 2)
    scale[0] = 1 / (2 * math.sqrt(n))
    return result * scale


def _idct(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    n = x.shape[-1]
    angle = torch.arange(n, dtype=x.dtype, device=x.device) * (math.pi / (2 * n))
    scale = torch.full_like(angle, math.sqrt(2 * n))
    scale[0] = 2 * math.sqrt(n)
    spectrum = x * scale * torch.polar(torch.ones_like(angle), angle)
    spectrum = torch.cat((spectrum, torch.zeros_like(spectrum[..., :1])), dim=-1)
    return torch.fft.irfft(spectrum, n=2 * n, dim=-1)[..., :n]


def _apply_qt(vectors: torch.Tensor, x: torch.Tensor, basis_type: str) -> torch.Tensor:
    """Apply Q^T (inverse basis transform) to rows of x."""
    v = vectors.float()
    y = x.float()
    for row in reversed(v.unbind(0)):
        y = y - (2 * (y @ row) / row.square().sum()).unsqueeze(-1) * row
    if basis_type == "dct":
        y = _idct(y)
    return y


# ---------------------------------------------------------------------------
# 0.6B verification
# ---------------------------------------------------------------------------

def verify_tree(src: Path, dst: Path, layers: list[int] | None,
                verbose: bool) -> tuple[int, int]:
    from safetensors.torch import load_file as _load

    print(f"[0.6B] Loading source …")
    raw = json.loads((src / "tree.json").read_bytes())
    src_tensors: dict[str, torch.Tensor] = {}
    with safetensors.safe_open(str(src / "payload.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            src_tensors[k] = f.get_tensor(k)

    def resolve(node):
        if isinstance(node, dict):
            if set(node) == {"$tensor"}:
                return src_tensors[node["$tensor"]]
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    tree = resolve(raw)
    cg = tree["compressed_group"]
    projs = cg["projections"]
    cfg = tree["config"]
    num_layers = cfg["num_hidden_layers"]
    all_layers = list(range(num_layers)) if layers is None else layers

    print(f"[0.6B] Loading HF output …")
    hf = _load_hf_tensors(dst)
    qc = json.loads((dst / "config.json").read_bytes())["quantization_config"]

    passed = failed = 0
    for layer_idx in all_layers:
        for proj_name in PROJ_NAMES:
            proj_key_native = f"l{layer_idx}_{proj_name}"
            scope = SCOPE[proj_name]
            hf_prefix = f"model.layers.{layer_idx}.{scope}.{proj_name}"
            proj_meta = qc["layers"][str(layer_idx)].get(proj_name, {})

            if proj_key_native not in projs:
                # dense: compare weight directly
                hf_w = hf.get(f"{hf_prefix}.weight")
                if hf_w is None:
                    if verbose:
                        print(f"  SKIP {hf_prefix} (no weight in HF)")
                    continue
                # native weight is in base dict
                native_w = tree["base"].get(f"layers.{layer_idx}.{scope}.{proj_name}.weight")
                if native_w is None:
                    continue
                err = (hf_w.float() - native_w.float()).abs().max().item()
                if err == 0.0:
                    passed += 1
                    if verbose:
                        print(f"  PASS (dense) {hf_prefix}  err=0")
                else:
                    failed += 1
                    print(f"  FAIL (dense) {hf_prefix}  max_err={err:.2e}")
                continue

            proj_spec = projs[proj_key_native]
            # Reconstruct native weight
            blocks = proj_spec["blocks"]
            tables = cg["tables"]
            out_f, in_f = proj_spec["physical_shape"]
            shape = (out_f, (in_f + 7) // 8 * 8)
            native_coeff = torch.zeros(shape, dtype=torch.float32)
            for col, blk in enumerate(blocks):
                c = blk["codes"].long()  # [out, 2]
                t0 = tables[blk["tables"][0]].float()  # [K, 8]
                t1 = tables[blk["tables"][1]].float()  # [K, 8]
                vals = t0[c[:, 0]] + t1[c[:, 1]]  # [out, 8]
                native_coeff[:, col * 8:(col + 1) * 8] = vals
            native_w = (native_coeff[:, :in_f] * proj_spec["scales"].float()[:, None]).bfloat16()

            # Reconstruct HF weight
            hf_w = _decode_coded_hf(hf, hf_prefix)

            err = (hf_w.float() - native_w.float()).abs().max().item()
            if err == 0.0:
                passed += 1
                if verbose:
                    print(f"  PASS {hf_prefix}  err=0")
            else:
                failed += 1
                print(f"  FAIL {hf_prefix}  max_err={err:.2e}")

    return passed, failed


# ---------------------------------------------------------------------------
# 32B verification
# ---------------------------------------------------------------------------

def _load_layer_32b(src: Path, layer_idx: int) -> dict:
    stem = src / f"layer{layer_idx}"
    st_path = stem.with_suffix(".safetensors")
    raw = json.loads(stem.with_suffix(".json").read_bytes())
    tensors: dict[str, torch.Tensor] = {}
    with safetensors.safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    def resolve(node):
        if isinstance(node, dict):
            if set(node) == {"$tensor"}:
                return tensors[node["$tensor"]]
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(raw)


def _reconstruct_native_32b(proj_spec: dict, basis_spec: dict | None) -> torch.Tensor:
    mode = proj_spec["mode"]
    if mode == "dense":
        return proj_spec["weight"]

    blocks_dict = proj_spec["blocks"]
    block_indices = sorted(int(k) for k in blocks_dict.keys())
    partition = proj_spec["partition"]

    ends = [0]
    for d in partition:
        ends.append(ends[-1] + int(d))
    bounds = list(zip(ends[:-1], ends[1:]))

    num_in = sum(partition)
    scales = proj_spec["scales"].float()
    out_f = len(scales)
    coefficients = torch.zeros(out_f, num_in, dtype=torch.float32)

    for blk_idx in block_indices:
        blk = blocks_dict[str(blk_idx)]
        c = blk["codes"].long()
        t0 = blk["tables"][0].float()
        t1 = blk["tables"][1].float()
        vals = t0[c[:, 0]] + t1[c[:, 1]]
        lo, hi = bounds[blk_idx]
        coefficients[:, lo:hi] = vals

    if "dense_values" in proj_spec:
        dense_ids = proj_spec["dense_blocks"]
        dv = proj_spec["dense_values"].float()
        for i, blk_idx in enumerate(dense_ids):
            lo, hi = bounds[blk_idx]
            coefficients[:, lo:hi] = dv[:, i * 8:(i + 1) * 8]

    if basis_spec is not None and basis_spec.get("fixed") != "identity" and "vectors" in basis_spec:
        coefficients = _apply_qt(basis_spec["vectors"], coefficients, basis_spec.get("fixed", "dct"))

    return (coefficients * scales[:, None]).bfloat16()


BASIS_GROUP = {
    "q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv",
    "o_proj": "o",
    "gate_proj": "gate_up", "up_proj": "gate_up",
    "down_proj": "down",
}


def verify_layered(src: Path, dst: Path, layers: list[int] | None,
                   verbose: bool) -> tuple[int, int]:
    cfg = json.loads((src / "config.json").read_bytes())
    num_layers = cfg["num_hidden_layers"]
    all_layers = list(range(num_layers)) if layers is None else layers

    print(f"[32B] Loading HF output …")
    hf = _load_hf_tensors(dst)
    qc = json.loads((dst / "config.json").read_bytes())["quantization_config"]

    passed = failed = 0
    for layer_idx in all_layers:
        print(f"  Verifying layer {layer_idx} …")
        payload = _load_layer_32b(src, layer_idx)
        bases = payload["bases"]

        for proj_name in PROJ_NAMES:
            if proj_name not in payload["projections"]:
                continue
            proj_spec = payload["projections"][proj_name]
            group = BASIS_GROUP[proj_name]
            basis_spec = bases.get(group)
            scope = SCOPE[proj_name]
            hf_prefix = f"model.layers.{layer_idx}.{scope}.{proj_name}"
            proj_meta = qc["layers"][str(layer_idx)].get(proj_name, {})

            native_w = _reconstruct_native_32b(proj_spec, basis_spec)

            if proj_spec["mode"] == "dense":
                hf_w = hf.get(f"{hf_prefix}.weight")
                if hf_w is None:
                    continue
            else:
                # get basis vectors from HF if present
                basis_ref = proj_meta.get("basis_ref")
                hf_basis = hf[basis_ref] if basis_ref and basis_ref in hf else None
                basis_type = proj_meta.get("basis_type", "dct")
                hf_w = _decode_mixed_hf(hf, hf_prefix, hf_basis, basis_type)

            err = (hf_w.float() - native_w.float()).abs().max().item()
            if err == 0.0:
                passed += 1
                if verbose:
                    print(f"    PASS {proj_name}  err=0")
            else:
                failed += 1
                print(f"    FAIL {proj_name}  max_err={err:.2e}")

    return passed, failed


# ---------------------------------------------------------------------------
# Qwen3.8-27B verification
# ---------------------------------------------------------------------------

def _decode_native_qwen38(books: torch.Tensor, codes: torch.Tensor,
                          scales: torch.Tensor) -> torch.Tensor:
    """Reconstruct a weight from native block-major tensors.

    books  [blocks,2,K,8]  bf16
    codes  [blocks,out,2]  uint8 (block-major)
    scales [out]           bf16
    """
    blocks = books.shape[0]
    out = codes.shape[1]
    bidx = torch.arange(blocks)
    t0 = books[bidx, 0].float()  # [blocks,K,8]
    t1 = books[bidx, 1].float()
    codes_row = codes.permute(1, 0, 2).contiguous().long()  # [out,blocks,2]
    decoded = t0[bidx, codes_row[:, :, 0]].float() + t1[bidx, codes_row[:, :, 1]].float()
    return (decoded.reshape(out, -1) * scales.float()[:, None]).bfloat16()


def verify_qwen38(src: Path, dst: Path, layers: list[int] | None,
                  verbose: bool) -> tuple[int, int]:
    deployment = json.loads((src / "deployment.json").read_bytes())
    descriptions = deployment["descriptions"]
    manifest = deployment["tensors"]

    cache: dict[str, torch.Tensor] = {}

    def load_named(name: str) -> torch.Tensor:
        if name not in cache:
            row = manifest[name]
            with safetensors.safe_open(str(src / row["path"]), framework="pt",
                                       device="cpu") as f:
                cache[name] = f.get_tensor(name)
        return cache[name]

    print(f"[27B] Loading HF output …")
    hf = _load_hf_tensors(dst)

    passed = failed = 0
    for mod_path, desc in descriptions.items():
        parts = mod_path.split(".")
        li = parts.index("layers")
        layer_idx = int(parts[li + 1])
        if layers is not None and layer_idx not in layers:
            continue
        scope = parts[li + 2]
        for proj_name, lin in desc["linears"].items():
            hf_prefix = f"{mod_path}.{proj_name}"
            if lin["kind"] == "linear":
                native_w = load_named(f"{mod_path}.{proj_name}.weight")
                hf_w = hf.get(f"{hf_prefix}.weight")
                if hf_w is None:
                    continue
            else:
                books = load_named(f"{mod_path}.{proj_name}.books")
                codes = load_named(f"{mod_path}.{proj_name}.codes")
                scales = load_named(f"{mod_path}.{proj_name}.scales")
                native_w = _decode_native_qwen38(books, codes, scales)
                hf_w = _decode_coded_hf(hf, hf_prefix)

            err = (hf_w.float() - native_w.float()).abs().max().item()
            if err == 0.0:
                passed += 1
                if verbose:
                    print(f"  PASS {hf_prefix}  err=0")
            else:
                failed += 1
                print(f"  FAIL {hf_prefix}  max_err={err:.2e}")

    return passed, failed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--dst", required=True, type=Path)
    parser.add_argument("--layers", type=str, default=None,
                        help="Comma-separated layer indices to check (default: all)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    layers = [int(x) for x in args.layers.split(",")] if args.layers else None

    # Detect format
    if (args.src / "tree.json").exists():
        passed, failed = verify_tree(args.src, args.dst, layers, args.verbose)
    else:
        dep = args.src / "deployment.json"
        schema = json.loads(dep.read_bytes()).get("schema") if dep.exists() else None
        if schema == "qwen38-standalone-compressed-v1":
            passed, failed = verify_qwen38(args.src, args.dst, layers, args.verbose)
        else:
            passed, failed = verify_layered(args.src, args.dst, layers, args.verbose)

    total = passed + failed
    print(f"\n{'='*50}")
    print(f"Result: {passed}/{total} projections PASSED")
    if failed:
        print(f"FAILED: {failed} projection(s) — see above")
        sys.exit(1)
    else:
        print("All checks passed ✓")


if __name__ == "__main__":
    main()
