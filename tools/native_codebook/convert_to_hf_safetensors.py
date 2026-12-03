#!/usr/bin/env python3
"""Convert Qwen3 native codebook checkpoints to HuggingFace safetensors format.

Supports:
  - Qwen3-0.6B: single tree.json + payload.safetensors (identity basis)
  - Qwen3-32B: per-layer layerN.json + layerN.safetensors + extra.* (DCT+Householder basis)
  - Qwen3.8-27B: deployment.json (schema qwen38-standalone-compressed-v1)
    + per-tensor .books/.codes/.scales safetensors (identity basis)

Output: standard HF directory with sharded safetensors, model.safetensors.index.json,
config.json (with quantization_config), and copied tokenizer files.

Usage:
  python convert_to_hf_safetensors.py --src <native_dir> --dst <output_dir> [--shard-gb 4]
"""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import safetensors
import torch
from safetensors.torch import load_file, save_file

PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJS = ("gate_proj", "up_proj", "down_proj")
SCOPE = {p: "self_attn" for p in ATTN_PROJS}
SCOPE.update({p: "mlp" for p in MLP_PROJS})
BASIS_GROUP = {
    "q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv",
    "o_proj": "o",
    "gate_proj": "gate_up", "up_proj": "gate_up",
    "down_proj": "down",
}
TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
    "generation_config.json", "chat_template.jinja",
    "special_tokens_map.json", "vocab.json", "merges.txt",
    # Multimodal (Qwen3.5 VL) processor configs.
    "preprocessor_config.json", "video_preprocessor_config.json",
)


def detect_format(src: Path) -> str:
    if (src / "tree.json").exists() and (src / "payload.safetensors").exists():
        return "tree"
    dep = src / "deployment.json"
    if dep.exists():
        schema = json.loads(dep.read_bytes()).get("schema")
        if schema == "qwen38-standalone-compressed-v1":
            return "qwen38"
        if (src / "extra.safetensors").exists():
            return "layered"
    raise ValueError(
        f"Cannot detect format in {src}: expected either "
        "tree.json+payload.safetensors, deployment.json+extra.safetensors, "
        "or a qwen38-standalone-compressed-v1 deployment.json"
    )


# ---------------------------------------------------------------------------
# Tensor resolution helpers
# ---------------------------------------------------------------------------

def _make_resolver(tensors: dict[str, torch.Tensor]):
    """Return a function that recursively resolves {$tensor: key} references."""
    def resolve(node):
        if isinstance(node, dict):
            if set(node) == {"$tensor"}:
                return tensors[node["$tensor"]]
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node
    return resolve


def _load_layer_tensors(stem: Path, device: str = "cpu") -> dict:
    """Load a layerN.json alongside its layerN.safetensors and resolve refs."""
    json_path = stem.with_suffix(".json")
    st_path = stem.with_suffix(".safetensors")
    raw = json.loads(json_path.read_bytes())
    tensors = load_file(str(st_path), device=device) if st_path.exists() else {}
    return _make_resolver(tensors)(raw)


# ---------------------------------------------------------------------------
# Pack a single projection into flat tensors
# ---------------------------------------------------------------------------

def _pack_coded_proj_06b(proj_spec: dict, tables: dict[str, torch.Tensor],
                          proj_key: str) -> dict[str, torch.Tensor]:
    """Pack a 0.6B coded projection into {codes, codebooks, scales} tensors.

    proj_spec and tables must already be tensor-resolved (no $tensor refs).

    Returns a dict keyed by flat HF tensor name suffix:
      codes           uint8  [out, num_blocks, 2]
      codebooks       bf16   [num_blocks, 2, K, 8]
      scales          bf16   [out]
    """
    blocks = proj_spec["blocks"]

    codes_list: list[torch.Tensor] = []
    book0_list: list[torch.Tensor] = []
    book1_list: list[torch.Tensor] = []

    for blk in blocks:
        # After resolve(), blk["codes"] is a tensor and blk["tables"] is
        # a list of string keys into the cg["tables"] dict.
        codes_list.append(blk["codes"])        # [out, 2] uint8
        book0_list.append(tables[blk["tables"][0]])  # [K, 8] bf16
        book1_list.append(tables[blk["tables"][1]])  # [K, 8] bf16

    # [num_blocks, out, 2] -> [out, num_blocks, 2]
    codes = torch.stack(codes_list, dim=0).permute(1, 0, 2).contiguous()
    # [num_blocks, 2, K, 8]
    codebooks = torch.stack([
        torch.stack(book0_list, dim=0),
        torch.stack(book1_list, dim=0),
    ], dim=1).contiguous()
    scales = proj_spec["scales"].contiguous()  # [out] bf16

    return {
        f"{proj_key}.codes": codes,
        f"{proj_key}.codebooks": codebooks,
        f"{proj_key}.scales": scales,
        f"{proj_key}.coded_block_indices": torch.arange(codes.shape[1], dtype=torch.int32),
    }


def _pack_proj_32b(proj_spec: dict, proj_key: str) -> dict[str, torch.Tensor]:
    """Pack a 32B projection (already tensor-resolved) into flat tensors.

    For mode='dense': returns {proj_key.weight: tensor}
    For mode='mixed':
      - codes           uint8  [out, num_coded_blocks, 2]
      - codebooks       bf16   [num_coded_blocks, 2, K, 8]
      - scales          bf16   [out]
      - dense_values    bf16   [out, num_dense_blocks*8]  (if present)
      - coded_block_indices  int32 [num_coded_blocks]
      - dense_block_indices  int32 [num_dense_blocks]  (if dense_values present)
    """
    mode = proj_spec["mode"]
    if mode == "dense":
        return {f"{proj_key}.weight": proj_spec["weight"]}

    # mixed mode
    blocks_dict = proj_spec["blocks"]  # {str(block_idx): {codes, tables}}
    block_indices = sorted(int(k) for k in blocks_dict.keys())

    codes_list, book0_list, book1_list = [], [], []
    for idx in block_indices:
        blk = blocks_dict[str(idx)]
        codes_list.append(blk["codes"])
        book0_list.append(blk["tables"][0])
        book1_list.append(blk["tables"][1])

    # Determine K from first table
    K = book0_list[0].shape[0]

    # codes: each blk codes is [out, 2] uint8
    codes = torch.stack(codes_list, dim=0).permute(1, 0, 2).contiguous()  # [out, num_coded_blocks, 2]
    codebooks = torch.stack([
        torch.stack(book0_list, dim=0),
        torch.stack(book1_list, dim=0),
    ], dim=1).contiguous()  # [num_coded_blocks, 2, K, 8]
    scales = proj_spec["scales"].contiguous()  # [out]

    result = {
        f"{proj_key}.codes": codes,
        f"{proj_key}.codebooks": codebooks,
        f"{proj_key}.scales": scales,
        f"{proj_key}.coded_block_indices": torch.tensor(block_indices, dtype=torch.int32),
    }

    if "dense_values" in proj_spec:
        dense_ids = proj_spec["dense_blocks"]
        result[f"{proj_key}.dense_values"] = proj_spec["dense_values"]
        result[f"{proj_key}.dense_block_indices"] = torch.tensor(dense_ids, dtype=torch.int32)

    return result


# ---------------------------------------------------------------------------
# Quantization config metadata builders
# ---------------------------------------------------------------------------

def _proj_meta_06b(proj_spec: dict, tables: dict[str, torch.Tensor]) -> dict:
    """Build per-projection quantization metadata for 0.6B."""
    blocks = proj_spec["blocks"]
    K = tables[blocks[0]["tables"][0]].shape[0]
    return {
        "mode": "coded",
        "codebook_size": K,
        "num_coded_blocks": len(blocks),
        "num_dense_blocks": 0,
        "basis_type": "identity",
        "basis_ref": None,
    }


def _proj_meta_32b(proj_spec: dict, basis_type: str, basis_ref: str | None) -> dict:
    """Build per-projection quantization metadata for 32B."""
    mode = proj_spec["mode"]
    if mode == "dense":
        return {"mode": "dense"}
    blocks_dict = proj_spec["blocks"]
    # K from first coded block
    first_key = sorted(blocks_dict.keys(), key=int)[0]
    K = blocks_dict[first_key]["tables"][0].shape[0]
    num_coded = len(blocks_dict)
    num_dense = len(proj_spec.get("dense_blocks", []))
    return {
        "mode": "coded" if num_dense == 0 else "mixed",
        "codebook_size": K,
        "num_coded_blocks": num_coded,
        "num_dense_blocks": num_dense,
        "basis_type": basis_type,
        "basis_ref": basis_ref,
    }


# ---------------------------------------------------------------------------
# 0.6B conversion
# ---------------------------------------------------------------------------

def convert_tree(src: Path, dst: Path, shard_bytes: int, verbose: bool) -> None:
    print(f"[0.6B] Loading tree.json and payload.safetensors from {src}")
    raw_tree = json.loads((src / "tree.json").read_bytes())
    if raw_tree.get("schema") != "orientation-native-deployment-v1":
        raise ValueError(f"Unsupported tree schema: {raw_tree.get('schema')}")

    payload_tensors: dict[str, torch.Tensor] = {}
    with safetensors.safe_open(str(src / "payload.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            payload_tensors[k] = f.get_tensor(k)

    resolve = _make_resolver(payload_tensors)
    tree = resolve(raw_tree)

    cfg = tree["config"]
    base = tree["base"]
    cg = tree["compressed_group"]
    projs = cg["projections"]
    num_layers = cfg["num_hidden_layers"]

    contract = tree["orientation_contract"]
    if contract.get("basis") != "true_identity_no_transform":
        raise ValueError("Unexpected orientation contract; only identity basis supported")

    quant_layers: dict[str, dict] = {}
    all_tensors: dict[str, torch.Tensor] = {}

    # Non-quantized base tensors
    for hf_key, ref in raw_tree["base"].items():
        all_tensors[f"model.{hf_key}"] = payload_tensors[ref["$tensor"]]

    print(f"[0.6B] Converting {num_layers} layers, {len(projs)} projections …")
    for layer_idx in range(num_layers):
        layer_meta: dict[str, dict] = {}
        # Norm weights already in base tensors above
        for proj_name in PROJ_NAMES:
            proj_key_native = f"l{layer_idx}_{proj_name}"
            scope = SCOPE[proj_name]
            hf_prefix = f"model.layers.{layer_idx}.{scope}.{proj_name}"

            if proj_key_native not in projs:
                # dense — weight already in base dict
                layer_meta[proj_name] = {"mode": "dense"}
                continue

            proj_spec = projs[proj_key_native]
            meta = _proj_meta_06b(proj_spec, cg["tables"])
            layer_meta[proj_name] = meta

            packed = _pack_coded_proj_06b(proj_spec, cg["tables"], hf_prefix)
            all_tensors.update(packed)

        quant_layers[str(layer_idx)] = layer_meta
        if verbose and layer_idx % 5 == 0:
            print(f"  layer {layer_idx}/{num_layers} done")

    quantization_config = {
        "quant_method": "native_codebook",
        "block_width": 8,
        "num_tables": 2,
        "version": "1.0",
        "layers": quant_layers,
    }
    _write_output(src, dst, cfg, quantization_config, all_tensors, shard_bytes, verbose)


# ---------------------------------------------------------------------------
# 32B conversion
# ---------------------------------------------------------------------------

def convert_layered(src: Path, dst: Path, shard_bytes: int, verbose: bool) -> None:
    print(f"[32B] Reading deployment.json from {src}")
    deployment = json.loads((src / "deployment.json").read_bytes())
    num_layers = json.loads((src / "config.json").read_bytes())["num_hidden_layers"]

    # extra tensors (embed, norm, lm_head)
    extra_keys = json.loads((src / "extra.json").read_bytes())
    extra_tensors: dict[str, torch.Tensor] = {}
    with safetensors.safe_open(str(src / "extra.safetensors"), framework="pt", device="cpu") as f:
        for logical, ref in extra_keys.items():
            extra_tensors[logical] = f.get_tensor(ref["$tensor"])

    all_tensors: dict[str, torch.Tensor] = {}
    # Remap extra keys to standard HF names
    for logical, t in extra_tensors.items():
        all_tensors[logical] = t  # already HF-style: model.embed_tokens.weight, etc.

    cfg = json.loads((src / "config.json").read_bytes())
    # Track basis tensors already written (basis_key -> hf tensor name)
    written_bases: dict[str, str] = {}  # (layer_idx, group) -> hf key
    quant_layers: dict[str, dict] = {}

    print(f"[32B] Converting {num_layers} layers (streaming) …")
    for layer_idx in range(num_layers):
        stem = src / f"layer{layer_idx}"
        payload = _load_layer_tensors(stem, device="cpu")

        # Norm / other base weights
        for rel_name, t in payload["other"].items():
            all_tensors[f"model.layers.{layer_idx}.{rel_name}"] = t

        # Bases: DCT+Householder reflection vectors, one per basis group
        bases = payload["bases"]
        layer_basis_refs: dict[str, str | None] = {}  # group -> hf tensor key or None
        layer_basis_types: dict[str, str] = {}
        for group_name, bspec in bases.items():
            basis_type = bspec.get("fixed", "dct")
            if basis_type == "identity" or "vectors" not in bspec:
                layer_basis_refs[group_name] = None
                layer_basis_types[group_name] = "identity"
            else:
                hf_basis_key = f"model.layers.{layer_idx}.native_codebook_basis.{group_name}"
                all_tensors[hf_basis_key] = bspec["vectors"]
                layer_basis_refs[group_name] = hf_basis_key
                layer_basis_types[group_name] = basis_type

        layer_meta: dict[str, dict] = {}
        for proj_name in PROJ_NAMES:
            if proj_name not in payload["projections"]:
                layer_meta[proj_name] = {"mode": "dense"}
                continue

            proj_spec = payload["projections"][proj_name]
            group = BASIS_GROUP[proj_name]
            basis_type = layer_basis_types.get(group, "identity")
            basis_ref = layer_basis_refs.get(group)
            scope = SCOPE[proj_name]
            hf_prefix = f"model.layers.{layer_idx}.{scope}.{proj_name}"

            meta = _proj_meta_32b(proj_spec, basis_type, basis_ref)
            layer_meta[proj_name] = meta

            if proj_spec["mode"] == "dense":
                all_tensors[f"{hf_prefix}.weight"] = proj_spec["weight"]
            else:
                packed = _pack_proj_32b(proj_spec, hf_prefix)
                all_tensors.update(packed)

        quant_layers[str(layer_idx)] = layer_meta
        if verbose and layer_idx % 5 == 0:
            print(f"  layer {layer_idx}/{num_layers} done")

    quantization_config = {
        "quant_method": "native_codebook",
        "block_width": 8,
        "num_tables": 2,
        "version": "1.0",
        "layers": quant_layers,
    }
    _write_output(src, dst, cfg, quantization_config, all_tensors, shard_bytes, verbose)


# ---------------------------------------------------------------------------
# Qwen3.8-27B conversion
# ---------------------------------------------------------------------------

def convert_qwen38(src: Path, dst: Path, shard_bytes: int, verbose: bool) -> None:
    print(f"[27B] Reading deployment.json from {src}")
    deployment = json.loads((src / "deployment.json").read_bytes())
    if deployment.get("schema") != "qwen38-standalone-compressed-v1":
        raise ValueError(f"Unsupported deployment schema: {deployment.get('schema')}")
    cfg = json.loads((src / "config.json").read_bytes())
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

    all_tensors: dict[str, torch.Tensor] = {}
    quant_layers: dict[str, dict] = {}

    # Coded projections: normalize books->codebooks, codes block-major->row-major,
    # and synthesize identity coded_block_indices (no reordering, no dense blocks).
    # The HF key keeps the native `model.language_model.layers.*` prefix so that
    # vLLM's Qwen3-VL mapper (model.language_model. -> language_model.model.) applies.
    for mod_path, desc in descriptions.items():
        parts = mod_path.split(".")
        li = parts.index("layers")
        layer_idx = parts[li + 1]
        layer_meta = quant_layers.setdefault(layer_idx, {})
        for proj_name, lin in desc["linears"].items():
            hf_prefix = f"{mod_path}.{proj_name}"
            if lin["kind"] == "linear":
                layer_meta[proj_name] = {"mode": "dense"}
                continue
            books = load_named(f"{mod_path}.{proj_name}.books")   # [blocks,2,K,8]
            codes = load_named(f"{mod_path}.{proj_name}.codes")   # [blocks,out,2]
            scales = load_named(f"{mod_path}.{proj_name}.scales")  # [out]
            num_coded = books.shape[0]
            K = books.shape[2]
            all_tensors[f"{hf_prefix}.codebooks"] = books
            all_tensors[f"{hf_prefix}.codes"] = codes.permute(1, 0, 2).contiguous()
            all_tensors[f"{hf_prefix}.scales"] = scales
            all_tensors[f"{hf_prefix}.coded_block_indices"] = torch.arange(
                num_coded, dtype=torch.int32)
            layer_meta[proj_name] = {
                "mode": "coded",
                "codebook_size": K,
                "num_coded_blocks": num_coded,
                "num_dense_blocks": 0,
                "basis_type": "identity",
                "basis_ref": None,
            }
            if verbose:
                print(f"  {mod_path}.{proj_name}: coded K={K} blocks={num_coded}")

    # Everything else (dense weights, norms, conv/SSM params, embed/lm_head,
    # vision, MTP) is copied under its native key, which already matches the
    # dense HF checkpoint naming (model.language_model.* / model.visual.* /
    # lm_head.* / mtp.*).
    for name in manifest:
        if name.endswith((".books", ".codes", ".scales")):
            continue
        all_tensors[name] = load_named(name)

    quantization_config = {
        "quant_method": "native_codebook",
        "block_width": 8,
        "num_tables": 2,
        "version": "1.0",
        "layers": quant_layers,
    }
    _write_output(src, dst, cfg, quantization_config, all_tensors, shard_bytes, verbose)


# ---------------------------------------------------------------------------
# Output writer: shard safetensors + config.json + tokenizer files
# ---------------------------------------------------------------------------

def _write_output(src: Path, dst: Path, cfg: dict, quantization_config: dict,
                  all_tensors: dict[str, torch.Tensor],
                  shard_bytes: int, verbose: bool) -> None:
    dst.mkdir(parents=True, exist_ok=True)

    # Build shards
    shards: list[dict[str, torch.Tensor]] = []
    current_shard: dict[str, torch.Tensor] = {}
    current_size = 0

    for key in sorted(all_tensors.keys()):
        t = all_tensors[key]
        nbytes = t.nbytes
        if current_shard and current_size + nbytes > shard_bytes:
            shards.append(current_shard)
            current_shard = {}
            current_size = 0
        current_shard[key] = t
        current_size += nbytes
    if current_shard:
        shards.append(current_shard)

    index: dict[str, str] = {}
    if len(shards) == 1:
        fname = "model.safetensors"
        print(f"[write] Saving single shard {fname} …")
        save_file(shards[0], str(dst / fname))
        for k in shards[0]:
            index[k] = fname
    else:
        total = len(shards)
        for i, shard in enumerate(shards, 1):
            fname = f"model-{i:05d}-of-{total:05d}.safetensors"
            print(f"[write] Saving shard {i}/{total}: {fname} …")
            save_file(shard, str(dst / fname))
            for k in shard:
                index[k] = fname
        index_doc = {
            "metadata": {"total_size": sum(t.nbytes for t in all_tensors.values())},
            "weight_map": index,
        }
        (dst / "model.safetensors.index.json").write_text(
            json.dumps(index_doc, indent=2), encoding="utf-8"
        )

    # config.json
    out_cfg = dict(cfg)
    out_cfg["quantization_config"] = quantization_config
    (dst / "config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")

    # Tokenizer + generation config
    for fname in TOKENIZER_FILES:
        p = src / fname
        if p.exists():
            shutil.copy2(p, dst / fname)
            if verbose:
                print(f"[write] Copied {fname}")

    print(f"[done] Output written to {dst}  ({len(shards)} shard(s), {len(index)} tensors)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, type=Path,
                        help="Source native model directory")
    parser.add_argument("--dst", required=True, type=Path,
                        help="Output HF-style model directory")
    parser.add_argument("--shard-gb", type=float, default=4.0,
                        help="Maximum safetensors shard size in GB (default: 4)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    fmt = detect_format(args.src)
    shard_bytes = int(args.shard_gb * 1024 ** 3)
    print(f"Detected format: {fmt}  |  shard size: {args.shard_gb} GB")

    if fmt == "tree":
        convert_tree(args.src, args.dst, shard_bytes, args.verbose)
    elif fmt == "qwen38":
        convert_qwen38(args.src, args.dst, shard_bytes, args.verbose)
    else:
        convert_layered(args.src, args.dst, shard_bytes, args.verbose)


if __name__ == "__main__":
    main()
