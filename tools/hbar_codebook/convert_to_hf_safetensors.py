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
import hashlib
import json
import os
import shutil
import tempfile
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

_HBAR_RELEASE_ARCHITECTURE = "HbarQwen35Codebook"
_HBAR_TRAINER_ARCHITECTURE = "Qwen35CodebookForConditionalGeneration"
_HBAR_RELEASE_AUTO_MAP = {
    "AutoModelForImageTextToText":
        "modeling_hbar_qwen35_codebook.HbarQwen35Codebook"
}
_HBAR_PORTABLE_SCHEMA = "qwen38-codebook-sft-portable-v1"
_HBAR_CONVERSION_MANIFEST = "hbar-codebook-conversion.json"


def _detect_hbar_hf(src: Path) -> str | None:
    """Identify a supported hbar HF artifact without importing its runtime."""
    config_path = src / "config.json"
    portable_path = src / "portable-export.json"
    if not config_path.is_file():
        if portable_path.exists():
            raise ValueError("hbar portable artifact is missing config.json")
        return None
    config = json.loads(config_path.read_bytes())
    if "hbar_two_table" not in config:
        if portable_path.exists():
            raise ValueError("hbar portable artifact has no hbar_two_table metadata")
        return None
    if config.get("model_type") != "qwen3_5":
        raise ValueError("hbar HF input must use model_type qwen3_5")
    if "quantization_config" in config:
        raise ValueError("input is already a quantized vLLM model")
    specs = config["hbar_two_table"]
    if not isinstance(specs, dict) or not specs:
        raise ValueError("hbar_two_table must be a non-empty object")
    architectures = config.get("architectures")
    auto_map = config.get("auto_map")
    if architectures == [_HBAR_TRAINER_ARCHITECTURE]:
        if auto_map not in (None, _HBAR_RELEASE_AUTO_MAP):
            raise ValueError("Trainer hbar HF input has an incompatible auto_map")
        if portable_path.exists():
            raise ValueError("Trainer hbar HF input must not contain portable-export.json")
        profile = "qwen38-hbar-trainer"
    elif architectures == [_HBAR_RELEASE_ARCHITECTURE]:
        if auto_map != _HBAR_RELEASE_AUTO_MAP:
            raise ValueError("standalone hbar HF input has an incompatible auto_map")
        if portable_path.exists():
            portable = json.loads(portable_path.read_bytes())
            if portable.get("schema") != _HBAR_PORTABLE_SCHEMA:
                raise ValueError("unsupported hbar portable-export schema")
            profile = "qwen38-hbar-portable"
        else:
            profile = "qwen38-hbar-standalone"
    else:
        raise ValueError(f"unsupported hbar HF architecture: {architectures}")
    if src.name.startswith("checkpoint-"):
        raise ValueError(
            "intermediate checkpoint directories are not supported; "
            "provide the final model.save_pretrained directory"
        )
    return profile


def _validate_hbar_tensor_name(name: str) -> None:
    if not name or not all(
        part.isidentifier() or part.isdecimal() for part in name.split(".")
    ):
        raise ValueError(f"invalid hbar HF tensor name: {name!r}")


def _hbar_source_shards(src: Path) -> dict[Path, set[str] | None]:
    """Resolve exactly one safe HF safetensors index or single-file model."""
    src = src.resolve()
    single = src / "model.safetensors"
    index = src / "model.safetensors.index.json"
    if single.is_file() == index.is_file():
        raise ValueError(
            "expected exactly one complete model.safetensors or "
            "model.safetensors.index.json; distributed or optimizer-only "
            "checkpoints are not supported"
        )
    if single.is_file():
        return {single: None}
    data = json.loads(index.read_bytes())
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("hbar HF index has no weight_map")
    shards: dict[Path, set[str] | None] = {}
    for name, relative in weight_map.items():
        _validate_hbar_tensor_name(name)
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"invalid source shard path for {name}")
        candidate = Path(relative)
        if candidate.is_absolute() or candidate.suffix != ".safetensors":
            raise ValueError(f"unsupported source shard path: {relative}")
        path = (src / candidate).resolve()
        if src not in path.parents or not path.is_file():
            raise ValueError(f"invalid or missing source shard path: {relative}")
        names = shards.setdefault(path, set())
        assert names is not None
        names.add(name)
    return shards


def _hbar_tensor_headers(src: Path) -> tuple[dict[Path, set[str] | None], dict]:
    """Read and cross-check tensor headers without materializing model weights."""
    shards = _hbar_source_shards(src)
    headers = {}
    for path, indexed_names in sorted(shards.items()):
        with safetensors.safe_open(str(path), framework="pt", device="cpu") as shard:
            names = shard.keys()
            if indexed_names is not None and set(names) != indexed_names:
                raise ValueError(f"source tensor index does not match {path.name}")
            for name in names:
                _validate_hbar_tensor_name(name)
                if name in headers:
                    raise ValueError(f"duplicate source tensor: {name}")
                view = shard.get_slice(name)
                headers[name] = {
                    "path": path.relative_to(src.resolve()).as_posix(),
                    "shape": list(view.get_shape()),
                    "dtype": view.get_dtype(),
                }
    return shards, headers


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _validate_sha256(value: str | None, *, argument: str) -> None:
    if value is None:
        return
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{argument} must be a lowercase SHA-256 hex digest")


def _hbar_dtype_name(header_dtype: str) -> str:
    names = {
        "BF16": "bfloat16",
        "F16": "float16",
        "F32": "float32",
        "U8": "uint8",
        "I32": "int32",
        "I64": "int64",
        "BOOL": "bool",
    }
    try:
        return names[header_dtype]
    except KeyError as exc:
        raise ValueError(f"unsupported hbar source dtype: {header_dtype}") from exc


def _verify_hbar_portable(src: Path, headers: dict, source_files: list[dict]) -> dict:
    """Verify that a portable manifest describes the current BF16 artifact."""
    portable_path = src / "portable-export.json"
    portable = json.loads(portable_path.read_bytes())
    if portable.get("schema") != _HBAR_PORTABLE_SCHEMA:
        raise ValueError("unsupported hbar portable-export schema")
    for key in ("source_model_sha256", "source_config_sha256"):
        value = portable.get(key)
        if not isinstance(value, str):
            raise ValueError(f"portable manifest has no {key}")
        _validate_sha256(value, argument=f"portable {key}")
    expected_policies = {
        "books_conversion": "F32-to-BF16",
        "codes_and_scales": "copied-bitwise",
        "retained_tensors": "copied-bitwise",
    }
    for key, expected in expected_policies.items():
        if portable.get(key) != expected:
            raise ValueError(f"portable manifest has incompatible {key}")
    upstream_files = portable.get("source_files")
    if not isinstance(upstream_files, list) or not upstream_files:
        raise ValueError("portable manifest has no upstream source_files")
    for row in upstream_files:
        if not isinstance(row, dict) or set(row) != {"path", "bytes", "sha256"}:
            raise ValueError("invalid portable upstream source_files entry")
        _validate_sha256(row["sha256"], argument="portable upstream file sha256")
    config = json.loads((src / "config.json").read_bytes())
    if portable.get("codebooks") != sorted(config["hbar_two_table"]):
        raise ValueError("portable manifest codebooks do not match config.json")
    tensor_rows = portable.get("tensors")
    if not isinstance(tensor_rows, dict) or set(tensor_rows) != set(headers):
        raise ValueError("portable tensor manifest does not match the model state")
    current_files = {row["path"]: row for row in source_files}
    for name, header in headers.items():
        row = tensor_rows[name]
        if not isinstance(row, dict):
            raise ValueError(f"invalid portable tensor entry: {name}")
        expected = {
            "path": header["path"],
            "shape": header["shape"],
            "dtype": _hbar_dtype_name(header["dtype"]),
        }
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"portable tensor metadata mismatch: {name}")
        current = current_files[header["path"]]
        if row.get("bytes") != current["bytes"] or row.get("sha256") != current["sha256"]:
            raise ValueError(f"portable tensor file digest mismatch: {name}")
    return portable


def _inspect_hbar_source(
    src: Path,
    profile: str,
    expected_model_sha256: str | None,
) -> tuple[dict[Path, set[str] | None], dict, dict]:
    """Pin and inspect a source before any tensor value is converted."""
    if profile == "qwen38-hbar-trainer" and expected_model_sha256 is None:
        raise ValueError("--expected-model-sha256 is required for Trainer hbar HF input")
    _validate_sha256(expected_model_sha256, argument="--expected-model-sha256")
    shards = _hbar_source_shards(src)
    source_files = []
    for path in sorted(shards):
        source_files.append({
            "path": path.relative_to(src.resolve()).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        })
    if len(shards) == 1 and (src / "model.safetensors").is_file():
        source_model_sha256 = source_files[0]["sha256"]
    else:
        canonical = json.dumps(
            source_files, sort_keys=True, separators=(",", ":")
        ).encode()
        source_model_sha256 = hashlib.sha256(canonical).hexdigest()
    if expected_model_sha256 is not None and source_model_sha256 != expected_model_sha256:
        raise ValueError(
            "hbar source model SHA-256 mismatch: "
            f"expected {expected_model_sha256}, got {source_model_sha256}"
        )
    shards, headers = _hbar_tensor_headers(src)
    identity = {
        "source_profile": profile,
        "source_model_sha256": source_model_sha256,
        "source_config_sha256": _sha256_file(src / "config.json"),
        "source_files": source_files,
    }
    if profile == "qwen38-hbar-portable":
        identity["portable_provenance"] = _verify_hbar_portable(
            src, headers, source_files
        )
    return shards, headers, identity


def _torch_header_dtype(dtype: torch.dtype) -> str:
    names = {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
        torch.float64: "F64",
        torch.uint8: "U8",
        torch.int8: "I8",
        torch.int16: "I16",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.bool: "BOOL",
    }
    try:
        return names[dtype]
    except KeyError as exc:
        raise ValueError(f"unsupported native model dtype: {dtype}") from exc


def _hbar_target_layer(name: str) -> str | None:
    parts = name.split(".")
    if len(parts) >= 5 and parts[:3] == ["model", "language_model", "layers"]:
        if parts[3].isdecimal():
            return parts[3]
    return None


_CONFIG_VOLATILE_KEYS = {
    "_attn_implementation",
    "_attn_implementation_autoset",
    "_attn_implementation_internal",
    "_commit_hash",
    "_name_or_path",
    "architectures",
    "attn_implementation",
    "auto_map",
    "dtype",
    "hbar_source_revision",
    "hbar_two_table",
    "pad_token_id",
    "quantization_config",
    "torch_dtype",
    "tie_word_embeddings",
    "transformers_version",
    "use_cache",
}


def _config_fingerprint(config: dict) -> str:
    def clean(value):
        if isinstance(value, dict):
            return {
                key: clean(item) for key, item in value.items()
                if key not in _CONFIG_VOLATILE_KEYS
            }
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value
    canonical = json.dumps(clean(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _mtp_num_layers(config: dict) -> int:
    text = config.get("text_config", {})
    value = text.get("mtp_num_hidden_layers", config.get("mtp_num_hidden_layers", 0))
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("invalid mtp_num_hidden_layers")
    return value


def _read_mtp_artifact(src: Path) -> tuple[dict, dict, dict]:
    """Read only MTP values' metadata from an initial public/standalone artifact."""
    from transformers import AutoConfig

    src = src.resolve()
    config = json.loads((src / "config.json").read_bytes())
    if config.get("model_type") != "qwen3_5" or _mtp_num_layers(config) < 1:
        raise ValueError("MTP source must be a Qwen3.5 artifact with MTP enabled")
    deployment_path = src / "deployment.json"
    headers = {}
    source_files = []
    if deployment_path.is_file():
        deployment = json.loads(deployment_path.read_bytes())
        if deployment.get("schema") != "qwen38-standalone-compressed-v1":
            raise ValueError("MTP public source has an unsupported deployment schema")
        rows = deployment.get("tensors", {})
        for name, row in rows.items():
            if not name.startswith("mtp."):
                continue
            _validate_hbar_tensor_name(name)
            relative = row.get("path")
            if not isinstance(relative, str) or Path(relative).suffix != ".safetensors":
                raise ValueError(f"invalid MTP source path for {name}")
            path = (src / relative).resolve()
            if src not in path.parents or not path.is_file():
                raise ValueError(f"missing MTP source shard for {name}")
            if (
                row.get("bytes") != path.stat().st_size
                or row.get("sha256") != _sha256_file(path)
            ):
                raise ValueError(f"MTP source shard digest mismatch for {name}")
            with safetensors.safe_open(str(path), framework="pt", device="cpu") as shard:
                if shard.keys() != [name]:
                    raise ValueError(f"unexpected MTP public shard keys for {name}")
                view = shard.get_slice(name)
                header = {
                    "path": relative,
                    "shape": list(view.get_shape()),
                    "dtype": view.get_dtype(),
                }
            if (
                row.get("shape") != header["shape"]
                or row.get("dtype", "").removeprefix("torch.")
                != _hbar_dtype_name(header["dtype"])
            ):
                raise ValueError(f"MTP public tensor metadata mismatch for {name}")
            headers[name] = header
            source_files.append({
                "path": relative, "bytes": row["bytes"], "sha256": row["sha256"],
            })
        profile = "qwen38-public"
    else:
        profile = _detect_hbar_hf(src)
        if profile != "qwen38-hbar-standalone":
            raise ValueError("MTP source must be initial public or standalone hbar HF")
        _, all_headers = _hbar_tensor_headers(src)
        headers = {name: row for name, row in all_headers.items() if name.startswith("mtp.")}
        for relative in sorted({row["path"] for row in headers.values()}):
            path = src / relative
            source_files.append({
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            })
    if not headers:
        raise ValueError("MTP source contains no mtp.* tensors")
    normalized_config = AutoConfig.from_pretrained(
        src, local_files_only=True, trust_remote_code=False
    ).to_dict()
    identity = {
        "source_profile": profile,
        "source_config_sha256": _sha256_file(src / "config.json"),
        "source_config_fingerprint": _config_fingerprint(normalized_config),
        "source_files": sorted(source_files, key=lambda row: row["path"]),
        "mtp_tensor_count": len(headers),
    }
    return config, headers, identity


def _hbar_native_structure(
    src: Path,
    profile: str,
    headers: dict,
    mtp_source: Path | None = None,
) -> dict:
    """Build the complete native template and coded/dense quantization ledger."""
    from transformers import AutoConfig, AutoModelForImageTextToText

    source_config = json.loads((src / "config.json").read_bytes())
    specs = source_config["hbar_two_table"]
    output_config = dict(source_config)
    output_config["architectures"] = ["Qwen3_5ForConditionalGeneration"]
    for key in ("auto_map", "hbar_two_table", "hbar_source_revision"):
        output_config.pop(key, None)
    native_config = AutoConfig.from_pretrained(
        src, local_files_only=True, trust_remote_code=False
    )
    native_config.architectures = ["Qwen3_5ForConditionalGeneration"]
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(
            native_config, dtype=torch.bfloat16
        )
    native_state = model.state_dict()
    expected = {
        name: {
            "shape": list(value.shape),
            "dtype": _torch_header_dtype(value.dtype),
        }
        for name, value in native_state.items()
    }
    quant_layers: dict[str, dict] = {}
    coded_names = set()
    book_dtype = "F32" if profile == "qwen38-hbar-trainer" else "BF16"
    for name, spec in specs.items():
        _validate_hbar_tensor_name(name)
        layer_idx = _hbar_target_layer(name)
        if layer_idx is None or not isinstance(spec, dict):
            raise ValueError(f"coded projection is outside the target language model: {name}")
        entries = spec.get("entries")
        orig_shape = spec.get("orig_shape")
        if (
            not isinstance(entries, int) or isinstance(entries, bool)
            or not 2 <= entries <= 256
            or not isinstance(orig_shape, list) or len(orig_shape) != 2
            or any(
                not isinstance(n, int) or isinstance(n, bool) or n <= 0
                for n in orig_shape
            )
        ):
            raise ValueError(f"invalid coded projection metadata: {name}")
        try:
            linear = model.get_submodule(name)
        except AttributeError as exc:
            raise ValueError(f"coded projection is absent from native model: {name}") from exc
        if not isinstance(linear, torch.nn.Linear) or linear.bias is not None:
            raise ValueError(f"coded projection is not a bias-free native linear: {name}")
        rows, cols = orig_shape
        if list(linear.weight.shape) != orig_shape:
            raise ValueError(f"coded projection orig_shape mismatch: {name}")
        blocks = (cols + 7) // 8
        expected.pop(name + ".weight")
        expected.update({
            name + ".books": {
                "shape": [blocks, 2, entries, 8], "dtype": book_dtype,
            },
            name + ".codes": {
                "shape": [blocks, rows, 2], "dtype": "U8",
            },
            name + ".scales": {
                "shape": [rows], "dtype": "BF16",
            },
        })
        quant_layers.setdefault(layer_idx, {})[name.split(".")[-1]] = {
            "mode": "coded",
            "codebook_size": entries,
            "num_coded_blocks": blocks,
            "num_dense_blocks": 0,
            "basis_type": "identity",
            "basis_ref": None,
        }
        coded_names.add(name)
    dense_names = set()
    for name, module in model.named_modules():
        layer_idx = _hbar_target_layer(name)
        if layer_idx is None or not isinstance(module, torch.nn.Linear) or name in coded_names:
            continue
        dense_names.add(name)
        quant_layers.setdefault(layer_idx, {})[name.split(".")[-1]] = {"mode": "dense"}
    if not coded_names:
        raise ValueError("expected at least one coded target projection")

    own_mtp = {name: row for name, row in headers.items() if name.startswith("mtp.")}
    external_mtp = set()
    mtp_identity = None
    if _mtp_num_layers(source_config):
        if profile == "qwen38-hbar-standalone":
            if mtp_source is not None:
                raise ValueError("--mtp-source is redundant for standalone input with MTP state")
            mtp_headers = own_mtp
            if not mtp_headers:
                raise ValueError("standalone hbar HF is missing its initial MTP state")
        else:
            if mtp_source is None:
                raise ValueError(
                    "--mtp-source is required for Trainer/portable input with MTP enabled"
                )
            _, mtp_headers, mtp_identity = _read_mtp_artifact(mtp_source)
            source_fingerprint = _config_fingerprint(native_config.to_dict())
            if source_fingerprint != mtp_identity["source_config_fingerprint"]:
                raise ValueError("MTP source model configuration is incompatible with Trainer input")
            external_mtp = set(mtp_headers) - set(own_mtp)
            if set(own_mtp) - set(mtp_headers):
                raise ValueError("Trainer contains MTP tensors absent from the MTP source")
        for name, row in mtp_headers.items():
            expected[name] = dict(row)
    elif mtp_source is not None or own_mtp:
        raise ValueError("MTP state was provided for a model without MTP configuration")

    actual_names = set(headers)
    expected_names = set(expected)
    missing = expected_names - actual_names - external_mtp
    for target, original in getattr(model, "all_tied_weights_keys", {}).items():
        if original in actual_names:
            missing.discard(target)
        if target in actual_names:
            missing.discard(original)
    unexpected = actual_names - expected_names
    if missing:
        raise ValueError("missing hbar source tensors: " + ", ".join(sorted(missing)[:8]))
    if unexpected:
        raise ValueError("unexpected hbar source tensors: " + ", ".join(sorted(unexpected)[:8]))
    for name in sorted(actual_names & expected_names):
        actual = headers[name]
        target = expected[name]
        if actual["shape"] != target["shape"]:
            raise ValueError(
                f"hbar source shape mismatch for {name}: "
                f"expected {target['shape']}, got {actual['shape']}"
            )
        if actual["dtype"] != target["dtype"]:
            raise ValueError(
                f"hbar source dtype mismatch for {name}: "
                f"expected {target['dtype']}, got {actual['dtype']}"
            )
    return {
        "config": output_config,
        "quantization_config": {
            "quant_method": "hbar_codebook",
            "block_width": 8,
            "num_tables": 2,
            "version": "1.0",
            "layers": quant_layers,
        },
        "coded_names": coded_names,
        "dense_names": dense_names,
        "expected_headers": expected,
        "source_tensor_count": len(headers) + len(external_mtp),
        "external_mtp_names": external_mtp,
        "mtp_identity": mtp_identity,
        "mtp_root": mtp_source.resolve() if mtp_source is not None else src.resolve(),
    }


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
    hbar_profile = _detect_hbar_hf(src)
    if hbar_profile is not None:
        return hbar_profile
    raise ValueError(
        f"Cannot detect format in {src}: expected either "
        "tree.json+payload.safetensors, deployment.json+extra.safetensors, "
        "a qwen38-standalone-compressed-v1 deployment.json, or a supported "
        "Qwen3.8 hbar HF/Trainer directory"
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
        "quant_method": "hbar_codebook",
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
                hf_basis_key = f"model.layers.{layer_idx}.hbar_codebook_basis.{group_name}"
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
        "quant_method": "hbar_codebook",
        "block_width": 8,
        "num_tables": 2,
        "version": "1.0",
        "layers": quant_layers,
    }
    _write_output(src, dst, cfg, quantization_config, all_tensors, shard_bytes, verbose)


# ---------------------------------------------------------------------------
# Qwen3.8-27B conversion
# ---------------------------------------------------------------------------

def _pack_qwen38_coded(
    books: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    hf_prefix: str,
    *,
    trainer_books: bool,
    validate_capacity: bool = True,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Normalize one identity-basis Qwen3.8 projection for vLLM."""
    if trainer_books:
        if books.dtype != torch.float32:
            raise ValueError(f"Trainer books must be FP32: {hf_prefix}")
        books = books.to(torch.bfloat16)
    if books.dtype != torch.bfloat16:
        raise ValueError(f"codebooks must be BF16: {hf_prefix}")
    if books.ndim != 4 or books.shape[1] != 2 or books.shape[3] != 8:
        raise ValueError(f"invalid books shape for {hf_prefix}: {list(books.shape)}")
    blocks, _, entries, _ = books.shape
    if not 2 <= entries <= 256:
        raise ValueError(f"invalid codebook capacity for {hf_prefix}: {entries}")
    if codes.dtype != torch.uint8 or codes.ndim != 3:
        raise ValueError(f"codes must be rank-3 uint8: {hf_prefix}")
    rows = codes.shape[1]
    if codes.shape != (blocks, rows, 2):
        raise ValueError(f"codes/books shape mismatch for {hf_prefix}")
    if scales.dtype != torch.bfloat16 or scales.shape != (rows,):
        raise ValueError(f"invalid scales for {hf_prefix}")
    if validate_capacity and entries < 256 and codes.numel() and codes.max().item() >= entries:
        raise ValueError(f"code index exceeds table capacity for {hf_prefix}")
    packed = {
        f"{hf_prefix}.codebooks": books,
        f"{hf_prefix}.codes": codes.permute(1, 0, 2).contiguous(),
        f"{hf_prefix}.scales": scales,
        f"{hf_prefix}.coded_block_indices": torch.arange(blocks, dtype=torch.int32),
    }
    metadata = {
        "mode": "coded",
        "codebook_size": entries,
        "num_coded_blocks": blocks,
        "num_dense_blocks": 0,
        "basis_type": "identity",
        "basis_ref": None,
    }
    return packed, metadata


def _load_hbar_source_values(shards: dict[Path, set[str] | None]) -> dict:
    values = {}
    for path in sorted(shards):
        with safetensors.safe_open(str(path), framework="pt", device="cpu") as shard:
            for name in shard.keys():
                if name in values:
                    raise ValueError(f"duplicate source tensor: {name}")
                values[name] = shard.get_tensor(name)
    return values


def _load_external_mtp_values(structure: dict) -> dict:
    names = structure["external_mtp_names"]
    if not names:
        return {}
    root = structure["mtp_root"]
    expected = structure["expected_headers"]
    by_path: dict[str, set[str]] = {}
    for name in names:
        by_path.setdefault(expected[name]["path"], set()).add(name)
    values = {}
    for relative, indexed_names in sorted(by_path.items()):
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"missing external MTP shard: {relative}")
        with safetensors.safe_open(str(path), framework="pt", device="cpu") as shard:
            for name in indexed_names:
                values[name] = shard.get_tensor(name)
    return values


def _verify_hbar_output(root: Path, expected_tensor_count: int) -> None:
    config = json.loads((root / "config.json").read_bytes())
    if config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError("staged output has an incompatible native architecture")
    if "auto_map" in config or "hbar_two_table" in config:
        raise ValueError("staged output retains training-only configuration")
    if config.get("quantization_config", {}).get("quant_method") != "hbar_codebook":
        raise ValueError("staged output lacks hbar_codebook quantization")
    if not (root / "tokenizer.json").is_file():
        raise ValueError("staged output is missing tokenizer.json")
    _, headers = _hbar_tensor_headers(root)
    if len(headers) != expected_tensor_count:
        raise ValueError("staged output tensor count does not match its conversion ledger")


def _hbar_conversion_manifest(
    root: Path,
    identity: dict,
    structure: dict,
    profile: str,
    output_tensor_count: int,
) -> dict:
    output_shards = []
    for path in sorted(root.glob("model*.safetensors")):
        output_shards.append({
            "path": path.name,
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        })
    if not output_shards:
        raise ValueError("staged output has no model shards")
    mtp_count = sum(name.startswith("mtp.") for name in structure["expected_headers"])
    mtp_identity = structure["mtp_identity"]
    if mtp_count and mtp_identity is None:
        mtp_identity = {
            "source_profile": "self",
            "source_model_sha256": identity["source_model_sha256"],
            "mtp_tensor_count": mtp_count,
        }
    converter = Path(__file__).resolve()
    return {
        "schema": "qwen38-hbar-vllm-conversion-v1",
        **identity,
        "mtp_source": mtp_identity,
        "books_conversion": (
            "F32-to-BF16" if profile == "qwen38-hbar-trainer" else "BF16-preserved"
        ),
        "codes_layout": "block-major-[blocks,out,2]-to-row-major-[out,blocks,2]",
        "codes_scales_and_retained_tensors": "copied-bitwise-except-codes-permutation",
        "coded_projection_count": len(structure["coded_names"]),
        "dense_projection_count": len(structure["dense_names"]),
        "source_tensor_count": structure["source_tensor_count"],
        "output_tensor_count": output_tensor_count,
        "mtp_tensor_count": mtp_count,
        "output_config_sha256": _sha256_file(root / "config.json"),
        "output_shards": output_shards,
        "converter": {
            "path": str(converter),
            "sha256": _sha256_file(converter),
        },
    }


def convert_hbar_hf(
    src: Path,
    dst: Path,
    shard_bytes: int,
    verbose: bool,
    *,
    expected_model_sha256: str | None = None,
    mtp_source: Path | None = None,
) -> None:
    """Convert standalone/portable/Trainer hbar HF to the existing vLLM layout."""
    if os.path.lexists(dst):
        raise FileExistsError(dst)
    profile = _detect_hbar_hf(src)
    if profile is None:
        raise ValueError(f"not an hbar HF source: {src}")
    shards, headers, identity = _inspect_hbar_source(
        src, profile, expected_model_sha256
    )
    structure = _hbar_native_structure(src, profile, headers, mtp_source=mtp_source)
    if not (src / "tokenizer.json").is_file():
        raise ValueError("hbar HF input is missing tokenizer.json")
    source_values = _load_hbar_source_values(shards)
    source_values.update(_load_external_mtp_values(structure))
    coded_names = structure["coded_names"]
    all_tensors = {}
    for name, value in source_values.items():
        if any(
            name == coded + suffix
            for coded in coded_names for suffix in (".books", ".codes", ".scales")
        ):
            continue
        all_tensors[name] = value
    for name in sorted(coded_names):
        packed, metadata = _pack_qwen38_coded(
            source_values[name + ".books"],
            source_values[name + ".codes"],
            source_values[name + ".scales"],
            name,
            trainer_books=profile == "qwen38-hbar-trainer",
        )
        all_tensors.update(packed)
        layer_idx = _hbar_target_layer(name)
        proj_name = name.split(".")[-1]
        actual = structure["quantization_config"]["layers"][layer_idx][proj_name]
        if actual != metadata:
            raise ValueError(f"coded metadata mismatch after packing: {name}")
        if verbose:
            print(
                f"  {name}: coded K={metadata['codebook_size']} "
                f"blocks={metadata['num_coded_blocks']}"
            )
    expected_count = structure["source_tensor_count"] + len(coded_names)
    if len(all_tensors) != expected_count:
        raise ValueError(
            f"converted tensor count mismatch: expected {expected_count}, got {len(all_tensors)}"
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temporary:
        stage = Path(temporary) / "model"
        _write_output(
            src, stage, structure["config"], structure["quantization_config"],
            all_tensors, shard_bytes, verbose,
        )
        _verify_hbar_output(stage, len(all_tensors))
        manifest = _hbar_conversion_manifest(
            stage, identity, structure, profile, len(all_tensors)
        )
        (stage / _HBAR_CONVERSION_MANIFEST).write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n"
        )
        if os.path.lexists(dst):
            raise FileExistsError(dst)
        stage.rename(dst)
    print(f"[done] Published hbar HF conversion to {dst}")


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
            packed, metadata = _pack_qwen38_coded(
                books, codes, scales, hf_prefix,
                trainer_books=False, validate_capacity=False,
            )
            all_tensors.update(packed)
            layer_meta[proj_name] = metadata
            if verbose:
                print(
                    f"  {mod_path}.{proj_name}: coded K={metadata['codebook_size']} "
                    f"blocks={metadata['num_coded_blocks']}"
                )

    # Everything else (dense weights, norms, conv/SSM params, embed/lm_head,
    # vision, MTP) is copied under its native key, which already matches the
    # dense HF checkpoint naming (model.language_model.* / model.visual.* /
    # lm_head.* / mtp.*).
    for name in manifest:
        if name.endswith((".books", ".codes", ".scales")):
            continue
        all_tensors[name] = load_named(name)

    quantization_config = {
        "quant_method": "hbar_codebook",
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
    parser.add_argument("--expected-model-sha256",
                        help="Expected hbar HF source model digest; required for Trainer input")
    parser.add_argument("--mtp-source", type=Path,
                        help="Initial public/standalone artifact supplying frozen MTP tensors")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    fmt = detect_format(args.src)
    hbar_hf = fmt.startswith("qwen38-hbar-")
    if args.expected_model_sha256 and not hbar_hf:
        parser.error("--expected-model-sha256 is only valid for hbar HF input")
    if args.mtp_source and not hbar_hf:
        parser.error("--mtp-source is only valid for hbar HF input")
    if fmt == "qwen38-hbar-trainer" and not args.expected_model_sha256:
        parser.error("--expected-model-sha256 is required for Trainer hbar HF input")
    _validate_sha256(args.expected_model_sha256, argument="--expected-model-sha256")
    shard_bytes = int(args.shard_gb * 1024 ** 3)
    print(f"Detected format: {fmt}  |  shard size: {args.shard_gb} GB")

    if fmt == "tree":
        convert_tree(args.src, args.dst, shard_bytes, args.verbose)
    elif fmt == "qwen38":
        convert_qwen38(args.src, args.dst, shard_bytes, args.verbose)
    elif hbar_hf:
        convert_hbar_hf(
            args.src, args.dst, shard_bytes, args.verbose,
            expected_model_sha256=args.expected_model_sha256,
            mtp_source=args.mtp_source,
        )
    else:
        convert_layered(args.src, args.dst, shard_bytes, args.verbose)


if __name__ == "__main__":
    main()
