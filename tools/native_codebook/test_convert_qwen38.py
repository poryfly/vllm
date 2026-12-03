#!/usr/bin/env python3
"""Unit test for the Qwen3.8-27B converter branch (convert_qwen38).

Builds a minimal synthetic qwen38-standalone-compressed-v1 source directory and
checks that convert_qwen38 produces the expected HF tensor names, shapes, and
values: books->codebooks rename, codes block-major->row-major transpose,
identity coded_block_indices, dense weight copy, and language-model prefix
normalization.

Usage:
  python3 tools/native_codebook/test_convert_qwen38.py
"""

import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_to_hf_safetensors as conv  # noqa: E402


def _write_tensor(tensors_dir: Path, name: str, t: torch.Tensor) -> dict:
    path = tensors_dir / f"{name}.safetensors"
    save_file({name: t}, str(path))
    return {
        "bytes": path.stat().st_size,
        "coefficients": t.numel() if t.is_floating_point() else 0,
        "dtype": str(t.dtype),
        "path": str(path.relative_to(tensors_dir.parent)),
        "sha256": "0" * 64,
        "shape": list(t.shape),
    }


def _build_source(root: Path) -> Path:
    src = root / "src"
    (src / "tensors").mkdir(parents=True)
    tensors_dir = src / "tensors"

    # One coded projection: 2 blocks, K=4, out=6.
    books = torch.arange(2 * 2 * 4 * 8, dtype=torch.bfloat16).reshape(2, 2, 4, 8)
    # block-major codes [blocks=2, out=6, 2], values chosen to detect a transpose.
    codes = torch.tensor(
        [[[i, i + 1] for i in range(6)], [[i + 10, i + 11] for i in range(6)]],
        dtype=torch.uint8,
    )  # [2, 6, 2]
    scales = torch.ones(6, dtype=torch.bfloat16)

    # One dense projection.
    dense = torch.arange(3 * 16, dtype=torch.bfloat16).reshape(3, 16)

    manifest = {
        "model.language_model.layers.0.mlp.gate_proj.books": _write_tensor(
            tensors_dir, "model.language_model.layers.0.mlp.gate_proj.books", books),
        "model.language_model.layers.0.mlp.gate_proj.codes": _write_tensor(
            tensors_dir, "model.language_model.layers.0.mlp.gate_proj.codes", codes),
        "model.language_model.layers.0.mlp.gate_proj.scales": _write_tensor(
            tensors_dir, "model.language_model.layers.0.mlp.gate_proj.scales", scales),
        "model.language_model.layers.0.mlp.down_proj.weight": _write_tensor(
            tensors_dir, "model.language_model.layers.0.mlp.down_proj.weight", dense),
        "model.language_model.embed_tokens.weight": _write_tensor(
            tensors_dir, "model.language_model.embed_tokens.weight",
            torch.ones(10, 4, dtype=torch.bfloat16)),
    }

    deployment = {
        "schema": "qwen38-standalone-compressed-v1",
        "descriptions": {
            "model.language_model.layers.0.mlp": {
                "linears": {
                    "gate_proj": {"kind": "code"},
                    "down_proj": {"kind": "linear"},
                },
            },
        },
        "tensors": manifest,
    }
    (src / "deployment.json").write_text(json.dumps(deployment))
    (src / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    return src


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = _build_source(root)
        dst = root / "dst"
        conv.convert_qwen38(src, dst, shard_bytes=1 << 30, verbose=False)

        out_cfg = json.loads((dst / "config.json").read_bytes())
        qc = out_cfg["quantization_config"]
        assert qc["quant_method"] == "native_codebook"
        layer0 = qc["layers"]["0"]
        assert layer0["gate_proj"]["mode"] == "coded"
        assert layer0["gate_proj"]["codebook_size"] == 4
        assert layer0["gate_proj"]["basis_type"] == "identity"
        assert layer0["down_proj"] == {"mode": "dense"}

        # Reload the single shard and check names/shapes/values.
        hf = {}
        import safetensors
        with safetensors.safe_open(str(dst / "model.safetensors"),
                                   framework="pt", device="cpu") as f:
            for k in f.keys():
                hf[k] = f.get_tensor(k)

        prefix = "model.language_model.layers.0.mlp.gate_proj"
        assert f"{prefix}.codebooks" in hf
        assert hf[f"{prefix}.codebooks"].shape == (2, 2, 4, 8)  # renamed, untransposed
        assert hf[f"{prefix}.codes"].shape == (6, 2, 2)  # transposed to row-major
        assert hf[f"{prefix}.coded_block_indices"].tolist() == [0, 1]
        # Transpose correctness: source codes[b, o, t] -> target codes[o, b, t].
        assert hf[f"{prefix}.codes"][0, 0, 0].item() == 0
        assert hf[f"{prefix}.codes"][0, 1, 0].item() == 10

        # Dense weight copied under the native prefix.
        assert hf["model.language_model.layers.0.mlp.down_proj.weight"].shape == (3, 16)
        # Embedding keeps the native prefix (VL mapper remaps it later).
        assert "model.language_model.embed_tokens.weight" in hf
        assert "model.embed_tokens.weight" not in hf

    print("All checks passed ✓")


if __name__ == "__main__":
    main()
