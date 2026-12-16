#!/usr/bin/env python3
"""Synthetic coverage for every source-format conversion branch."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_to_hf_safetensors as conv  # noqa: E402


class ConversionFormatTest(unittest.TestCase):
    def setUp(self):
        self.tensors = {
            "embed": torch.ones(3, 4, dtype=torch.bfloat16),
            "norm": torch.ones(4, dtype=torch.bfloat16),
            "codes": torch.tensor([[0, 1], [2, 3]], dtype=torch.uint8),
            "book0": torch.arange(32, dtype=torch.bfloat16).reshape(4, 8),
            "book1": torch.arange(32, 64, dtype=torch.bfloat16).reshape(4, 8),
            "scales": torch.ones(2, dtype=torch.bfloat16),
            "basis": torch.ones(2, 4, dtype=torch.bfloat16),
        }

    def write_payload(self, root: Path, name: str):
        save_file(self.tensors, str(root / name))

    def read_output(self, out: Path):
        config = json.loads((out / "config.json").read_text())
        with safe_open(out / "model.safetensors", framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
        self.assertEqual(config["quantization_config"]["quant_method"], "hbar_codebook")
        self.assertNotIn("native_codebook", json.dumps(config))
        self.assertFalse(any("native_codebook" in key for key in keys))
        return config, keys

    def test_tree_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            self.write_payload(src, "payload.safetensors")
            tree = {
                "schema": "orientation-native-deployment-v1",
                "config": {"num_hidden_layers": 1},
                "base": {"embed_tokens.weight": {"$tensor": "embed"}},
                "compressed_group": {
                    "tables": {
                        "t0": {"$tensor": "book0"},
                        "t1": {"$tensor": "book1"},
                    },
                    "projections": {
                        "l0_q_proj": {
                            "blocks": [
                                {"codes": {"$tensor": "codes"}, "tables": ["t0", "t1"]}
                            ],
                            "scales": {"$tensor": "scales"},
                        }
                    },
                },
                "orientation_contract": {"basis": "true_identity_no_transform"},
            }
            (src / "tree.json").write_text(json.dumps(tree))
            out = root / "out"
            conv.convert_tree(src, out, shard_bytes=1 << 20, verbose=False)
            config, keys = self.read_output(out)
            meta = config["quantization_config"]["layers"]["0"]["q_proj"]
            self.assertEqual(meta["mode"], "coded")
            self.assertEqual(meta["basis_type"], "identity")
            self.assertIn("model.layers.0.self_attn.q_proj.codebooks", keys)
            self.assertIn("model.layers.0.self_attn.q_proj.coded_block_indices", keys)

    def layered_source(self, src: Path, basis_type: str):
        src.mkdir()
        self.write_payload(src, "extra.safetensors")
        self.write_payload(src, "layer0.safetensors")
        (src / "deployment.json").write_text("{}")
        (src / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
        (src / "extra.json").write_text(
            json.dumps({"model.embed_tokens.weight": {"$tensor": "embed"}})
        )
        basis = {"fixed": basis_type}
        if basis_type == "dct":
            basis["vectors"] = {"$tensor": "basis"}
        layer = {
            "other": {"input_layernorm.weight": {"$tensor": "norm"}},
            "bases": {"qkv": basis},
            "projections": {
                "q_proj": {
                    "mode": "mixed",
                    "blocks": {
                        "0": {
                            "codes": {"$tensor": "codes"},
                            "tables": [{"$tensor": "book0"}, {"$tensor": "book1"}],
                        }
                    },
                    "scales": {"$tensor": "scales"},
                }
            },
        }
        (src / "layer0.json").write_text(json.dumps(layer))

    def check_layered(self, basis_type: str):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            self.layered_source(src, basis_type)
            out = root / "out"
            conv.convert_layered(src, out, shard_bytes=1 << 20, verbose=False)
            config, keys = self.read_output(out)
            meta = config["quantization_config"]["layers"]["0"]["q_proj"]
            self.assertEqual(meta["basis_type"], basis_type)
            if basis_type == "dct":
                basis_key = "model.layers.0.hbar_codebook_basis.qkv"
                self.assertEqual(meta["basis_ref"], basis_key)
                self.assertIn(basis_key, keys)
            else:
                self.assertIsNone(meta["basis_ref"])

    def test_layered_identity(self):
        self.check_layered("identity")

    def test_layered_dct(self):
        self.check_layered("dct")

    def test_unsupported_format_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(
            ValueError, "Cannot detect format"
        ):
            conv.detect_format(Path(tmp))


if __name__ == "__main__":
    unittest.main()
