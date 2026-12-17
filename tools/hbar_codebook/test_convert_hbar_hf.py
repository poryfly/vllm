#!/usr/bin/env python3
"""Synthetic coverage for hbar standalone/portable/Trainer HF conversion."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, Qwen3_5Config

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_to_hf_safetensors as conv  # noqa: E402


CODED_NAME = "model.language_model.layers.0.mlp.down_proj"


def tiny_config(mtp_layers: int = 0, tied: bool = False) -> Qwen3_5Config:
    text_config = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "layer_types": ["full_attention", "linear_attention"],
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "tie_word_embeddings": tied,
    }
    if mtp_layers:
        text_config["mtp_num_hidden_layers"] = mtp_layers
    config = Qwen3_5Config(
        text_config=text_config,
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_heads": 2,
            "out_hidden_size": 16,
            "num_position_embeddings": 16,
        },
        tie_word_embeddings=tied,
    )
    return config


def source_state(config: Qwen3_5Config | None = None) -> tuple[dict[str, torch.Tensor], dict]:
    config = config or tiny_config()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
    linear = model.get_submodule(CODED_NAME)
    rows, cols = linear.weight.shape
    blocks = (cols + 7) // 8
    entries = 4
    state = {
        name: value.detach().clone().contiguous()
        for name, value in model.state_dict().items()
        if name != CODED_NAME + ".weight"
    }
    books = torch.arange(
        blocks * 2 * entries * 8, dtype=torch.float32
    ).reshape(blocks, 2, entries, 8) / 97
    books.view(-1)[:5] = torch.tensor(
        [1.0039375, 1.0078125, -0.0, float("inf"), float("-inf")]
    )
    state[CODED_NAME + ".books"] = books.bfloat16()
    state[CODED_NAME + ".codes"] = (
        torch.arange(blocks * rows * 2, dtype=torch.int64).reshape(blocks, rows, 2)
        % entries
    ).to(torch.uint8)
    state[CODED_NAME + ".scales"] = torch.linspace(
        0.5, 1.5, rows, dtype=torch.bfloat16
    )
    if getattr(config.text_config, "mtp_num_hidden_layers", 0):
        state["mtp.fc.weight"] = torch.arange(64, dtype=torch.bfloat16).reshape(4, 16)
        state["mtp.layers.0.input_layernorm.weight"] = torch.linspace(
            0.25, 0.75, 16, dtype=torch.bfloat16
        )
    spec = {CODED_NAME: {"entries": entries, "orig_shape": [rows, cols]}}
    return state, spec


def write_source(
    root: Path,
    profile: str,
    layout: str = "single",
    *,
    mtp_layers: int = 0,
    tied: bool = False,
) -> tuple[Path, dict[str, torch.Tensor]]:
    root.mkdir(parents=True)
    config_object = tiny_config(mtp_layers=mtp_layers, tied=tied)
    state, specs = source_state(config_object)
    if tied:
        state.pop("lm_head.weight", None)
    if mtp_layers and profile != "qwen38-hbar-standalone":
        state = {name: value for name, value in state.items() if not name.startswith("mtp.")}
    if profile == "qwen38-hbar-trainer":
        state = {
            name: value.float() if name.endswith(".books") else value
            for name, value in state.items()
        }
    config = config_object.to_dict()
    config["hbar_two_table"] = specs
    if profile != "qwen38-hbar-standalone":
        config["text_config"]["pad_token_id"] = 7
    config["dtype"] = "bfloat16"
    if profile == "qwen38-hbar-trainer":
        config["architectures"] = [conv._HBAR_TRAINER_ARCHITECTURE]
    else:
        config["architectures"] = [conv._HBAR_RELEASE_ARCHITECTURE]
        config["auto_map"] = dict(conv._HBAR_RELEASE_AUTO_MAP)
        (root / "compressed.json").write_text("{}\n")
    (root / "config.json").write_text(json.dumps(config, sort_keys=True))
    (root / "tokenizer.json").write_text("{}\n")
    (root / "modeling_hbar_qwen35_codebook.py").write_text(
        "raise RuntimeError('source custom code must never execute')\n"
    )

    weight_map = {}
    if layout == "single":
        save_file(state, str(root / "model.safetensors"), metadata={"format": "pt"})
    elif layout == "sharded":
        groups = [dict(list(state.items())[i::3]) for i in range(3)]
        for index, group in enumerate(groups, 1):
            filename = f"model-{index:05d}-of-00003.safetensors"
            save_file(group, str(root / filename), metadata={"format": "pt"})
            weight_map.update(dict.fromkeys(group, filename))
    elif layout == "per-tensor":
        for name, value in state.items():
            relative = f"tensors/{name}.safetensors"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            save_file({name: value}, str(path), metadata={"format": "pt"})
            weight_map[name] = relative
    else:
        raise AssertionError(layout)
    if layout != "single":
        (root / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": sum(t.nbytes for t in state.values())},
            "weight_map": weight_map,
        }))
    if profile == "qwen38-hbar-portable":
        source_files = []
        paths = {root / "model.safetensors"} if layout == "single" else {
            root / relative for relative in weight_map.values()
        }
        for path in sorted(paths):
            source_files.append({
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            })
        current_files = {row["path"]: row for row in source_files}
        tensors = {}
        for name, value in state.items():
            relative = "model.safetensors" if layout == "single" else weight_map[name]
            current = current_files[relative]
            tensors[name] = {
                "path": relative,
                "dtype": str(value.dtype).removeprefix("torch."),
                "shape": list(value.shape),
                "bytes": current["bytes"],
                "sha256": current["sha256"],
            }
        (root / "portable-export.json").write_text(json.dumps({
            "schema": conv._HBAR_PORTABLE_SCHEMA,
            "source_model_sha256": "0" * 64,
            "source_files": [{"path": "upstream.safetensors", "bytes": 1, "sha256": "0" * 64}],
            "source_config_sha256": "0" * 64,
            "books_conversion": "F32-to-BF16",
            "codes_and_scales": "copied-bitwise",
            "retained_tensors": "copied-bitwise",
            "tensors": tensors,
            "tensor_payload_bytes": sum(t.nbytes for t in state.values()),
            "codebooks": sorted(specs),
        }))
    return root, state


def write_public_mtp_source(root: Path) -> Path:
    root.mkdir(parents=True)
    config = tiny_config(mtp_layers=1)
    state, _ = source_state(config)
    rows = {}
    for name, value in state.items():
        if not name.startswith("mtp."):
            continue
        relative = f"tensors/{name}.safetensors"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({name: value}, str(path))
        rows[name] = {
            "path": relative,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }
    (root / "config.json").write_text(json.dumps(config.to_dict()))
    (root / "deployment.json").write_text(json.dumps({
        "schema": "qwen38-standalone-compressed-v1",
        "tensors": rows,
    }))
    return root


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class HbarHFDetectionTest(unittest.TestCase):
    def test_profiles_and_shard_layouts(self):
        cases = [
            ("qwen38-hbar-standalone", "per-tensor"),
            ("qwen38-hbar-portable", "sharded"),
            ("qwen38-hbar-trainer", "single"),
            ("qwen38-hbar-trainer", "sharded"),
        ]
        for profile, layout in cases:
            with self.subTest(profile=profile, layout=layout), tempfile.TemporaryDirectory() as tmp:
                src, state = write_source(Path(tmp) / "model", profile, layout)
                self.assertEqual(conv.detect_format(src), profile)
                shards, headers = conv._hbar_tensor_headers(src)
                self.assertEqual(set(headers), set(state))
                self.assertEqual(len(shards), 1 if layout == "single" else 3 if layout == "sharded" else len(state))
                expected_dtype = "F32" if profile.endswith("trainer") else "BF16"
                self.assertEqual(headers[CODED_NAME + ".books"]["dtype"], expected_dtype)

    def test_conflicting_identities_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _ = write_source(Path(tmp) / "model", "qwen38-hbar-trainer")
            config_path = src / "config.json"
            config = json.loads(config_path.read_text())
            config["auto_map"] = dict(conv._HBAR_RELEASE_AUTO_MAP)
            config_path.write_text(json.dumps(config))
            self.assertEqual(conv.detect_format(src), "qwen38-hbar-trainer")
            config["auto_map"] = {"AutoModelForImageTextToText": "other.Model"}
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "incompatible auto_map"):
                conv.detect_format(src)
            config.pop("auto_map")
            config["quantization_config"] = {"quant_method": "hbar_codebook"}
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "already a quantized"):
                conv.detect_format(src)

    def test_intermediate_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _ = write_source(Path(tmp) / "checkpoint-10", "qwen38-hbar-trainer")
            with self.assertRaisesRegex(ValueError, "intermediate checkpoint"):
                conv.detect_format(src)

    def test_unsafe_and_inconsistent_shards_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _ = write_source(Path(tmp) / "model", "qwen38-hbar-trainer", "sharded")
            index_path = src / "model.safetensors.index.json"
            index = json.loads(index_path.read_text())
            first = next(iter(index["weight_map"]))
            index["weight_map"][first] = "../outside.safetensors"
            index_path.write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError, "invalid or missing source shard"):
                conv._hbar_source_shards(src)
            index["weight_map"][first] = "rank_0.distcp"
            index_path.write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError, "unsupported source shard"):
                conv._hbar_source_shards(src)

    def test_index_header_mismatch_and_dual_model_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, state = write_source(Path(tmp) / "model", "qwen38-hbar-trainer", "sharded")
            index_path = src / "model.safetensors.index.json"
            index = json.loads(index_path.read_text())
            index["weight_map"].pop(next(iter(index["weight_map"])))
            index_path.write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError, "index does not match"):
                conv._hbar_tensor_headers(src)
            save_file(state, str(src / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "exactly one"):
                conv._hbar_source_shards(src)


def independent_source_digest(src: Path) -> str:
    single = src / "model.safetensors"
    if single.is_file():
        return file_sha256(single)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    rows = []
    for relative in sorted(set(index["weight_map"].values())):
        path = src / relative
        rows.append({
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        })
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


class HbarNativeStructureTest(unittest.TestCase):
    def test_native_config_and_complete_projection_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _ = write_source(Path(tmp) / "model", "qwen38-hbar-trainer")
            _, headers = conv._hbar_tensor_headers(src)
            structure = conv._hbar_native_structure(src, "qwen38-hbar-trainer", headers)
            self.assertEqual(structure["coded_names"], {CODED_NAME})
            self.assertEqual(len(structure["dense_names"]), 14)
            self.assertEqual(structure["config"]["architectures"], ["Qwen3_5ForConditionalGeneration"])
            self.assertNotIn("auto_map", structure["config"])
            self.assertNotIn("hbar_two_table", structure["config"])
            layers = structure["quantization_config"]["layers"]
            self.assertEqual(layers["0"]["down_proj"]["mode"], "coded")
            self.assertEqual(layers["0"]["gate_proj"], {"mode": "dense"})
            self.assertTrue(any(name.startswith("model.visual.") for name in headers))

    def test_mtp_sidecar_and_tied_weights_match_complete_state(self):
        for source_kind in ("standalone", "public"):
            with self.subTest(source=source_kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                if source_kind == "standalone":
                    mtp_source, source_state_values = write_source(
                        root / "initial", "qwen38-hbar-standalone", "per-tensor", mtp_layers=1
                    )
                    mtp_state = {
                        name: value for name, value in source_state_values.items()
                        if name.startswith("mtp.")
                    }
                else:
                    mtp_source = write_public_mtp_source(root / "initial")
                    mtp_state = {name: None for name in ["mtp.fc.weight", "mtp.layers.0.input_layernorm.weight"]}
                src, state = write_source(
                    root / "trained", "qwen38-hbar-trainer", mtp_layers=1, tied=True
                )
                self.assertFalse(any(name.startswith("mtp.") for name in state))
                self.assertNotIn("lm_head.weight", state)
                _, headers = conv._hbar_tensor_headers(src)
                with self.assertRaisesRegex(ValueError, "mtp-source is required"):
                    conv._hbar_native_structure(src, "qwen38-hbar-trainer", headers)
                structure = conv._hbar_native_structure(
                    src, "qwen38-hbar-trainer", headers, mtp_source=mtp_source
                )
                self.assertEqual(structure["external_mtp_names"], set(mtp_state))
                self.assertEqual(structure["source_tensor_count"], len(headers) + len(mtp_state))
                self.assertEqual(structure["mtp_identity"]["mtp_tensor_count"], len(mtp_state))

    def test_standalone_uses_own_mtp_and_rejects_incompatible_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            standalone, state = write_source(
                root / "initial", "qwen38-hbar-standalone", mtp_layers=1
            )
            _, standalone_headers = conv._hbar_tensor_headers(standalone)
            structure = conv._hbar_native_structure(
                standalone, "qwen38-hbar-standalone", standalone_headers
            )
            self.assertEqual(structure["external_mtp_names"], set())
            trainer, _ = write_source(root / "trained", "qwen38-hbar-trainer", mtp_layers=1)
            _, trainer_headers = conv._hbar_tensor_headers(trainer)
            config_path = standalone / "config.json"
            config = json.loads(config_path.read_text())
            config["text_config"]["hidden_size"] = 32
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "configuration is incompatible"):
                conv._hbar_native_structure(
                    trainer, "qwen38-hbar-trainer", trainer_headers, mtp_source=standalone
                )

    def test_missing_extra_shape_and_dtype_errors(self):
        cases = ("missing", "extra", "shape", "dtype")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                src, state = write_source(Path(tmp) / "model", "qwen38-hbar-trainer")
                embed = "model.language_model.embed_tokens.weight"
                dense = "model.language_model.layers.0.self_attn.q_proj.weight"
                if case == "missing":
                    state.pop(embed)
                elif case == "extra":
                    state["unexpected.weight"] = torch.ones(1, dtype=torch.bfloat16)
                elif case == "shape":
                    state[embed] = state[embed][:-1].contiguous()
                else:
                    state[dense] = state[dense].float()
                save_file(state, str(src / "model.safetensors"), metadata={"format": "pt"})
                _, headers = conv._hbar_tensor_headers(src)
                expected_message = {
                    "missing": "missing hbar source tensors",
                    "extra": "unexpected hbar source tensors",
                    "shape": "shape mismatch",
                    "dtype": "dtype mismatch",
                }[case]
                with self.assertRaisesRegex(ValueError, expected_message):
                    conv._hbar_native_structure(src, "qwen38-hbar-trainer", headers)

    def test_orig_shape_must_match_native_linear(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _ = write_source(Path(tmp) / "model", "qwen38-hbar-trainer")
            config_path = src / "config.json"
            config = json.loads(config_path.read_text())
            config["hbar_two_table"][CODED_NAME]["orig_shape"] = [16, 16]
            config_path.write_text(json.dumps(config))
            _, headers = conv._hbar_tensor_headers(src)
            with self.assertRaisesRegex(ValueError, "orig_shape mismatch"):
                conv._hbar_native_structure(src, "qwen38-hbar-trainer", headers)


def read_converted_model(root: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    config = json.loads((root / "config.json").read_text())
    single = root / "model.safetensors"
    paths = [single] if single.is_file() else sorted(set(
        root / relative for relative in json.loads(
            (root / "model.safetensors.index.json").read_text()
        )["weight_map"].values()
    ))
    values = {}
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as shard:
            for name in shard.keys():
                values[name] = shard.get_tensor(name)
    return config, values


def assert_tensor_bitwise(test: unittest.TestCase, actual: torch.Tensor, expected: torch.Tensor):
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertEqual(actual.shape, expected.shape)
    test.assertTrue(
        torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    )


class HbarConversionTest(unittest.TestCase):
    def test_trainer_fp32_rounding_transpose_and_retained_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, state = write_source(root / "trained", "qwen38-hbar-trainer")
            out = root / "out"
            conv.convert_hbar_hf(
                src, out, 1 << 20, False,
                expected_model_sha256=independent_source_digest(src),
            )
            config, values = read_converted_model(out)
            prefix = CODED_NAME
            assert_tensor_bitwise(
                self, values[prefix + ".codebooks"], state[prefix + ".books"].bfloat16()
            )
            assert_tensor_bitwise(
                self, values[prefix + ".codes"],
                state[prefix + ".codes"].permute(1, 0, 2).contiguous(),
            )
            assert_tensor_bitwise(self, values[prefix + ".scales"], state[prefix + ".scales"])
            dense = "model.language_model.layers.0.self_attn.q_proj.weight"
            assert_tensor_bitwise(self, values[dense], state[dense])
            self.assertEqual(values[prefix + ".coded_block_indices"].dtype, torch.int32)
            self.assertEqual(values[prefix + ".coded_block_indices"].tolist(), [0, 1, 2])
            self.assertNotIn(prefix + ".books", values)
            self.assertEqual(config["architectures"], ["Qwen3_5ForConditionalGeneration"])
            self.assertNotIn("auto_map", config)
            self.assertNotIn("hbar_two_table", config)
            self.assertEqual(config["quantization_config"]["quant_method"], "hbar_codebook")

    def test_all_profiles_and_mtp_sources_produce_identical_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial, initial_state = write_source(
                root / "initial", "qwen38-hbar-standalone", "per-tensor", mtp_layers=1
            )
            trainer, _ = write_source(
                root / "trained", "qwen38-hbar-trainer", "sharded", mtp_layers=1
            )
            portable, _ = write_source(
                root / "portable", "qwen38-hbar-portable", "sharded", mtp_layers=1
            )
            outputs = {}
            for name, src, digest, mtp_source in (
                ("standalone", initial, None, None),
                ("trainer", trainer, independent_source_digest(trainer), initial),
                ("portable", portable, None, initial),
            ):
                out = root / f"{name}-hf"
                conv.convert_hbar_hf(
                    src, out, 1 << 20, False,
                    expected_model_sha256=digest, mtp_source=mtp_source,
                )
                outputs[name] = read_converted_model(out)
            reference_config, reference = outputs["standalone"]
            self.assertEqual(len(reference), len(initial_state) + 1)
            for name in ("trainer", "portable"):
                config, values = outputs[name]
                self.assertEqual(config["quantization_config"], reference_config["quantization_config"])
                if name == "portable":
                    self.assertEqual(config, outputs["trainer"][0])
                self.assertEqual(set(values), set(reference))
                for tensor_name in reference:
                    assert_tensor_bitwise(self, values[tensor_name], reference[tensor_name])
            for tensor_name, value in initial_state.items():
                if tensor_name.startswith("mtp."):
                    assert_tensor_bitwise(self, reference[tensor_name], value)


class HbarConversionRejectionTest(unittest.TestCase):
    def test_invalid_coded_values_and_dtypes_do_not_publish(self):
        for case in ("out-of-range", "codes-dtype", "scales-dtype", "books-dtype"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                src, state = write_source(root / "source", "qwen38-hbar-standalone")
                if case == "out-of-range":
                    state[CODED_NAME + ".codes"].fill_(4)
                elif case == "codes-dtype":
                    state[CODED_NAME + ".codes"] = state[CODED_NAME + ".codes"].to(torch.int8)
                elif case == "scales-dtype":
                    state[CODED_NAME + ".scales"] = state[CODED_NAME + ".scales"].float()
                else:
                    state[CODED_NAME + ".books"] = state[CODED_NAME + ".books"].float()
                save_file(state, str(src / "model.safetensors"), metadata={"format": "pt"})
                out = root / "out"
                with self.assertRaises(ValueError):
                    conv.convert_hbar_hf(src, out, 1 << 20, False)
                self.assertFalse(out.exists())

    def test_missing_tokenizer_and_dense_fallback_do_not_publish(self):
        for case in ("tokenizer", "dense-fallback"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                src, _ = write_source(root / "source", "qwen38-hbar-standalone")
                if case == "tokenizer":
                    (src / "tokenizer.json").unlink()
                else:
                    config_path = src / "config.json"
                    config = json.loads(config_path.read_text())
                    config["hbar_two_table"] = {}
                    config_path.write_text(json.dumps(config))
                out = root / "out"
                with self.assertRaises(ValueError):
                    conv.convert_hbar_hf(src, out, 1 << 20, False)
                self.assertFalse(out.exists())

    def test_inconsistent_fused_projection_metadata_does_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, _ = write_source(root / "source", "qwen38-hbar-standalone")
            config_path = src / "config.json"
            config = json.loads(config_path.read_text())
            config["hbar_two_table"] = {
                CODED_NAME.replace("down_proj", "gate_proj"):
                    config["hbar_two_table"][CODED_NAME]
            }
            config_path.write_text(json.dumps(config))
            out = root / "out"
            with self.assertRaises(ValueError):
                conv.convert_hbar_hf(src, out, 1 << 20, False)
            self.assertFalse(out.exists())

    def test_packer_metadata_disagreement_does_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, _ = write_source(root / "source", "qwen38-hbar-standalone")
            original = conv._pack_qwen38_coded
            def wrong_metadata(*args, **kwargs):
                packed, metadata = original(*args, **kwargs)
                metadata["codebook_size"] += 1
                return packed, metadata
            out = root / "out"
            with mock.patch.object(conv, "_pack_qwen38_coded", side_effect=wrong_metadata):
                with self.assertRaisesRegex(ValueError, "metadata mismatch after packing"):
                    conv.convert_hbar_hf(src, out, 1 << 20, False)
            self.assertFalse(out.exists())


def directory_file_hashes(root: Path) -> dict:
    return {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted(root.rglob("*")) if path.is_file()
    }


class HbarAtomicPublicationTest(unittest.TestCase):
    def test_success_publishes_manifest_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial, _ = write_source(
                root / "initial", "qwen38-hbar-standalone", "per-tensor", mtp_layers=1
            )
            trainer, _ = write_source(root / "trained", "qwen38-hbar-trainer", mtp_layers=1)
            before = {
                "initial": directory_file_hashes(initial),
                "trainer": directory_file_hashes(trainer),
            }
            digest = independent_source_digest(trainer)
            out = root / "out"
            conv.convert_hbar_hf(
                trainer, out, 1 << 20, False,
                expected_model_sha256=digest, mtp_source=initial,
            )
            manifest = json.loads((out / conv._HBAR_CONVERSION_MANIFEST).read_text())
            self.assertEqual(manifest["schema"], "qwen38-hbar-vllm-conversion-v1")
            self.assertEqual(manifest["source_profile"], "qwen38-hbar-trainer")
            self.assertEqual(manifest["source_model_sha256"], digest)
            self.assertEqual(manifest["books_conversion"], "F32-to-BF16")
            self.assertEqual(manifest["coded_projection_count"], 1)
            self.assertEqual(manifest["dense_projection_count"], 14)
            self.assertEqual(manifest["mtp_tensor_count"], 2)
            self.assertEqual(manifest["mtp_source"]["source_profile"], "qwen38-hbar-standalone")
            self.assertEqual(manifest["output_tensor_count"], manifest["source_tensor_count"] + 1)
            for row in manifest["output_shards"]:
                self.assertEqual(row["sha256"], file_sha256(out / row["path"]))
            self.assertEqual(directory_file_hashes(initial), before["initial"])
            self.assertEqual(directory_file_hashes(trainer), before["trainer"])

    def test_cli_end_to_end_with_digest_and_mtp_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            initial, _ = write_source(root / "initial", "qwen38-hbar-standalone", mtp_layers=1)
            trainer, _ = write_source(root / "trained", "qwen38-hbar-trainer", mtp_layers=1)
            out = root / "published"
            argv = [
                "convert_to_hf_safetensors.py",
                "--src", str(trainer), "--dst", str(out),
                "--expected-model-sha256", independent_source_digest(trainer),
                "--mtp-source", str(initial), "--shard-gb", "1",
            ]
            with mock.patch.object(sys, "argv", argv):
                conv.main()
            config, _ = read_converted_model(out)
            manifest = json.loads((out / conv._HBAR_CONVERSION_MANIFEST).read_text())
            self.assertEqual(config["quantization_config"]["quant_method"], "hbar_codebook")
            self.assertEqual(manifest["mtp_tensor_count"], 2)
            self.assertEqual(manifest["source_profile"], "qwen38-hbar-trainer")

    def test_existing_destination_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, _ = write_source(root / "source", "qwen38-hbar-standalone")
            out = root / "out"
            out.mkdir()
            marker = out / "keep.txt"
            marker.write_text("original")
            with self.assertRaises(FileExistsError):
                conv.convert_hbar_hf(src, out, 1 << 20, False)
            self.assertEqual(marker.read_text(), "original")

    def test_write_failure_cleans_staging_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, _ = write_source(root / "source", "qwen38-hbar-standalone")
            before = directory_file_hashes(src)
            out = root / "out"
            def fail_write(_src, stage, *_args):
                stage.mkdir()
                (stage / "partial.safetensors").write_bytes(b"partial")
                raise OSError("injected write failure")
            with mock.patch.object(conv, "_write_output", side_effect=fail_write):
                with self.assertRaisesRegex(OSError, "injected write failure"):
                    conv.convert_hbar_hf(src, out, 1 << 20, False)
            self.assertFalse(out.exists())
            self.assertEqual(directory_file_hashes(src), before)
            self.assertEqual({p.name for p in root.iterdir()}, {"source"})


class HbarSourceIntegrityTest(unittest.TestCase):
    def test_trainer_single_digest_required_and_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _ = write_source(Path(tmp) / "model", "qwen38-hbar-trainer")
            with self.assertRaisesRegex(ValueError, "expected-model-sha256 is required"):
                conv._inspect_hbar_source(src, "qwen38-hbar-trainer", None)
            digest = independent_source_digest(src)
            _, _, identity = conv._inspect_hbar_source(
                src, "qwen38-hbar-trainer", digest
            )
            self.assertEqual(identity["source_model_sha256"], digest)
            self.assertEqual(digest, file_sha256(src / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                conv._inspect_hbar_source(src, "qwen38-hbar-trainer", "0" * 64)
            with self.assertRaisesRegex(ValueError, "lowercase SHA-256"):
                conv._inspect_hbar_source(src, "qwen38-hbar-trainer", "A" * 64)

    def test_sharded_digest_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _ = write_source(
                Path(tmp) / "model", "qwen38-hbar-trainer", "sharded"
            )
            digest = independent_source_digest(src)
            _, _, identity = conv._inspect_hbar_source(
                src, "qwen38-hbar-trainer", digest
            )
            self.assertEqual(identity["source_model_sha256"], digest)
            shard = src / sorted(set(
                json.loads((src / "model.safetensors.index.json").read_text())["weight_map"].values()
            ))[0]
            with shard.open("ab") as handle:
                handle.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                conv._inspect_hbar_source(src, "qwen38-hbar-trainer", digest)

    def test_portable_current_files_are_revalidated(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _ = write_source(
                Path(tmp) / "model", "qwen38-hbar-portable", "per-tensor"
            )
            _, _, identity = conv._inspect_hbar_source(
                src, "qwen38-hbar-portable", None
            )
            self.assertIn("portable_provenance", identity)
            path = src / "portable-export.json"
            portable = json.loads(path.read_text())
            portable["tensors"][CODED_NAME + ".books"]["sha256"] = "0" * 64
            path.write_text(json.dumps(portable))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                conv._inspect_hbar_source(src, "qwen38-hbar-portable", None)

    def test_cli_requires_trainer_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _ = write_source(Path(tmp) / "model", "qwen38-hbar-trainer")
            argv = [
                "convert_to_hf_safetensors.py", "--src", str(src),
                "--dst", str(Path(tmp) / "out"),
            ]
            errors = io.StringIO()
            with mock.patch.object(sys, "argv", argv), redirect_stderr(errors):
                with self.assertRaises(SystemExit) as raised:
                    conv.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("expected-model-sha256 is required", errors.getvalue())
            self.assertFalse((Path(tmp) / "out").exists())


if __name__ == "__main__":
    unittest.main()
