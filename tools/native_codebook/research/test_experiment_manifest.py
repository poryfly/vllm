#!/usr/bin/env python3
"""Offline fixture test for experiment_manifest.py.

Runs without a GPU, without vLLM imports, and without git access: the
manifest is a pure data contract.  Verifies that

1. a complete fixture parses and validates,
2. every required field, when dropped, makes validation fail,
3. schema_version and gpu.physical_id invariants are enforced,
4. the CLI `check` subcommand exits non-zero on a manifest-less JSON.

Run:  python test_experiment_manifest.py
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment_manifest import (  # noqa: E402
    MANIFEST_SCHEMA_VERSION,
    ManifestError,
    REQUIRED_FIELDS,
    validate_manifest,
)

COMPLETE_FIXTURE = {
    "schema_version": MANIFEST_SCHEMA_VERSION,
    "arm": "native",
    "model": "/models/qwen38-27b-nc03-hf",
    "tokenizer": "/models/qwen38-27b-nc03-hf",
    "seed": 0,
    "workload": {
        "num_prompts": 100,
        "input_len": 512,
        "output_len": 64,
        "max_num_seqs": 16,
    },
    "gpu": {
        "physical_id": 4,
        "name": "NVIDIA H20",
        "isolation_check": {
            "nvidia_smi": "4, 0, 0",
            "memory_used_mib": 0,
            "utilization_pct": 0,
            "exclusive": True,
        },
    },
    "cuda_graph": True,
    "prefix_caching": False,
    "cache_root": "/tmp/nc_cache_native",
    "runtime": {
        "python": "/envs/vllm_debug/bin/python (3.12.15)",
        "torch": "2.9.0+cu126",
        "vllm": "0.1.dev190 (/site-packages/vllm)",
        "triton": "3.5.0",
    },
    "source": {
        "commit": "b0317867bbab657272ef0ecc9b955b5a980b1fc6",
        "dirty": 2,
        "dirty_diff": " 2 files changed",
        "native_codebook_sha256": "a" * 64,
        "native_codebook_triton_sha256": "b" * 64,
    },
    "started_at": "2026-12-10T10:00:00",
}


def drop_field(data: dict, path: str) -> dict:
    """Return a deep copy with one dotted path removed (or blanked)."""
    out = copy.deepcopy(data)
    parts = path.split(".")
    cur = out
    for part in parts[:-1]:
        cur = cur[part]
    if parts[-1] in cur:
        del cur[parts[-1]]
    return out


def blank_field(data: dict, path: str) -> dict:
    """Deep copy with one string field blanked (empty should also fail)."""
    out = copy.deepcopy(data)
    parts = path.split(".")
    cur = out
    for part in parts[:-1]:
        cur = cur[part]
    cur[parts[-1]] = "   "
    return out


def test_complete_fixture_passes() -> None:
    missing = validate_manifest(COMPLETE_FIXTURE)
    # Optional fields intentionally absent in the fixture: report but pass.
    assert isinstance(missing, list), "complete manifest must validate"


def test_each_required_field_is_enforced() -> None:
    failures = []
    for path in REQUIRED_FIELDS:
        for mutated, how in (
            (drop_field(COMPLETE_FIXTURE, path), "dropped"),
            (blank_field(COMPLETE_FIXTURE, path), "blanked"),
        ):
            try:
                validate_manifest(mutated, strict=False)
            except ManifestError:
                failures.append(f"{path} ({how}) raised anyway")
                continue
            # strict=False returns the missing list; the field must be listed.
            missing = validate_manifest(mutated, strict=False)
            if isinstance(missing, list) and path not in missing:
                failures.append(f"{path} ({how}) not flagged as missing")
    assert not failures, "\n".join(failures)


def test_schema_version_invariant() -> None:
    bad = copy.deepcopy(COMPLETE_FIXTURE)
    bad["schema_version"] = 99
    try:
        validate_manifest(bad)
    except ManifestError as exc:
        assert "schema_version" in str(exc)
    else:
        raise AssertionError("wrong schema_version must fail")


def test_gpu_invariant() -> None:
    bad = copy.deepcopy(COMPLETE_FIXTURE)
    bad["gpu"]["physical_id"] = 1
    try:
        validate_manifest(bad)
    except ManifestError as exc:
        assert "4, 5" in str(exc)
    else:
        raise AssertionError("gpu.physical_id outside {4,5} must fail")


def test_result_json_parsing() -> None:
    """Result JSON with an embedded manifest parses and validates."""
    result = {"arm": "native", "timing": {}, "manifest": COMPLETE_FIXTURE}
    json.loads(json.dumps(result))  # must be JSON-round-trippable
    validate_manifest(result["manifest"])


def test_cli_check_rejects_manifestless_json() -> None:
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        good = Path(tmp) / "good.json"
        bad = Path(tmp) / "bad.json"
        good.write_text(json.dumps({"manifest": COMPLETE_FIXTURE}))
        bad.write_text(json.dumps({"arm": "native", "timing": {}}))
        incomplete = Path(tmp) / "incomplete.json"
        incomplete.write_text(
            json.dumps({"manifest": drop_field(COMPLETE_FIXTURE, "seed")})
        )
        proc = subprocess.run(
            [sys.executable, str(here / "experiment_manifest.py"),
             "check", str(good), str(bad), str(incomplete)],
            capture_output=True, text=True,
        )
        assert "OK   " in proc.stdout, proc.stdout
        assert "FAIL" in proc.stdout, proc.stdout
        assert proc.returncode == 1, "CLI must exit non-zero when any file fails"
        assert "seed" in proc.stdout, "missing field must be named"


if __name__ == "__main__":
    test_complete_fixture_passes()
    test_each_required_field_is_enforced()
    test_schema_version_invariant()
    test_gpu_invariant()
    test_result_json_parsing()
    test_cli_check_rejects_manifestless_json()
    print("all manifest fixture tests passed")
