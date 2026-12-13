#!/usr/bin/env python3
"""Single experiment manifest for every native_codebook A/B arm.

Per design D1 (openspec change native-codebook-optimization-experiment-program):
each arm records model/checkpoint, tokenizer, prompt seed, request count,
input/output lengths, max_num_seqs, GPU physical id, CUDA graph, prefix
caching, cache root, commit/dirty-diff, Python/Torch/vLLM/Triton versions and
native module hashes.  Runner traces keep their own per-iteration records
(actual rows, phase, path); the manifest pins the *arm identity*.

The manifest is the anti-drift device: a result JSON without a valid manifest
is not comparable to other arms, because scheduler shapes and launch arguments
cannot be reconstructed from a summary table.

Usage (in-process, GPU arm):

    from experiment_manifest import build_manifest, validate_manifest
    manifest = build_manifest(
        model="...", gpu=4, workload=workload_dict, source_dir="...",
    )
    validate_manifest(manifest)           # raises ManifestError on missing fields
    result["manifest"] = manifest         # embed in the result JSON

The same module validates existing JSONs offline (no GPU, no vLLM import):

    python experiment_manifest.py check <result.json>...
    python -m pytest test_experiment_manifest.py -q
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

MANIFEST_SCHEMA_VERSION = 1


class ManifestError(ValueError):
    """Raised when a manifest is missing required fields or fails a check."""


# Dot-path -> human-readable meaning.  Everything here must be present in a
# *complete* arm manifest.  Optional-at-collection fields (fill-later) are in
# OPTIONAL_FIELDS below.
REQUIRED_FIELDS: dict[str, str] = {
    "schema_version": "manifest schema version",
    "arm": "which arm this record belongs to (e.g. dense / native / candidate)",
    "model": "model or checkpoint path",
    "tokenizer": "tokenizer path",
    "seed": "prompt / sampling seed",
    "workload.num_prompts": "number of requests",
    "workload.input_len": "input token length",
    "workload.output_len": "output token length",
    "workload.max_num_seqs": "scheduler max_num_seqs (NOT the decode batch)",
    "gpu.physical_id": "physical GPU index (4 or 5 on this host)",
    "gpu.name": "GPU device name",
    "gpu.isolation_check": "pre-run exclusive check result (see A0)",
    "cuda_graph": "CUDA graph enabled",
    "prefix_caching": "prefix caching enabled",
    "cache_root": "VLLM_CACHE_ROOT for this arm",
    "runtime.python": "python interpreter path/version",
    "runtime.torch": "torch version",
    "runtime.vllm": "vllm version + path",
    "runtime.triton": "triton version",
    "source.commit": "git commit of the vLLM tree used",
    "source.dirty": "dirty-file count of the vLLM tree",
    "source.native_codebook_sha256": "sha256 of native_codebook.py actually loaded",
    "source.native_codebook_triton_sha256": "sha256 of native_codebook_triton.py actually loaded",
    "started_at": "server / process start time (ISO-ish local string)",
}

# Recorded when available; their absence is reported but does not fail
# validation (e.g. dense arms have no native module hashes, and a standalone
# kernel probe has no decode-batch trace).
OPTIONAL_FIELDS: dict[str, str] = {
    "source.dirty_diff": "git diff --stat of the tree",
    "runtime.env": "selected VLLM_* env overrides",
    "decode_batch": "measured decode batch (from runner trace, never assumed)",
    "ended_at": "process end time",
    "gpu.post_run_isolation_check": "post-run exclusive check (see A0)",
}


def _get_path(data: Mapping[str, Any], path: str) -> Any:
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def validate_manifest(data: Mapping[str, Any], *, strict: bool = True) -> list[str]:
    """Validate a manifest mapping.

    Returns the list of missing *optional* field names (informational).
    Raises ManifestError if any REQUIRED field is missing or empty, or if the
    JSON-level invariants fail (schema_version, GPU index).

    strict=False is used by the fixture test to exercise the failure path
    without the caller needing try/except scaffolding.
    """
    missing: list[str] = []
    for path in REQUIRED_FIELDS:
        value = _get_path(data, path)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(path)
    if missing:
        msg = "manifest missing required fields: " + ", ".join(missing)
        if strict:
            raise ManifestError(msg)
        return missing

    if _get_path(data, "schema_version") != MANIFEST_SCHEMA_VERSION:
        if strict:
            raise ManifestError(
                f"schema_version {_get_path(data, 'schema_version')!r} != "
                f"{MANIFEST_SCHEMA_VERSION}"
            )
        return ["schema_version"]

    gpu_id = _get_path(data, "gpu.physical_id")
    if isinstance(gpu_id, int) and gpu_id not in (4, 5):
        if strict:
            raise ManifestError(
                f"gpu.physical_id {gpu_id} outside the exclusive set {{4, 5}}"
            )
        return ["gpu.physical_id"]

    return [p for p in OPTIONAL_FIELDS if _get_path(data, p) is None]


def _git(repo: Path, *args: str) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gpu_isolation(physical_id: int) -> dict[str, Any]:
    """nvidia-smi snapshot for the requested physical device (A0 check)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits", "-i", str(physical_id)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        index, mem_mib, util = (s.strip() for s in out.stdout.strip().split(","))
        return {
            "nvidia_smi": out.stdout.strip(),
            "memory_used_mib": int(mem_mib),
            "utilization_pct": int(util),
            "exclusive": int(mem_mib) <= 1 and int(util) == 0,
        }
    except Exception as exc:
        return {"nvidia_smi": None, "error": str(exc), "exclusive": None}


def build_manifest(
    *,
    arm: str,
    model: str,
    tokenizer: Optional[str],
    seed: int,
    workload: Mapping[str, Any],
    gpu: int,
    cache_root: str,
    cuda_graph: bool,
    prefix_caching: bool,
    source_dir: Optional[str] = None,
    native_modules: Optional[Mapping[str, str]] = None,
    env_overrides: Optional[Mapping[str, str]] = None,
    started_at: str,
) -> dict[str, Any]:
    """Collect every REQUIRED field in one process.

    native_modules: {"native_codebook": path, "native_codebook_triton": path}
    of the modules the process actually loaded (the in-process source-loading
    path, not site-packages).
    """
    import datetime

    physical_id = gpu
    gpu_iso = _gpu_isolation(physical_id)
    if gpu_iso.get("exclusive") is not True:
        print(
            f"WARNING: GPU {physical_id} not exclusive: {gpu_iso}",
            file=sys.stderr,
        )

    repo = Path(source_dir).resolve().parents[3] if source_dir else None
    source: dict[str, Any] = {"commit": "unknown", "dirty": -1}
    if repo is not None:
        source["commit"] = _git(repo, "rev-parse", "HEAD")
        diff_stat = _git(repo, "diff", "--stat")
        dirty = len(_git(repo, "status", "--porcelain").splitlines())
        source["dirty"] = dirty
        source["dirty_diff"] = diff_stat

    if native_modules:
        for key, attr in (
            ("native_codebook", "native_codebook_sha256"),
            ("native_codebook_triton", "native_codebook_triton_sha256"),
        ):
            if key in native_modules:
                source[attr] = _sha256(Path(native_modules[key]))
    if "native_codebook_sha256" not in source:
        source["native_codebook_sha256"] = "n/a (dense arm)"
    if "native_codebook_triton_sha256" not in source:
        source["native_codebook_triton_sha256"] = "n/a (dense arm)"

    import platform

    runtime = {
        "python": f"{sys.executable} ({platform.python_version()})",
        "torch": _optional_version("torch"),
        "vllm": _optional_version("vllm", with_path=True),
        "triton": _optional_version("triton"),
    }
    if env_overrides:
        runtime["env"] = dict(env_overrides)

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "arm": arm,
        "model": str(model),
        "tokenizer": str(tokenizer or model),
        "seed": int(seed),
        "workload": {
            "num_prompts": int(workload["num_prompts"]),
            "input_len": int(workload["input_len"]),
            "output_len": int(workload["output_len"]),
            "max_num_seqs": int(workload["max_num_seqs"]),
        },
        "gpu": {
            "physical_id": int(physical_id),
            "name": _gpu_name(physical_id),
            "isolation_check": gpu_iso,
        },
        "cuda_graph": bool(cuda_graph),
        "prefix_caching": bool(prefix_caching),
        "cache_root": str(cache_root),
        "runtime": runtime,
        "source": source,
        "started_at": started_at or datetime.datetime.now().isoformat(),
    }
    validate_manifest(manifest)
    return manifest


def _optional_version(module: str, *, with_path: bool = False) -> str:
    try:
        mod = __import__(module)
        version = getattr(mod, "__version__", "unknown")
        if with_path:
            return f"{version} ({getattr(mod, '__file__', 'unknown')})"
        return str(version)
    except Exception:
        return "not-importable-in-this-process"


def _gpu_name(physical_id: int) -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader",
             "-i", str(physical_id)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def check_result_files(paths: list[str]) -> int:
    """CLI: validate the manifest embedded in each result JSON.

    Exits non-zero if any file is unparsable, has no manifest, or the manifest
    is missing required fields.
    """
    failures = 0
    for raw in paths:
        path = Path(raw)
        try:
            data = json.loads(path.read_text())
        except Exception as exc:
            print(f"FAIL {path}: not parsable JSON ({exc})")
            failures += 1
            continue
        manifest = data.get("manifest") if isinstance(data, Mapping) else None
        if manifest is None:
            print(f"FAIL {path}: no 'manifest' key at top level")
            failures += 1
            continue
        try:
            optional_missing = validate_manifest(manifest)
        except ManifestError as exc:
            print(f"FAIL {path}: {exc}")
            failures += 1
            continue
        note = (f" (optional fields absent: {', '.join(optional_missing)})"
                if optional_missing else "")
        print(f"OK   {path}: manifest valid{note}")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "check":
        print(__doc__)
        sys.exit(2)
    sys.exit(check_result_files(sys.argv[2:]))
