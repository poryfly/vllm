# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Hbar codebook quantization for Qwen3 models.

Supports dual-table additive 8-wide block codebook quantization with optional
DCT+Householder orthogonal basis transforms on input activations (32B).

Stage 1: Pure PyTorch reference path.
Stage 2: Triton/CUDA fused kernels (future).
"""

import math
import os
from typing import Any

import torch
import torch.nn as nn

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_LEGACY_ENV_NAMES = sorted(name for name in os.environ if name.startswith("VLLM_NC_"))
if _LEGACY_ENV_NAMES:
    raise RuntimeError(
        "VLLM_NC_* environment variables have been removed. Use the "
        "corresponding VLLM_HBAR_CODEBOOK_* variables instead; found: "
        + ", ".join(_LEGACY_ENV_NAMES)
    )


_BASIS_REFLECTIONS = 64

# Max activation rows per Triton launch. Prefill stays on the reconstruction
# path: measured 2-3x slower on the fused kernel because each fed row re-reads
# its codebook entries, while the reconstruction cost is amortised over the
# whole prompt. Decode (batch 1) is where the fused kernel wins.
_MAX_TRITON_BATCH = 16
_TRITON_FALLBACK_WARNED = False

# Runtime toggles for the v3 optimizations (default enabled; set env to "0" to disable).
_ENABLE_MERGED_LAUNCH = os.environ.get("VLLM_HBAR_CODEBOOK_MERGED_LAUNCH", "1") != "0"
_ENABLE_SPLIT_K = os.environ.get("VLLM_HBAR_CODEBOOK_SPLIT_K", "1") != "0"
_GROUP_SIZE = int(os.environ.get("VLLM_HBAR_CODEBOOK_GROUP_SIZE", "1"))

# Wrap the quantized linear in a custom op so the batch dispatch runs at
# execution time. Without it, torch.compile resolves the `batch <= 16` branch
# once during tracing and vLLM drops the guards, so every decode step replays
# whichever path the warmup batch selected (see docs/hbar_codebook_27b_30pct_eval.md).
_ENABLE_CUSTOM_OP = os.environ.get("VLLM_HBAR_CODEBOOK_CUSTOM_OP", "1") != "0"

# Batch ceiling for the Triton kernel inside the custom op. Kept at 1: the kernel
# re-reads the codebook for every input row, so at batch>1 the expand-once-then-
# GEMM path wins. Measured on 30% at 512-in/64-out (isolated compile caches):
#   batch=1  : gemv 28.98 ms  <  expand+GEMM 39.71 ms   -> Triton (this ceiling)
#   batch=8  : expand+GEMM 1.06 req/s > gemv 0.75 req/s -> expand+GEMM
#   batch~90 : expand+GEMM 3.58 req/s                   -> expand+GEMM
# The remaining batch-8 gap to the Inductor-fused reconstruction (1.89 req/s) is
# the prefill fusion loss documented in docs/hbar_codebook_27b_30pct_eval.md §3.2.
_NC_OP_MAX_BATCH = int(os.environ.get("VLLM_HBAR_CODEBOOK_OP_MAX_BATCH", "1"))

# Selective persistent expansion (task 3.2, openspec
# native-codebook-optimization-experiment-program).  Comma-separated list of
# projection selectors; a layer whose `prefix` matches (by full name, by
# trailing kind, or "ALL" for the full upper bound) materialises its dense
# BF16 weight at load time and serves every forward from it.  The coded
# tensors stay loaded as the fallback: memory pressure or a kernel failure
# simply routes back to the coded path (see _apply_fused/_apply_standalone).
# Empty (default) = no expansion, identical to the shipped behaviour.
_PERSISTENT_EXPANSIONS_RAW = os.environ.get("VLLM_HBAR_CODEBOOK_PERSISTENT_EXPANSIONS", "")


def _persistent_expansion_selected(prefix: str) -> bool:
    if not _PERSISTENT_EXPANSIONS_RAW:
        return False
    selectors = [s.strip() for s in _PERSISTENT_EXPANSIONS_RAW.split(",")
                 if s.strip()]
    if "ALL" in selectors:
        return True
    kind = prefix.split(".")[-1]
    # Checkpoint-side names carry the HF prefix ("model.language_model."),
    # which vLLM's WeightsMapper strips before the layers see them; match on
    # both the exact name and the stripped form.
    def _norm(s: str) -> str:
        # Strip every known prefix form down to the "layers.N.*" core:
        # checkpoint "model.language_model.layers...", engine
        # "language_model.model.layers...", and plain "model.layers..." all
        # refer to the same projection.
        for junk in ("model.language_model.", "language_model.model.",
                     "language_model.", "model."):
            if s.startswith(junk):
                s = s[len(junk):]
        return s
    n_prefix = _norm(prefix)
    return any(prefix == s or kind == s or _norm(s) == n_prefix
               for s in selectors)


def _expand_group_dense(g: dict, device, dtype) -> torch.Tensor:
    """Materialise a launch group's full dense bf16 weight.

    Returns [total_rows, in_features]; used by the persistent-expansion
    cache and by the task-3.3 measurements.  Only valid for identity block
    indices (the same constraint as the expand prefill path).
    """
    from .hbar_codebook_triton import hbar_codebook_expand_weight

    codes = g["codes"]
    books = g["codebooks"]
    bw = books.shape[3]
    total_blocks = g["num_coded_blocks"] + g["num_dense_blocks"]
    w = torch.empty(g["total_rows"], total_blocks * bw, device=device,
                    dtype=dtype)
    hbar_codebook_expand_weight(
        codes, books, g["scales"], g["coded_block_indices"],
        g["dense_values"] if g["has_dense"] else None,
        g["dense_block_indices"] if g["has_dense"] else None,
        w, contiguous=g.get("contiguous", False),
    )
    return w


# Fuse the codebook decode into the batch>1 GEMM so the expanded bf16 weight is
# never written to HBM. Whether this wins depends on batch and geometry
# (docs/hbar_codebook_27b_30pct_eval.md §12/§14/§15): the GEMM must be
# bandwidth-bound (batch <= 64 measured) and the shard needs enough N-dim
# parallelism (rows/nc >= 16) to fill the SMs while paying the gather depth.
# Prefill (batch ~3300) must never take this path (1.65-1.69x loss). Default
# on since the batch-partitioned dispatch gates passed (§16: c8 -20.7% TPOT,
# no regressions); set VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM=0 to roll back.
_ENABLE_FUSED_DECODE_GEMM = (
    os.environ.get("VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM", "1") != "0"
)

# Batch ceiling for the fused decode GEMM. CUDA-graph capture evaluates the
# dispatch per capture size, so the ceiling must align with capture buckets:
# sizes <= 64 are all captured with the fused path, sizes >= 72 with
# expand+GEMM. 64 is itself a capture size, so no bucket straddles it.
_FUSED_DECODE_MAX_BATCH = int(
    os.environ.get("VLLM_HBAR_CODEBOOK_FUSED_DECODE_MAX_BATCH", "64")
)

# Geometry eligibility: the fused kernel tiles N by BN, so a shard with few
# rows per coded block cannot fill the SMs while the gather depth nc is paid
# in full; expand+GEMM wins there. Measured on nc05's eight coded projection
# classes (§15): winners have rows/nc >= 16.0, losers <= 9.6.
_FUSED_DECODE_MIN_ROWS_PER_BLOCK = 16


def _fused_decode_bn(rows: int) -> int:
    """BN band calibrated on the three winning geometries (§15.1)."""
    if rows >= 16384:
        return 128
    if rows >= 12288:
        return 64
    return 32

# Shards that could not take the fused path while the switch was on, keyed by
# reason. The fused kernel is only valid for identity block indices and for
# groups without retained dense blocks, and a wrong fallback is silent — the
# output is still produced, just by the slow path. This counter is the only
# evidence that a model quietly lost the optimisation, so it is kept cheap
# (dict increment, no allocation) and logged once per reason.
_FUSED_DECODE_FALLBACKS: dict[str, int] = {}
_FUSED_DECODE_FALLBACK_LOGGED: set[str] = set()

# Per-path call accounting, read by the serving-trace runner (task 2.2 of the
# experiment program): every coded forward increments exactly one counter, so
# the runner trace can attribute each iteration to GEMV vs expand+GEMM instead
# of inferring it from max_num_seqs.  Counters are plain dict increments —
# cheap enough to leave on in production, and the runner snapshots+clears them
# per iteration.
_PATH_CALLS: dict[str, int] = {}

# Capture-time dispatch map, keyed by the input batch the dispatch decision saw.
# CUDA-graph replay bypasses Python entirely, so per-iteration counters only
# fire on eager calls; the replayed graph's path was baked in when the graph
# was captured.  This map records what the dispatch chose for each capture
# batch size, letting the serving trace attribute replay iterations to their
# path by the graph bucket (padded rows) instead of guessing from max_num_seqs.
_PATH_BY_BATCH: dict[int, dict[str, int]] = {}


def _note_path(path: str, groups: int = 1, batch: int | None = None) -> None:
    _PATH_CALLS[path] = _PATH_CALLS.get(path, 0) + groups
    if batch is not None:
        by_batch = _PATH_BY_BATCH.setdefault(batch, {})
        by_batch[path] = by_batch.get(path, 0) + groups


def nc_path_call_counts() -> dict[str, int]:
    """Snapshot of per-path call counters since the last clear."""
    return dict(_PATH_CALLS)


def nc_path_calls_clear() -> None:
    _PATH_CALLS.clear()


def nc_path_by_batch() -> dict[int, dict[str, int]]:
    """Capture-time dispatch decisions, keyed by input batch size."""
    return {batch: dict(paths) for batch, paths in _PATH_BY_BATCH.items()}


def _note_fused_decode_fallback(reason: str) -> None:
    _FUSED_DECODE_FALLBACKS[reason] = _FUSED_DECODE_FALLBACKS.get(reason, 0) + 1
    if reason not in _FUSED_DECODE_FALLBACK_LOGGED:
        _FUSED_DECODE_FALLBACK_LOGGED.add(reason)
        logger.warning(
            "hbar_codebook: fused decode GEMM declined (%s); that shard "
            "uses expand+GEMM. This is correct but slower.", reason,
        )


logger.info(
    "hbar_codebook: custom op %s (batch ceiling %d, split-K %s, merged launch %s)",
    "enabled" if _ENABLE_CUSTOM_OP else "disabled",
    _NC_OP_MAX_BATCH,
    _ENABLE_SPLIT_K,
    _ENABLE_MERGED_LAUNCH,
)
if _ENABLE_CUSTOM_OP:
    logger.warning(
        "hbar_codebook custom op trades TTFT for decode throughput: measured "
        "+34% (20% model) / +99% (30% model) first-token latency for "
        "-22%/-27% decode TPOT, because prefill reconstruction can no longer "
        "be fused by Inductor. Set VLLM_HBAR_CODEBOOK_CUSTOM_OP=0 to restore the old "
        "behaviour."
    )


def _warn_triton_fallback(exc: Exception) -> None:
    global _TRITON_FALLBACK_WARNED
    if not _TRITON_FALLBACK_WARNED:
        _TRITON_FALLBACK_WARNED = True
        import warnings

        warnings.warn(
            f"hbar_codebook Triton path failed, falling back to PyTorch: {exc!r}",
            stacklevel=2,
        )


def _default_copy_loader(param: torch.Tensor, loaded_weight: torch.Tensor,
                         loaded_shard_id=None) -> None:
    """Plain-copy weight loader for coded params (shapes already match)."""
    assert param.data.shape == loaded_weight.shape, (
        f"shape mismatch: param {param.data.shape} vs "
        f"loaded {loaded_weight.shape}"
    )
    param.data.copy_(loaded_weight)

# Maps vLLM fused layer name -> (sub-projection names, shard prefixes)
_FUSED_PROJS: dict[str, list[str]] = {
    "qkv_proj": ["q", "k", "v"],
    "gate_up_proj": ["gate", "up"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}

# Maps a fused layer's shard to the output-segment indices it spans. Only
# needed when one checkpoint tensor covers several merged output segments.
# Qwen3.5's in_proj_qkvz is merged with output_sizes [k, k, v, v], while the
# checkpoint stores in_proj_qkv (q+k+v = segments 0,1,2) and in_proj_z (v =
# segment 3) as two separate tensors.
_FUSED_SHARD_SEGMENTS: dict[str, tuple[tuple[int, ...], ...]] = {
    "in_proj_qkvz": ((0, 1, 2), (3,)),
}

# Maps sub-projection names to their HF checkpoint names
_HF_PROJ_NAME: dict[str, str] = {
    "q": "q_proj", "k": "k_proj", "v": "v_proj",
    "gate": "gate_proj", "up": "up_proj",
    "o": "o_proj", "down": "down_proj",
    "in_proj_qkv": "in_proj_qkv", "in_proj_z": "in_proj_z",
    "in_proj_b": "in_proj_b", "in_proj_a": "in_proj_a",
}

_CODED_SUFFIXES = (
    ".codes", ".codebooks", ".scales",
    ".coded_block_indices", ".dense_values", ".dense_block_indices",
    ".basis_vectors",
)


class HbarCodebookConfig(QuantizationConfig):
    """Config for hbar_codebook quantization."""

    def __init__(
        self,
        block_width: int,
        num_tables: int,
        version: str,
        layers: dict[str, dict[str, dict]],
    ) -> None:
        super().__init__()
        self.block_width = block_width
        self.num_tables = num_tables
        self.version = version
        self.layers = layers  # {layer_idx_str: {proj_name: proj_meta}}

    def __repr__(self) -> str:
        return (
            f"HbarCodebookConfig(block_width={self.block_width}, "
            f"num_tables={self.num_tables}, version={self.version})"
        )

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "hbar_codebook"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "HbarCodebookConfig":
        # config is the quantization_config subdict, not the full model config
        return cls(
            block_width=config.get("block_width", 8),
            num_tables=config.get("num_tables", 2),
            version=config.get("version", "1.0"),
            layers=config.get("layers", {}),
        )

    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> "QuantizeMethodBase | None":
        if isinstance(layer, LinearBase):
            return HbarCodebookLinearMethod(self)
        return None

    @staticmethod
    def get_checkpoint_weight_mapper():
        from vllm.model_executor.models.utils import WeightsMapper

        # Remap per-sub-projection keys from HF checkpoint into fused layer params.
        # e.g. self_attn.q_proj.codes -> self_attn.qkv_proj.q_codes
        substr_map: dict[str, str | None] = {}
        stacked_map: dict[str, tuple[str, list[int] | None]] = {}

        for shard in ("q", "k", "v"):
            substr_map[f"self_attn.{shard}_proj."] = f"self_attn.qkv_proj.{shard}_"
        for shard in ("gate", "up"):
            substr_map[f"mlp.{shard}_proj."] = f"mlp.gate_up_proj.{shard}_"

        # Qwen3.5 GDN fused projections (linear_attn). The model's own
        # hf_to_vllm_mapper fuses these via orig_to_new_stacked with shard ids;
        # override that stacked mapping with a no-op (same key, no shard) and
        # map the per-sub-projection dot suffix into per-shard param prefixes.
        for shard in ("in_proj_qkv", "in_proj_z"):
            substr_map[f"linear_attn.{shard}."] = (
                f"linear_attn.in_proj_qkvz.{shard}_")
            stacked_map[f".{shard}"] = (f".{shard}", None)
        for shard in ("in_proj_b", "in_proj_a"):
            substr_map[f"linear_attn.{shard}."] = (
                f"linear_attn.in_proj_ba.{shard}_")
            stacked_map[f".{shard}"] = (f".{shard}", None)

        # Remap basis vectors stored separately into the first fused layer
        # for each group: hbar_codebook_basis.{group} -> {scope}.{layer}.basis_vectors
        substr_map["hbar_codebook_basis.qkv"] = "self_attn.qkv_proj.basis_vectors"
        substr_map["hbar_codebook_basis.o"] = "self_attn.o_proj.basis_vectors"
        substr_map["hbar_codebook_basis.gate_up"] = "mlp.gate_up_proj.basis_vectors"
        substr_map["hbar_codebook_basis.down"] = "mlp.down_proj.basis_vectors"

        return WeightsMapper(
            orig_to_new_substr=substr_map, orig_to_new_stacked=stacked_map)


class HbarCodebookLinearMethod(QuantizeMethodBase):
    """Linear method for native codebook quantization.

    Handles both standalone projections (o_proj, down_proj) and fused projections
    (qkv_proj, gate_up_proj). Dense projections fall back to plain weight tensors.
    """

    def __init__(self, quant_config: HbarCodebookConfig):
        self.quant_config = quant_config

    def _layer_proj_meta(self, layer_prefix: str) -> tuple[str | None, dict]:
        """Extract layer_idx and proj_name from a layer prefix, return meta."""
        # prefix format: model.layers.{i}.{scope}.{proj_name}
        # MTP draft prefixes ("mtp.layers.0.*") must NOT inherit the target
        # layer config: the checkpoint ships the draft weights dense, and the
        # quant config's `layers` dict indexes *target* layers only.  Mapping
        # mtp.layers.0 onto layers["0"] makes create_weights register coded
        # params that load_weights can never fill ("no parameter named
        # layers.0.mlp.down_proj.weight", 2026-12-10 MTP smoke).  Force dense.
        if layer_prefix.startswith("mtp.") or ".mtp." in layer_prefix:
            return None, {"mode": "dense"}
        parts = layer_prefix.split(".")
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts):
                try:
                    layer_idx = parts[i + 1]
                    proj_name = parts[-1]
                    layer_meta = self.quant_config.layers.get(layer_idx, {})
                    return layer_idx, layer_meta.get(proj_name, {})
                except (IndexError, ValueError):
                    break
        return None, {}

    def _fused_shard_meta(self, layer_prefix: str) -> list[tuple[str, dict]]:
        """For a fused layer, return [(shard_prefix, proj_meta), ...] ordered."""
        # MTP draft layers are dense (see _layer_proj_meta).
        if layer_prefix.startswith("mtp.") or ".mtp." in layer_prefix:
            return [(s, {"mode": "dense"}) for s in
                    _FUSED_PROJS.get(layer_prefix.split(".")[-1], [])]
        parts = layer_prefix.split(".")
        fused_name = parts[-1]
        shards = _FUSED_PROJS.get(fused_name, [])
        if not shards:
            return []
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts):
                try:
                    layer_idx = parts[i + 1]
                    layer_meta = self.quant_config.layers.get(layer_idx, {})
                    result = []
                    for shard in shards:
                        hf_name = _HF_PROJ_NAME[shard]
                        result.append((shard, layer_meta.get(hf_name, {})))
                    return result
                except (IndexError, ValueError):
                    break
        return [(s, {}) for s in shards]

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        prefix = getattr(layer, "prefix", "")
        fused_name = prefix.split(".")[-1]
        is_fused = fused_name in _FUSED_PROJS

        if is_fused:
            self._create_fused_weights(
                layer, prefix, fused_name, output_partition_sizes,
                params_dtype, extra_weight_attrs,
            )
        else:
            self._create_standalone_weights(
                layer, prefix, output_partition_sizes,
                params_dtype, extra_weight_attrs,
            )

    def _create_standalone_weights(
        self,
        layer: nn.Module,
        prefix: str,
        output_partition_sizes: list[int],
        params_dtype: torch.dtype,
        extra_weight_attrs: dict,
    ):
        """Register weights for a non-fused projection (o_proj, down_proj)."""
        _, proj_meta = self._layer_proj_meta(prefix)
        mode = proj_meta.get("mode", "dense")
        out_per_rank = sum(output_partition_sizes)

        if mode == "dense":
            wl = extra_weight_attrs.get("weight_loader", _default_copy_loader)
            weight = nn.Parameter(
                torch.empty(out_per_rank, layer.input_size_per_partition
                            if hasattr(layer, "input_size_per_partition")
                            else layer.input_size, dtype=params_dtype),
                requires_grad=False,
            )
            weight.weight_loader = wl  # type: ignore[attr-defined]
            set_weight_attrs(weight, {"output_dim": 0})
            layer.register_parameter("weight", weight)
            return

        self._register_coded_params(
            layer, "", out_per_rank, proj_meta, params_dtype, extra_weight_attrs
        )
        self._register_basis(layer, [proj_meta], params_dtype)

    def _create_fused_weights(
        self,
        layer: nn.Module,
        prefix: str,
        fused_name: str,
        output_partition_sizes: list[int],
        params_dtype: torch.dtype,
        extra_weight_attrs: dict,
    ):
        """Register weights for a fused projection (qkv_proj, gate_up_proj)."""
        shard_meta_list = self._fused_shard_meta(prefix)
        shards = _FUSED_PROJS[fused_name]
        segment_map = _FUSED_SHARD_SEGMENTS.get(fused_name)

        # Per-shard output size = sum of the merged output segments each shard
        # spans. Default is one segment per shard (shard i -> segment i); the
        # GDN in_proj_qkvz shard spans three segments (q+k+v).
        shard_sizes: list[int] = []
        for i in range(len(shards)):
            segs = segment_map[i] if segment_map is not None else (i,)
            shard_sizes.append(
                sum(output_partition_sizes[j] for j in segs
                    if j < len(output_partition_sizes))
            )

        # Always register per-shard params, even when every shard is dense, so
        # checkpoint keys like q_proj.weight -> qkv_proj.q_weight resolve.
        for i, (shard, proj_meta) in enumerate(shard_meta_list):
            mode = proj_meta.get("mode", "dense")
            out_shard = shard_sizes[i]
            if mode == "dense":
                in_dim = (layer.input_size_per_partition
                          if hasattr(layer, "input_size_per_partition")
                          else layer.input_size)
                w = nn.Parameter(
                    torch.empty(out_shard, in_dim, dtype=params_dtype),
                    requires_grad=False,
                )
                # Per-shard dense weight is loaded as-is; the fused layer's
                # loader would treat it as an already-fused tensor and narrow it.
                w.weight_loader = _default_copy_loader  # type: ignore[attr-defined]
                layer.register_parameter(f"{shard}_weight", w)
            else:
                self._register_coded_params(
                    layer, f"{shard}_", out_shard, proj_meta, params_dtype, extra_weight_attrs
                )

        self._register_basis(
            layer, [m for _, m in shard_meta_list], params_dtype
        )
        layer._nc_shard_names = shards
        layer._nc_shard_meta = dict(shard_meta_list)
        layer._nc_output_partition_sizes = shard_sizes
        layer._nc_total_out = sum(shard_sizes)

    def _register_basis(
        self,
        layer: nn.Module,
        proj_metas: list[dict],
        params_dtype: torch.dtype,
    ) -> None:
        """Register Householder vectors [R, in_features] when any shard uses a basis."""
        basis_types = {
            m.get("basis_type", "identity")
            for m in proj_metas
            if m.get("mode", "dense") != "dense"
        }
        basis_types.discard("identity")
        if not basis_types:
            return
        if len(basis_types) > 1:
            raise ValueError(f"Mixed basis types in one layer: {basis_types}")
        in_dim = (layer.input_size_per_partition
                  if hasattr(layer, "input_size_per_partition")
                  else layer.input_size)
        bv = nn.Parameter(
            torch.empty(_BASIS_REFLECTIONS, in_dim, dtype=params_dtype),
            requires_grad=False,
        )
        bv.weight_loader = _default_copy_loader  # type: ignore[attr-defined]
        layer.register_parameter("basis_vectors", bv)
        layer._basis_type = basis_types.pop()

    def _register_coded_params(
        self,
        layer: nn.Module,
        name_prefix: str,
        out_rows: int,
        proj_meta: dict,
        params_dtype: torch.dtype,
        extra_weight_attrs: dict,
    ):
        K = proj_meta.get("codebook_size", 256)
        num_coded = proj_meta.get("num_coded_blocks", 0)
        num_dense = proj_meta.get("num_dense_blocks", 0)
        block_width = self.quant_config.block_width
        num_tables = self.quant_config.num_tables
        # Index width follows the codebook size; uint8 only covers K <= 256.
        if K <= 256:
            code_dtype = torch.uint8
        elif K <= 32768:
            code_dtype = torch.int16
        else:
            code_dtype = torch.int32
        wl = extra_weight_attrs.get("weight_loader", _default_copy_loader)

        def _param(data: torch.Tensor) -> nn.Parameter:
            p = nn.Parameter(data, requires_grad=False)
            # Set weight_loader so AutoWeightsLoader can call p.weight_loader(p, t)
            p.weight_loader = wl  # type: ignore[attr-defined]
            return p

        codes = _param(torch.empty(out_rows, num_coded, num_tables, dtype=code_dtype))
        codebooks = _param(
            torch.empty(num_coded, num_tables, K, block_width, dtype=params_dtype)
        )
        scales = _param(torch.empty(out_rows, dtype=params_dtype))
        coded_idx = _param(torch.empty(num_coded, dtype=torch.int32))

        layer.register_parameter(f"{name_prefix}codes", codes)
        layer.register_parameter(f"{name_prefix}codebooks", codebooks)
        layer.register_parameter(f"{name_prefix}scales", scales)
        layer.register_parameter(f"{name_prefix}coded_block_indices", coded_idx)

        if num_dense > 0:
            dense_vals = _param(torch.empty(out_rows, num_dense * block_width, dtype=params_dtype))
            dense_idx = _param(torch.empty(num_dense, dtype=torch.int32))
            layer.register_parameter(f"{name_prefix}dense_values", dense_vals)
            layer.register_parameter(f"{name_prefix}dense_block_indices", dense_idx)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Precompute Householder factor and fused-layer launch groups."""
        if hasattr(layer, "basis_vectors"):
            bv = layer.basis_vectors
            del layer.basis_vectors
            # re-register as a buffer so it doesn't require grad
            layer.register_buffer("_basis_vectors", bv.data
                                  if isinstance(bv, nn.Parameter) else bv)
            layer.register_buffer("_basis_factor", _compact_factor(layer._basis_vectors))
            layer._nc_has_basis = True

        if hasattr(layer, "_nc_shard_names"):
            self._build_fused_groups(layer)
        elif hasattr(layer, "codes"):
            self._build_standalone_group(layer)

        self._maybe_persistent_expansion(layer)
        self._cache_custom_op_meta(layer)

    def _maybe_persistent_expansion(self, layer: nn.Module) -> None:
        """Materialise the dense weight for selected projections (3.2).

        Selection is prefix-based (full name, trailing kind, or ALL).  The
        dense tensor is registered as `_nc_persistent_dense`; forward paths
        check it first and fall back to the coded path on any failure.  The
        checkpoint is never modified; switching the env off restores the
        coded path exactly (nothing else reads `_nc_persistent_dense`).
        """
        prefix = getattr(layer, "prefix", "")
        groups = getattr(layer, "_nc_groups", None)
        standalone = getattr(layer, "_nc_standalone_group", None)
        # Standalone groups only: a fused layer's dense-buffer assembly would
        # have to interleave coded and dense shard columns, and the standalone
        # forward path is the proven-correct one.  Fused layers stay on the
        # coded path even when selected (they keep the fallback semantics).
        if standalone is not None:
            g_list = [standalone]
        elif groups is not None and len(groups) == 1 and not getattr(
                layer, "_nc_shard_names", None):
            g_list = list(groups)
        else:
            return
        if not g_list or not _persistent_expansion_selected(prefix):
            return
        codes = getattr(layer, "codes", None)
        if codes is None:
            return
        device = codes.device
        dtype = torch.bfloat16
        try:
            weights = [_expand_group_dense(g, device, dtype) for g in g_list]
        except Exception as e:
            logger.warning(
                "hbar_codebook: persistent expansion declined for %s (%s); "
                "the coded path remains active.", prefix, e,
            )
            return
        if len(weights) == 1:
            layer._nc_persistent_dense = weights[0]
        else:
            # Fused layer: groups write disjoint column ranges; assemble one
            # dense buffer [total_out, in_f] from the group outputs.
            total_out = getattr(layer, "_nc_total_out", None)
            if total_out is None:
                total_out = sum(w.shape[0] for w in weights)
            in_f = weights[0].shape[1]
            merged = torch.empty(total_out, in_f, device=device, dtype=dtype)
            for g, w in zip(g_list, weights):
                c0 = g["col_starts"].item() if hasattr(g["col_starts"], "item") else g["col_starts"][0]
                merged[c0:c0 + w.shape[0], :] = w
            layer._nc_persistent_dense = merged
        logger.info(
            "hbar_codebook: persistent expansion active for %s "
            "(%.2f GiB dense)", prefix,
            layer._nc_persistent_dense.numel() * 2 / 2**30,
        )

    def _cache_custom_op_meta(self, layer: nn.Module) -> None:
        """Flatten launch groups once so the per-call cost stays host-side only."""
        groups = getattr(layer, "_nc_groups", None)
        standalone = getattr(layer, "_nc_standalone_group", None)
        if groups is not None:
            layer._nc_op_groups, layer._nc_op_meta = _flatten_groups(groups)
            layer._nc_op_dense = [
                getattr(layer, f"{n}_weight") for n, _, _ in layer._nc_dense_shards
            ]
            cols: list[int] = []
            for _, c0, c1 in layer._nc_dense_shards:
                cols.extend((c0, c1))
            layer._nc_op_dense_cols = cols
        elif standalone is not None:
            layer._nc_op_groups, layer._nc_op_meta = _flatten_groups([standalone])

        if standalone is not None:
            device = layer.codes.device
            basis = getattr(layer, "_basis_vectors", None)
            factor = getattr(layer, "_basis_factor", None)
            layer._nc_op_basis = (
                basis if basis is not None
                else torch.empty(0, device=device, dtype=torch.float32)
            )
            layer._nc_op_factor = (
                factor if factor is not None
                else torch.empty(0, device=device, dtype=torch.float32)
            )
            layer._nc_op_has_basis = 0 if basis is None else 1
            layer._nc_op_basis_is_dct = (
                0 if getattr(layer, "_basis_type", "dct") != "dct" else 1
            )

    def _build_standalone_group(self, layer: nn.Module) -> None:
        """Single-shard launch group for o_proj / down_proj (no copies)."""
        codes = layer.codes
        device = codes.device
        dense_idx = getattr(layer, "dense_block_indices", None)
        num_dense = dense_idx.shape[0] if dense_idx is not None else 0

        def i32(v: int) -> torch.Tensor:
            return torch.tensor([v], dtype=torch.int32, device=device)

        layer._nc_standalone_group = {
            "shards": [""],
            "num_shards": 1,
            "total_rows": codes.shape[0],
            "K": layer.codebooks.shape[2],
            "num_coded_blocks": codes.shape[1],
            "has_dense": num_dense > 0,
            "num_dense_blocks": num_dense,
            "row_offsets": i32(0),
            "row_ends": i32(codes.shape[0]),
            "blk_bases": i32(0),
            "dense_blk_bases": i32(0),
            "col_starts": i32(0),
            "col_ends": i32(codes.shape[0]),
            "codes": codes,
            "codebooks": layer.codebooks,
            "scales": layer.scales,
            "coded_block_indices": layer.coded_block_indices,
            "dense_values": getattr(layer, "dense_values", None),
            "dense_block_indices": dense_idx,
        }

    def _build_fused_groups(self, layer: nn.Module) -> None:
        """Group coded shards by (K, num_coded_blocks, has_dense, num_dense_blocks).

        Pre-concatenates per-group codes/codebooks/scales/indices and records
        per-shard column ranges in [0, total_out) derived from output_partition_sizes.
        """
        shards: list[str] = layer._nc_shard_names
        part_sizes: list[int] = getattr(layer, "_nc_output_partition_sizes", [])
        if not part_sizes or len(part_sizes) != len(shards):
            part_sizes = []
            for s in shards:
                if hasattr(layer, f"{s}_weight"):
                    part_sizes.append(getattr(layer, f"{s}_weight").shape[0])
                else:
                    part_sizes.append(getattr(layer, f"{s}_codes").shape[0])
            layer._nc_output_partition_sizes = part_sizes
            layer._nc_total_out = sum(part_sizes)

        # Prefix-sum column intervals for every shard in declaration order.
        col_ranges: dict[str, tuple[int, int]] = {}
        cursor = 0
        for s, sz in zip(shards, part_sizes):
            col_ranges[s] = (cursor, cursor + sz)
            cursor += sz

        dense_shards: list[tuple[str, int, int]] = []
        sig_order: list[tuple[int, int, bool, int]] = []
        sig_members: dict[tuple[int, int, bool, int], list[str]] = {}

        for s in shards:
            if hasattr(layer, f"{s}_weight"):
                c0, c1 = col_ranges[s]
                dense_shards.append((s, c0, c1))
                continue
            codes = getattr(layer, f"{s}_codes")
            codebooks = getattr(layer, f"{s}_codebooks")
            dense_idx = getattr(layer, f"{s}_dense_block_indices", None)
            num_coded = codes.shape[1]
            K = codebooks.shape[2]
            num_dense = dense_idx.shape[0] if dense_idx is not None else 0
            has_dense = num_dense > 0
            sig = (K, num_coded, has_dense, num_dense)
            if sig not in sig_members:
                sig_order.append(sig)
                sig_members[sig] = []
            sig_members[sig].append(s)

        groups: list[dict[str, Any]] = []
        for sig in sig_order:
            K, num_coded, has_dense, num_dense = sig
            members = sig_members[sig]
            device = getattr(layer, f"{members[0]}_codes").device

            row_offsets_list: list[int] = []
            row_ends_list: list[int] = []
            col_starts_list: list[int] = []
            col_ends_list: list[int] = []
            col_ranges_list: list[tuple[int, int]] = []
            blk_bases_list: list[int] = []
            dense_blk_bases_list: list[int] = []

            row_cursor = 0
            for idx, s in enumerate(members):
                c0, c1 = col_ranges[s]
                out_s = c1 - c0
                row_offsets_list.append(row_cursor)
                row_ends_list.append(row_cursor + out_s)
                col_starts_list.append(c0)
                col_ends_list.append(c1)
                col_ranges_list.append((c0, c1))
                blk_bases_list.append(idx * num_coded)
                dense_blk_bases_list.append(idx * num_dense)
                row_cursor += out_s

            if len(members) == 1:
                s0 = members[0]
                g_codes = getattr(layer, f"{s0}_codes")
                g_codebooks = getattr(layer, f"{s0}_codebooks")
                g_scales = getattr(layer, f"{s0}_scales")
                g_coded_idx = getattr(layer, f"{s0}_coded_block_indices")
                g_dense_vals = getattr(layer, f"{s0}_dense_values", None)
                g_dense_idx = getattr(layer, f"{s0}_dense_block_indices", None)
            else:
                g_codes = torch.cat(
                    [getattr(layer, f"{s}_codes") for s in members], dim=0
                ).contiguous()
                g_codebooks = torch.cat(
                    [getattr(layer, f"{s}_codebooks") for s in members], dim=0
                ).contiguous()
                g_scales = torch.cat(
                    [getattr(layer, f"{s}_scales") for s in members], dim=0
                ).contiguous()
                g_coded_idx = torch.cat(
                    [getattr(layer, f"{s}_coded_block_indices") for s in members], dim=0
                ).contiguous()
                if has_dense:
                    g_dense_vals = torch.cat(
                        [getattr(layer, f"{s}_dense_values") for s in members], dim=0
                    ).contiguous()
                    g_dense_idx = torch.cat(
                        [getattr(layer, f"{s}_dense_block_indices") for s in members],
                        dim=0,
                    ).contiguous()
                else:
                    g_dense_vals = None
                    g_dense_idx = None

                # Rebind per-shard params to views of the group tensors so the
                # concatenation does not keep a second copy resident.
                for i, s in enumerate(members):
                    r0, r1 = row_offsets_list[i], row_ends_list[i]
                    b0 = blk_bases_list[i]
                    getattr(layer, f"{s}_codes").data = g_codes[r0:r1]
                    getattr(layer, f"{s}_scales").data = g_scales[r0:r1]
                    getattr(layer, f"{s}_codebooks").data = (
                        g_codebooks[b0:b0 + num_coded]
                    )
                    getattr(layer, f"{s}_coded_block_indices").data = (
                        g_coded_idx[b0:b0 + num_coded]
                    )
                    if has_dense:
                        d0 = dense_blk_bases_list[i]
                        getattr(layer, f"{s}_dense_values").data = (
                            g_dense_vals[r0:r1]
                        )
                        getattr(layer, f"{s}_dense_block_indices").data = (
                            g_dense_idx[d0:d0 + num_dense]
                        )

            groups.append({
                "signature": sig,
                "shards": members,
                "num_shards": len(members),
                "total_rows": row_cursor,
                "K": K,
                "num_coded_blocks": num_coded,
                "has_dense": has_dense,
                "num_dense_blocks": num_dense,
                "col_ranges": col_ranges_list,
                "row_offsets": torch.tensor(
                    row_offsets_list, dtype=torch.int32, device=device
                ),
                "row_ends": torch.tensor(
                    row_ends_list, dtype=torch.int32, device=device
                ),
                "col_starts": torch.tensor(
                    col_starts_list, dtype=torch.int32, device=device
                ),
                "col_ends": torch.tensor(
                    col_ends_list, dtype=torch.int32, device=device
                ),
                "blk_bases": torch.tensor(
                    blk_bases_list, dtype=torch.int32, device=device
                ),
                "dense_blk_bases": torch.tensor(
                    dense_blk_bases_list, dtype=torch.int32, device=device
                ),
                "codes": g_codes,
                "codebooks": g_codebooks,
                "scales": g_scales,
                "coded_block_indices": g_coded_idx,
                "dense_values": g_dense_vals,
                "dense_block_indices": g_dense_idx,
            })

        layer._nc_dense_shards = dense_shards
        layer._nc_groups = groups
        layer._nc_col_ranges = col_ranges

    # ------------------------------------------------------------------
    # Forward (apply)
    # ------------------------------------------------------------------

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Dense fallback
        if hasattr(layer, "weight"):
            return torch.nn.functional.linear(x, layer.weight, bias)

        fused_name = getattr(layer, "prefix", "").split(".")[-1]
        if fused_name in _FUSED_PROJS:
            return self._apply_fused(layer, fused_name, x, bias)
        return self._apply_standalone(layer, x, bias)

    def _apply_standalone(
        self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        basis_vectors = getattr(layer, "_basis_vectors", None)
        basis_type = getattr(layer, "_basis_type", "dct") if basis_vectors is not None else None

        x2d = x.reshape(-1, x.shape[-1])
        batch = x2d.shape[0]
        on_cuda = (x2d.device.type == "cuda"
                   and not getattr(layer, "_force_pt_path", False))
        group = getattr(layer, "_nc_standalone_group", None)

        persistent = getattr(layer, "_nc_persistent_dense", None)
        if persistent is not None and on_cuda:
            try:
                out = torch.nn.functional.linear(x, persistent, bias)
                _note_path("persistent_dense", 1, batch)
                return out
            except Exception as e:
                logger.warning(
                    "hbar_codebook: persistent dense forward failed for %s "
                    "(%s); falling back to the coded path.",
                    getattr(layer, "prefix", "?"), e,
                )
                _note_path("persistent_dense_fallback", 1, batch)

        if on_cuda and group is not None:
            from .hbar_codebook_triton import apply_basis_q_batched
            if basis_vectors is not None:
                xt = apply_basis_q_batched(
                    x2d, basis_vectors, basis_type or "dct",
                    getattr(layer, "_basis_factor", None),
                ).to(x2d.dtype)
            else:
                xt = x2d

            if _ENABLE_CUSTOM_OP and hasattr(layer, "_nc_op_groups"):
                out = torch.empty(
                    batch, group["total_rows"], device=x2d.device,
                    dtype=torch.bfloat16,
                )
                nc_standalone_forward(
                    x2d, xt, out,
                    layer._nc_op_groups, layer._nc_op_meta,
                    layer._nc_op_basis, layer._nc_op_factor,
                    layer._nc_op_has_basis, layer._nc_op_basis_is_dct,
                    _GROUP_SIZE, _NC_OP_MAX_BATCH, _ENABLE_SPLIT_K,
                )
                out = out.reshape(*x.shape[:-1], -1)
                if bias is not None:
                    out = out + bias
                return out

            if batch <= _MAX_TRITON_BATCH and _ENABLE_SPLIT_K:
                try:
                    from .hbar_codebook_triton import (
                        hbar_codebook_group_gemv,
                    )
                    out = torch.empty(
                        batch, group["total_rows"], device=x2d.device,
                        dtype=torch.bfloat16,
                    )
                    hbar_codebook_group_gemv(
                        xt.contiguous(), group, out, group_size=_GROUP_SIZE,
                    )
                    out = out.reshape(*x.shape[:-1], -1)
                    if bias is not None:
                        out = out + bias
                    return out
                except Exception as e:
                    _warn_triton_fallback(e)
            if batch <= _MAX_TRITON_BATCH:
                try:
                    out = _triton_apply(layer, "", xt, None, None)
                    out = out.reshape(*x.shape[:-1], -1)
                    if bias is not None:
                        out = out + bias
                    return out
                except Exception as e:
                    _warn_triton_fallback(e)

        w = _reconstruct_weight(layer, "", basis_vectors, basis_type, x.dtype)
        return torch.nn.functional.linear(x, w, bias)

    def _apply_fused(
        self, layer: nn.Module, fused_name: str, x: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        shards = _FUSED_PROJS[fused_name]
        basis_vectors = getattr(layer, "_basis_vectors", None)
        basis_type = getattr(layer, "_basis_type", "dct") if basis_vectors is not None else None

        x2d = x.reshape(-1, x.shape[-1])
        batch = x2d.shape[0]
        on_cuda = (x2d.device.type == "cuda"
                   and not getattr(layer, "_force_pt_path", False))
        groups = getattr(layer, "_nc_groups", None)

        persistent = getattr(layer, "_nc_persistent_dense", None)
        if persistent is not None and on_cuda and basis_vectors is None:
            try:
                out = torch.nn.functional.linear(x, persistent, bias)
                _note_path("persistent_dense", len(getattr(layer, "_nc_groups", []) or [1]), batch)
                return out
            except Exception as e:
                logger.warning(
                    "hbar_codebook: persistent dense forward failed for %s "
                    "(%s); falling back to the coded path.",
                    getattr(layer, "prefix", "?"), e,
                )
                _note_path("persistent_dense_fallback", 1, batch)

        # Apply Q transform to x once — shared across sub-projections in this layer
        if basis_vectors is not None:
            factor = getattr(layer, "_basis_factor", None)
            if on_cuda:
                from .hbar_codebook_triton import apply_basis_q_batched
                x_transformed = apply_basis_q_batched(
                    x2d, basis_vectors, basis_type or "dct", factor
                ).to(x2d.dtype)
            else:
                x_transformed = _apply_basis_q(
                    x2d, basis_vectors, basis_type or "dct", factor
                ).to(x2d.dtype)
        else:
            x_transformed = x2d

        dense = [
            (getattr(layer, f"{n}_weight"), c0, c1)
            for n, c0, c1 in getattr(layer, "_nc_dense_shards", [])
        ]

        if (_ENABLE_CUSTOM_OP and _ENABLE_MERGED_LAUNCH and on_cuda
                and hasattr(layer, "_nc_op_groups")):
            out = torch.empty(
                batch, layer._nc_total_out, device=x2d.device,
                dtype=torch.bfloat16,
            )
            nc_fused_forward(
                x2d, x_transformed, out,
                layer._nc_op_groups, layer._nc_op_meta,
                layer._nc_op_dense, layer._nc_op_dense_cols,
                _GROUP_SIZE, _NC_OP_MAX_BATCH, _ENABLE_SPLIT_K,
            )
            out = out.reshape(*x.shape[:-1], out.shape[-1])
            if bias is not None:
                out = out + bias
            return out

        if on_cuda and groups is not None:
            if batch <= _MAX_TRITON_BATCH and _ENABLE_MERGED_LAUNCH:
                try:
                    from .hbar_codebook_triton import (
                        hbar_codebook_fused_forward,
                    )
                    out = hbar_codebook_fused_forward(
                        x2d, x_transformed, groups, dense,
                        layer._nc_total_out, _ENABLE_SPLIT_K,
                        group_size=_GROUP_SIZE,
                    )
                    out = out.reshape(*x.shape[:-1], out.shape[-1])
                    if bias is not None:
                        out = out + bias
                    return out
                except Exception as e:
                    _warn_triton_fallback(e)
            if batch <= _MAX_TRITON_BATCH:
                try:
                    parts = []
                    for shard in shards:
                        if hasattr(layer, f"{shard}_weight"):
                            parts.append(torch.nn.functional.linear(
                                x2d, getattr(layer, f"{shard}_weight")))
                        else:
                            parts.append(_triton_apply(
                                layer, f"{shard}_", x_transformed, None, None))
                    out = torch.cat(parts, dim=-1)
                    out = out.reshape(*x.shape[:-1], out.shape[-1])
                    if bias is not None:
                        out = out + bias
                    return out
                except Exception as e:
                    _warn_triton_fallback(e)

        parts = []
        for shard in shards:
            if hasattr(layer, f"{shard}_weight"):
                w = getattr(layer, f"{shard}_weight")
                parts.append(torch.nn.functional.linear(x2d, w))
            else:
                w = _reconstruct_weight(layer, f"{shard}_", None, None, x.dtype)
                parts.append(torch.nn.functional.linear(x_transformed, w))

        out = torch.cat(parts, dim=-1)
        out = out.reshape(*x.shape[:-1], out.shape[-1])
        if bias is not None:
            out = out + bias
        return out


# ---------------------------------------------------------------------------
# Triton kernel dispatch helper
# ---------------------------------------------------------------------------

def _triton_apply(
    layer: nn.Module,
    name_prefix: str,
    x2d: torch.Tensor,
    basis_vectors: torch.Tensor | None,
    basis_type: str | None,
) -> torch.Tensor:
    """Dispatch to hbar_codebook_triton.hbar_codebook_gemv."""
    from .hbar_codebook_triton import hbar_codebook_gemv

    codes = getattr(layer, f"{name_prefix}codes")
    codebooks = getattr(layer, f"{name_prefix}codebooks")
    scales = getattr(layer, f"{name_prefix}scales")
    coded_idx = getattr(layer, f"{name_prefix}coded_block_indices")
    dense_values = getattr(layer, f"{name_prefix}dense_values", None)
    dense_idx = getattr(layer, f"{name_prefix}dense_block_indices", None)

    return hbar_codebook_gemv(
        x2d,
        codes,
        codebooks,
        scales,
        coded_idx,
        dense_values,
        dense_idx,
        basis_vectors,
        basis_type or "identity",
        getattr(layer, "_basis_factor", None),
        group_size=_GROUP_SIZE,
    )


# ---------------------------------------------------------------------------
# Weight reconstruction helpers
# ---------------------------------------------------------------------------

def _reconstruct_weight(
    layer: nn.Module,
    name_prefix: str,
    basis_vectors: torch.Tensor | None,
    basis_type: str | None,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Reconstruct the full weight matrix from coded params."""
    return _reconstruct_from_tensors(
        getattr(layer, f"{name_prefix}codes"),
        getattr(layer, f"{name_prefix}codebooks"),
        getattr(layer, f"{name_prefix}scales"),
        getattr(layer, f"{name_prefix}coded_block_indices"),
        getattr(layer, f"{name_prefix}dense_values", None),
        getattr(layer, f"{name_prefix}dense_block_indices", None),
        basis_vectors,
        basis_type,
        getattr(layer, "_basis_factor", None),
        compute_dtype,
    )


def _reconstruct_from_tensors(
    codes: torch.Tensor,
    codebooks: torch.Tensor,
    scales: torch.Tensor,
    coded_indices: torch.Tensor,
    dense_values: torch.Tensor | None,
    dense_indices: torch.Tensor | None,
    basis_vectors: torch.Tensor | None,
    basis_type: str | None,
    basis_factor: torch.Tensor | None,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Tensor-only weight reconstruction.

    Kept free of host reads so it can run inside a captured region: the block
    scatter uses `index_copy_` instead of materialising Python index lists.
    """
    codes = codes.long()
    out_features, num_coded_blocks, num_tables = codes.shape
    block_width = codebooks.shape[3]
    block_idx = torch.arange(num_coded_blocks, device=codes.device)

    # Sum one table lookup per table. Each table's entry set is selected by its
    # own index, so a T-table codebook decodes to sum_t T_t[code_t].
    decoded = torch.zeros(out_features, num_coded_blocks, block_width,
                          dtype=torch.float32, device=codes.device)
    for t in range(num_tables):
        table_t = codebooks[block_idx, t]      # [num_coded, K, block_width]
        decoded += table_t[block_idx, codes[:, :, t]].float()
    # decoded: [out, num_coded, block_width]

    if dense_values is not None:
        total_blocks = coded_indices.shape[0] + dense_indices.shape[0]
        coefficients = torch.zeros(out_features, total_blocks, block_width,
                                   dtype=torch.float32, device=codes.device)
        coefficients.index_copy_(1, coded_indices.long(), decoded)
        coefficients[:, dense_indices.long()] = dense_values.float().reshape(
            out_features, -1, block_width
        )
        coefficients = coefficients.reshape(out_features, -1)
    else:
        coefficients = decoded.reshape(out_features, -1)

    # Apply Q^T on weight side (inverse transform) if basis is not identity
    if basis_vectors is not None:
        coefficients = _apply_basis_qt(
            basis_vectors, coefficients, basis_type or "dct", basis_factor,
        )

    return (coefficients * scales[:, None]).to(compute_dtype)


# ---------------------------------------------------------------------------
# Basis transform helpers (DCT-II + Householder)
# ---------------------------------------------------------------------------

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


def _compact_factor(vectors: torch.Tensor) -> torch.Tensor:
    """Factor the reflection chain once: H(v0)...H(vR-1) = I - V.T @ T @ V.

    Applying T as a single matmul replaces R sequential rank-one updates,
    which dominated 32B decode latency.
    """
    v = vectors.float()
    gram = v @ v.T
    inverse = torch.triu(gram, diagonal=1) + torch.diag(gram.diagonal() * 0.5)
    eye = torch.eye(len(v), device=v.device, dtype=v.dtype)
    return torch.linalg.solve_triangular(inverse, eye, upper=True)


def _apply_basis_q(
    x: torch.Tensor,
    vectors: torch.Tensor,
    basis_type: str,
    factor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Q = H(vR-1)...H(v0) @ DCT (or identity) to rows of x."""
    y = _dct(x) if basis_type == "dct" else x.float()
    v = vectors.float()
    t = factor.float() if factor is not None else _compact_factor(vectors)
    return y - ((y @ v.T) @ t) @ v


def _apply_basis_qt(
    vectors: torch.Tensor,
    weight_rows: torch.Tensor,
    basis_type: str,
    factor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Q^T (inverse transform) to rows of weight_rows."""
    v = vectors.float()
    t = factor.float() if factor is not None else _compact_factor(vectors)
    y = weight_rows.float()
    y = y - ((y @ v.T) @ t.T) @ v
    return _idct(y) if basis_type == "dct" else y


# ---------------------------------------------------------------------------
# Custom operators: keep the batch dispatch at execution time
# ---------------------------------------------------------------------------
#
# vLLM drops every Dynamo guard (compilation/wrapper.py sets
# `skip_all_guards_unsafe` unless `evaluate_guards` is on), so a Python branch
# on a symbolic shape resolves once during tracing and is never revisited.
# `if batch <= _MAX_TRITON_BATCH` therefore has to live inside an opaque op,
# where it is evaluated against the real tensor at run time.

_GROUP_TENSOR_ORDER = (
    "codes", "codebooks", "scales", "coded_block_indices",
    "dense_values", "dense_block_indices",
    "row_offsets", "blk_bases", "dense_blk_bases", "col_starts",
)
_GROUP_STRIDE = len(_GROUP_TENSOR_ORDER)


def _flatten_groups(
    groups: list[dict[str, Any]],
) -> tuple[list[torch.Tensor], list[int]]:
    """Pack group tensors plus their integer layout into flat lists.

    Integer spans are baked here (build time) so the op never needs a host read
    from a device tensor — that would be illegal inside a captured region.
    """
    flat: list[torch.Tensor] = []
    meta: list[int] = []
    for g in groups:
        for key in _GROUP_TENSOR_ORDER:
            t = g.get(key)
            if t is None:
                t = g["scales"] if key == "dense_values" else g["coded_block_indices"]
            flat.append(t)
        n = g["num_shards"]
        meta.append(n)
        meta.append(1 if g["has_dense"] else 0)
        ids = g["coded_block_indices"]
        meta.append(int(torch.equal(
            ids,
            torch.arange(ids.numel(), device=ids.device, dtype=ids.dtype),
        )))
        # Per-shard identity, which is what the fused decode GEMM needs. The
        # group-wide flag above is the wrong predicate: a multi-shard group
        # concatenates each shard's indices, so three shards of arange(640)
        # give [0..639, 0..639, 0..639] and never equal arange(1920) — every
        # multi-shard group would be denied the fused path even when each of
        # its shards is perfectly identity-mapped.
        per = g["num_coded_blocks"]
        meta.append(int(all(
            torch.equal(ids[i * per:(i + 1) * per],
                        torch.arange(per, device=ids.device, dtype=ids.dtype))
            for i in range(n)
        )))
        for key in ("row_offsets", "row_ends", "blk_bases",
                    "dense_blk_bases", "col_starts", "col_ends"):
            meta.extend(int(v) for v in g[key].tolist())
    return flat, meta


def _parse_group(
    flat: list[torch.Tensor], meta: list[int], pos: int, flat_base: int
) -> tuple[dict[str, Any], tuple[list[int], ...], int]:
    """Rebuild one group dict plus its integer spans from the flat encoding."""
    n = meta[pos]
    pos += 1
    has_dense = bool(meta[pos])
    pos += 1
    contiguous = bool(meta[pos])
    pos += 1
    shard_contiguous = bool(meta[pos])
    pos += 1
    spans = []
    for _ in range(6):
        spans.append(meta[pos:pos + n])
        pos += n
    g = {key: flat[flat_base + j] for j, key in enumerate(_GROUP_TENSOR_ORDER)}
    g["shards"] = [""] * n
    g["num_shards"] = n
    g["has_dense"] = has_dense
    g["contiguous"] = contiguous
    g["shard_contiguous"] = shard_contiguous
    g["total_rows"] = g["codes"].shape[0]
    g["num_coded_blocks"] = g["codes"].shape[1]
    g["K"] = g["codebooks"].shape[2]
    g["num_dense_blocks"] = (
        g["dense_block_indices"].shape[0] if has_dense else 0
    )
    return g, tuple(spans), pos


def _decode_groups(
    flat: list[torch.Tensor], meta: list[int]
) -> list[tuple[dict[str, Any], tuple[list[int], ...]]]:
    out = []
    pos = 0
    for i in range(len(flat) // _GROUP_STRIDE):
        g, spans, pos = _parse_group(flat, meta, pos, i * _GROUP_STRIDE)
        out.append((g, spans))
    return out


def _gather_group_columns(
    out: torch.Tensor, group: dict[str, Any], col_starts: list[int],
    col_ends: list[int],
) -> torch.Tensor:
    """Gather a group's scattered column ranges back into declaration order."""
    if len(col_starts) == 1:
        return out[:, col_starts[0]:col_ends[0]]
    return torch.cat(
        [out[:, c0:c1] for c0, c1 in zip(col_starts, col_ends)], dim=-1
    )


def _nc_fused_forward_impl(
    x2d: torch.Tensor,
    x_t: torch.Tensor,
    out: torch.Tensor,
    group_tensors: list[torch.Tensor],
    group_meta: list[int],
    dense_weights: list[torch.Tensor],
    dense_cols: list[int],
    group_size: int,
    max_batch: int,
    enable_split: bool,
) -> None:
    from .hbar_codebook_triton import (
        hbar_codebook_group_gemv,
    )

    batch = x2d.size(0)
    groups = _decode_groups(group_tensors, group_meta)

    if batch <= max_batch:
        _note_path("gemv", len(groups), batch)
        xt = x_t.contiguous()
        for g, _ in groups:
            hbar_codebook_group_gemv(
                xt, g, out, None if enable_split else 1, group_size=group_size,
            )
        for j, w in enumerate(dense_weights):
            c0, c1 = dense_cols[2 * j], dense_cols[2 * j + 1]
            torch.mm(x2d, w.t(), out=out[:, c0:c1])
        return

    # Prefill: rebuild each shard's dense weight, then a plain GEMM per shard.
    # Path accounting happens per shard inside `_nc_prefill_fused` (a group can
    # mix fused and expanded shards, e.g. in_proj_qkvz).
    _prefill_fused(x2d, x_t, out, group_tensors, group_meta,
                   dense_weights, dense_cols)


def _nc_prefill_fused(
    x2d: torch.Tensor,
    x_t: torch.Tensor,
    out: torch.Tensor,
    group_tensors: list[torch.Tensor],
    group_meta: list[int],
    dense_weights: list[torch.Tensor],
    dense_cols: list[int],
) -> None:
    from .hbar_codebook_triton import (
        hbar_codebook_expand_weight,
        hbar_codebook_fused_decode_gemm,
    )

    fused_ok = x2d.dtype == torch.bfloat16 and x2d.device.type == "cuda"
    batch = x2d.size(0)
    block_width = 8
    for g, (row_off, row_end, blk, dense_blk, col_start, col_end) in _decode_groups(
        group_tensors, group_meta
    ):
        codes = g["codes"]
        books = g["codebooks"]
        scales = g["scales"]
        cidx = g["coded_block_indices"]
        dv = g["dense_values"] if g["has_dense"] else None
        didx = g["dense_block_indices"] if g["has_dense"] else None
        num_coded = g["num_coded_blocks"]
        num_dense = g["num_dense_blocks"]
        block_width = books.shape[3]
        # The fused kernel needs identity block indices (BK consecutive blocks
        # must be consecutive input columns), no retained dense blocks, and a
        # batch within the bandwidth-bound window (prefill must never fuse).
        base_fuse = (
            fused_ok
            and _ENABLE_FUSED_DECODE_GEMM
            and g["shard_contiguous"]
            and not g["has_dense"]
            and batch <= _FUSED_DECODE_MAX_BATCH
        )
        if _ENABLE_FUSED_DECODE_GEMM and not base_fuse:
            if not fused_ok:
                _note_fused_decode_fallback("dtype-or-device")
            elif not g["shard_contiguous"]:
                _note_fused_decode_fallback("non-identity-block-indices")
            elif g["has_dense"]:
                _note_fused_decode_fallback("dense-blocks-retained")
            else:
                _note_fused_decode_fallback("batch-above-ceiling")
        for k in range(g["num_shards"]):
            r0, r1 = row_off[k], row_end[k]
            b0 = blk[k]
            d0 = dense_blk[k]
            shard_codes = codes[r0:r1]
            shard_books = books[b0:b0 + num_coded]
            shard_cidx = cidx[b0:b0 + num_coded]
            shard_dv = dv[r0:r1] if dv is not None else None
            shard_didx = didx[d0:d0 + num_dense] if didx is not None else None
            # Geometry eligibility is per shard: a fused layer can mix
            # eligible and ineligible shards (e.g. in_proj_qkv 10240 rows
            # fuses while in_proj_z 6144 rows expands).
            can_fuse = (
                base_fuse
                and r1 - r0 >= _FUSED_DECODE_MIN_ROWS_PER_BLOCK * num_coded
            )
            if base_fuse and not can_fuse:
                _note_fused_decode_fallback("rows-per-block-below-16")
            if can_fuse and shard_dv is None:
                _note_path("fused_decode", 1, batch)
                hbar_codebook_fused_decode_gemm(
                    x_t,
                    {
                        "codes": shard_codes,
                        "codebooks": shard_books,
                        "scales": scales[r0:r1],
                    },
                    out,
                    col_start[k],
                    bm=64,
                    bn=_fused_decode_bn(r1 - r0),
                    # Gather loads depend on the codes load and cannot be
                    # software-pipelined; stages=2 only burns SMEM and
                    # occupancy. Calibrated optimum is 1 (§15, and the
                    # fused-tile probe's num_stages=1 default).
                    num_stages=1,
                )
                continue
            _note_path("expand+gemm", 1, batch)
            if fused_ok:
                w = torch.empty(
                    r1 - r0, (num_coded + num_dense) * block_width,
                    device=x2d.device, dtype=x2d.dtype,
                )
                hbar_codebook_expand_weight(
                    shard_codes, shard_books, scales[r0:r1], shard_cidx,
                    shard_dv, shard_didx, w,
                    contiguous=g["contiguous"],
                )
            else:
                w = _reconstruct_from_tensors(
                    shard_codes, shard_books, scales[r0:r1], shard_cidx,
                    shard_dv, shard_didx, None, None, None, x2d.dtype,
                )
            # `mm(..., out=slice)` writes the column slice in place. The
            # `copy_(F.linear(...))` form it replaces paid for a full
            # `[batch, rows]` temporary plus a copy of it — two extra passes
            # over the result on top of the GEMM. Verified bitwise identical
            # to the old form, including non-contiguous slices
            # (tools/hbar_codebook/research/verify_prefill_mm_out.py).
            torch.mm(x_t, w.t(), out=out[:, col_start[k]:col_end[k]])
    for j, w in enumerate(dense_weights):
        c0, c1 = dense_cols[2 * j], dense_cols[2 * j + 1]
        torch.mm(x2d, w.t(), out=out[:, c0:c1])


_PREFILL_COMPILED = None


def _prefill_fused(
    x2d: torch.Tensor,
    x_t: torch.Tensor,
    out: torch.Tensor,
    group_tensors: list[torch.Tensor],
    group_meta: list[int],
    dense_weights: list[torch.Tensor],
    dense_cols: list[int],
) -> None:
    """Run the prefill reconstruction on a fused graph.

    Inside the custom op Inductor cannot fuse the reconstruction, which tripled
    TTFT. Compiling just this branch restores the fusion; during CUDA graph
    capture the plain eager body is used instead.
    """
    global _PREFILL_COMPILED
    _nc_prefill_fused(
        x2d, x_t, out, group_tensors, group_meta, dense_weights, dense_cols
    )


def _nc_fused_forward_fake(
    x2d: torch.Tensor,
    x_t: torch.Tensor,
    out: torch.Tensor,
    group_tensors: list[torch.Tensor],
    group_meta: list[int],
    dense_weights: list[torch.Tensor],
    dense_cols: list[int],
    group_size: int,
    max_batch: int,
    enable_split: bool,
) -> None:
    assert out.dim() == 2, f"expected a 2-D output buffer, got {out.shape}"
    assert out.dtype == torch.bfloat16, f"expected bf16 output, got {out.dtype}"
    return None


def _nc_standalone_forward_impl(
    x2d: torch.Tensor,
    x_t: torch.Tensor,
    out: torch.Tensor,
    group_tensors: list[torch.Tensor],
    group_meta: list[int],
    basis_vectors: torch.Tensor,
    basis_factor: torch.Tensor,
    has_basis: int,
    basis_is_dct: int,
    group_size: int,
    max_batch: int,
    use_group_gemv: bool,
) -> None:
    from .hbar_codebook_triton import (
        hbar_codebook_gemv,
        hbar_codebook_group_gemv,
    )

    g, _ = _decode_groups(group_tensors, group_meta)[0]
    batch = x2d.size(0)

    if batch <= max_batch:
        _note_path("gemv", 1, batch)
        xt = x_t.contiguous()
        if use_group_gemv:
            hbar_codebook_group_gemv(xt, g, out, group_size=group_size)
        else:
            out.copy_(hbar_codebook_gemv(
                xt, g["codes"], g["codebooks"], g["scales"],
                g["coded_block_indices"], g["dense_values"],
                g["dense_block_indices"], None, "identity", None,
                group_size=group_size,
            ))
        return

    # Prefill. The fused path expands through `_nc_expand_kernel`; do the same
    # here — ncu-free profiling showed the Python reconstruction chain
    # (`index_copy_` + arange/index/select) costing 22.7 ms per prefill across
    # the standalone projections, versus 4.38 TB/s for the expand kernel.
    # The expand kernel does not apply a basis transform, so fall back when one
    # is present.
    if not has_basis and x2d.dtype == torch.bfloat16 and x2d.device.type == "cuda":
        from .hbar_codebook_triton import (
            hbar_codebook_expand_weight,
            hbar_codebook_fused_decode_gemm,
        )

        # Same batch-and-geometry dispatch as the fused-layer path, for
        # standalone coded projections (down_proj etc.). None of nc05's
        # standalone shards pass the rows/nc rule, but a future checkpoint
        # could carry one that does.
        if (
            _ENABLE_FUSED_DECODE_GEMM
            and batch <= _FUSED_DECODE_MAX_BATCH
            and g["shard_contiguous"]
            and not g["has_dense"]
            and g["total_rows"]
            >= _FUSED_DECODE_MIN_ROWS_PER_BLOCK * g["num_coded_blocks"]
        ):
            _note_path("fused_decode", 1, batch)
            hbar_codebook_fused_decode_gemm(
                x2d,
                {
                    "codes": g["codes"],
                    "codebooks": g["codebooks"],
                    "scales": g["scales"],
                },
                out,
                0,
                bm=64,
                bn=_fused_decode_bn(g["total_rows"]),
                num_stages=1,  # see the fused-layer call site above
            )
            return

        _note_path("expand+gemm", 1, batch)
        bw = g["codebooks"].shape[3]
        w = torch.empty(
            g["total_rows"],
            (g["num_coded_blocks"] + g["num_dense_blocks"]) * bw,
            device=x2d.device,
            dtype=x2d.dtype,
        )
        hbar_codebook_expand_weight(
            g["codes"], g["codebooks"], g["scales"], g["coded_block_indices"],
            g["dense_values"] if g["has_dense"] else None,
            g["dense_block_indices"] if g["has_dense"] else None,
            w, contiguous=g["contiguous"],
        )
        # Same in-place form as the fused prefill path: `copy_(F.linear(...))`
        # buys a full temporary plus a copy of it, `mm(out=...)` writes `out`
        # directly. Verified bitwise identical.
        torch.mm(x2d, w.t(), out=out)
        return

    _note_path("reconstruct_fallback")
    w = _reconstruct_from_tensors(
        g["codes"], g["codebooks"], g["scales"], g["coded_block_indices"],
        g["dense_values"] if g["has_dense"] else None,
        g["dense_block_indices"] if g["has_dense"] else None,
        basis_vectors if has_basis else None,
        "dct" if basis_is_dct else "identity",
        basis_factor if has_basis else None,
        x2d.dtype,
    )
    torch.mm(x2d, w.t(), out=out)


def _nc_standalone_forward_fake(
    x2d: torch.Tensor,
    x_t: torch.Tensor,
    out: torch.Tensor,
    group_tensors: list[torch.Tensor],
    group_meta: list[int],
    basis_vectors: torch.Tensor,
    basis_factor: torch.Tensor,
    has_basis: int,
    basis_is_dct: int,
    group_size: int,
    max_batch: int,
    use_group_gemv: bool,
) -> None:
    assert out.dim() == 2, f"expected a 2-D output buffer, got {out.shape}"
    assert out.dtype == torch.bfloat16, f"expected bf16 output, got {out.dtype}"
    return None


direct_register_custom_op(
    op_name="hbar_codebook_fused",
    op_func=_nc_fused_forward_impl,
    mutates_args=["out"],
    fake_impl=_nc_fused_forward_fake,
)
direct_register_custom_op(
    op_name="hbar_codebook_standalone",
    op_func=_nc_standalone_forward_impl,
    mutates_args=["out"],
    fake_impl=_nc_standalone_forward_fake,
)


def _eager_bypass(op_name: str, op_func):
    """Dispatch only while tracing; eager calls go straight to `op_func`.

    Local copy of `vllm.utils.torch_utils.eager_bypass_custom_op`, which is not
    present in every deployed vLLM build.
    """
    op = getattr(torch.ops.vllm, op_name)

    def wrapper(*args, **kwargs):
        if torch.compiler.is_compiling():
            return op(*args, **kwargs)
        return op_func(*args, **kwargs)

    return wrapper


nc_fused_forward = _eager_bypass(
    "hbar_codebook_fused", _nc_fused_forward_impl
)
nc_standalone_forward = _eager_bypass(
    "hbar_codebook_standalone", _nc_standalone_forward_impl
)

