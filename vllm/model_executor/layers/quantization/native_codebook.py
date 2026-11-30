# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Native codebook quantization for Qwen3 models.

Supports dual-table additive 8-wide block codebook quantization with optional
DCT+Householder orthogonal basis transforms on input activations (32B).

Stage 1: Pure PyTorch reference path.
Stage 2: Triton/CUDA fused kernels (future).
"""

import math
from typing import Any

import torch
import torch.nn as nn

from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.utils import set_weight_attrs


_BASIS_REFLECTIONS = 64
_TRITON_FALLBACK_WARNED = False


def _warn_triton_fallback(exc: Exception) -> None:
    global _TRITON_FALLBACK_WARNED
    if not _TRITON_FALLBACK_WARNED:
        _TRITON_FALLBACK_WARNED = True
        import warnings

        warnings.warn(
            f"native_codebook Triton path failed, falling back to PyTorch: {exc!r}",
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
}

# Maps sub-projection names to their HF checkpoint names
_HF_PROJ_NAME: dict[str, str] = {
    "q": "q_proj", "k": "k_proj", "v": "v_proj",
    "gate": "gate_proj", "up": "up_proj",
    "o": "o_proj", "down": "down_proj",
}

_CODED_SUFFIXES = (
    ".codes", ".codebooks", ".scales",
    ".coded_block_indices", ".dense_values", ".dense_block_indices",
    ".basis_vectors",
)


class NativeCodebookConfig(QuantizationConfig):
    """Config for native_codebook quantization."""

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
            f"NativeCodebookConfig(block_width={self.block_width}, "
            f"num_tables={self.num_tables}, version={self.version})"
        )

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "native_codebook"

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
    def from_config(cls, config: dict[str, Any]) -> "NativeCodebookConfig":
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
            return NativeCodebookLinearMethod(self)
        return None

    @staticmethod
    def get_checkpoint_weight_mapper():
        from vllm.model_executor.models.utils import WeightsMapper

        # Remap per-sub-projection keys from HF checkpoint into fused layer params.
        # e.g. self_attn.q_proj.codes -> self_attn.qkv_proj.q_codes
        substr_map: dict[str, str | None] = {}

        for shard in ("q", "k", "v"):
            hf = f"self_attn.{shard}_proj."
            vllm = f"self_attn.qkv_proj.{shard}_"
            substr_map[hf] = vllm

        for shard in ("gate", "up"):
            hf = f"mlp.{shard}_proj."
            vllm = f"mlp.gate_up_proj.{shard}_"
            substr_map[hf] = vllm

        # Remap basis vectors stored separately into the first fused layer
        # for each group: native_codebook_basis.{group} -> {scope}.{layer}.basis_vectors
        substr_map["native_codebook_basis.qkv"] = "self_attn.qkv_proj.basis_vectors"
        substr_map["native_codebook_basis.o"] = "self_attn.o_proj.basis_vectors"
        substr_map["native_codebook_basis.gate_up"] = "mlp.gate_up_proj.basis_vectors"
        substr_map["native_codebook_basis.down"] = "mlp.down_proj.basis_vectors"

        return WeightsMapper(orig_to_new_substr=substr_map)


class NativeCodebookLinearMethod(QuantizeMethodBase):
    """Linear method for native codebook quantization.

    Handles both standalone projections (o_proj, down_proj) and fused projections
    (qkv_proj, gate_up_proj). Dense projections fall back to plain weight tensors.
    """

    def __init__(self, quant_config: NativeCodebookConfig):
        self.quant_config = quant_config

    def _layer_proj_meta(self, layer_prefix: str) -> tuple[str | None, dict]:
        """Extract layer_idx and proj_name from a layer prefix, return meta."""
        # prefix format: model.layers.{i}.{scope}.{proj_name}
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

        # Always register per-shard params, even when every shard is dense, so
        # checkpoint keys like q_proj.weight -> qkv_proj.q_weight resolve.
        for i, (shard, proj_meta) in enumerate(shard_meta_list):
            mode = proj_meta.get("mode", "dense")
            out_shard = output_partition_sizes[i] if i < len(output_partition_sizes) else 0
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
        wl = extra_weight_attrs.get("weight_loader", _default_copy_loader)

        def _param(data: torch.Tensor) -> nn.Parameter:
            p = nn.Parameter(data, requires_grad=False)
            # Set weight_loader so AutoWeightsLoader can call p.weight_loader(p, t)
            p.weight_loader = wl  # type: ignore[attr-defined]
            return p

        codes = _param(torch.empty(out_rows, num_coded, 2, dtype=torch.uint8))
        codebooks = _param(torch.empty(num_coded, 2, K, 8, dtype=params_dtype))
        scales = _param(torch.empty(out_rows, dtype=params_dtype))
        coded_idx = _param(torch.empty(num_coded, dtype=torch.int32))

        layer.register_parameter(f"{name_prefix}codes", codes)
        layer.register_parameter(f"{name_prefix}codebooks", codebooks)
        layer.register_parameter(f"{name_prefix}scales", scales)
        layer.register_parameter(f"{name_prefix}coded_block_indices", coded_idx)

        if num_dense > 0:
            dense_vals = _param(torch.empty(out_rows, num_dense * 8, dtype=params_dtype))
            dense_idx = _param(torch.empty(num_dense, dtype=torch.int32))
            layer.register_parameter(f"{name_prefix}dense_values", dense_vals)
            layer.register_parameter(f"{name_prefix}dense_block_indices", dense_idx)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Move basis_vectors (loaded via weight_loader) into a buffer."""
        if hasattr(layer, "basis_vectors"):
            bv = layer.basis_vectors
            del layer.basis_vectors
            # re-register as a buffer so it doesn't require grad
            layer.register_buffer("_basis_vectors", bv.data
                                  if isinstance(bv, nn.Parameter) else bv)
            layer._nc_has_basis = True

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

        # Use Triton kernel for decode (batch <= 16); PyTorch reference for prefill
        x2d = x.reshape(-1, x.shape[-1])
        batch = x2d.shape[0]
        use_triton = (batch <= 16
                      and x2d.device.type == "cuda"
                      and not getattr(layer, "_force_pt_path", False))

        if use_triton:
            try:
                out = _triton_apply(layer, "", x2d, basis_vectors, basis_type)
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
        use_triton = (batch <= 16
                      and x2d.device.type == "cuda"
                      and not getattr(layer, "_force_pt_path", False))

        # Apply Q transform to x once — shared across sub-projections in this layer
        if basis_vectors is not None:
            if use_triton:
                from .native_codebook_triton import apply_basis_q_batched
                x_transformed = apply_basis_q_batched(
                    x2d, basis_vectors, basis_type or "dct"
                ).to(x2d.dtype)
            else:
                x_transformed = _apply_basis_q(x2d, basis_vectors, basis_type or "dct").to(x2d.dtype)
        else:
            x_transformed = x2d

        parts = []
        for shard in shards:
            if hasattr(layer, f"{shard}_weight"):
                w = getattr(layer, f"{shard}_weight")
                parts.append(torch.nn.functional.linear(x2d, w))
            else:
                if use_triton:
                    try:
                        out_shard = _triton_apply(layer, f"{shard}_", x_transformed,
                                                  None, None)  # basis already applied
                        parts.append(out_shard)
                        continue
                    except Exception as e:
                        _warn_triton_fallback(e)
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
    """Dispatch to native_codebook_triton.native_codebook_gemv."""
    from .native_codebook_triton import native_codebook_gemv

    codes = getattr(layer, f"{name_prefix}codes")
    codebooks = getattr(layer, f"{name_prefix}codebooks")
    scales = getattr(layer, f"{name_prefix}scales")
    coded_idx = getattr(layer, f"{name_prefix}coded_block_indices")
    dense_values = getattr(layer, f"{name_prefix}dense_values", None)
    dense_idx = getattr(layer, f"{name_prefix}dense_block_indices", None)

    return native_codebook_gemv(
        x2d,
        codes,
        codebooks,
        scales,
        coded_idx,
        dense_values,
        dense_idx,
        basis_vectors,
        basis_type or "identity",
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
    codes = getattr(layer, f"{name_prefix}codes").long()
    codebooks = getattr(layer, f"{name_prefix}codebooks")
    scales = getattr(layer, f"{name_prefix}scales").float()

    out_features, num_coded_blocks, _ = codes.shape
    block_idx = torch.arange(num_coded_blocks, device=codes.device)

    t0 = codebooks[block_idx, 0]  # [num_coded, K, 8]
    t1 = codebooks[block_idx, 1]
    decoded = t0[block_idx, codes[:, :, 0]].float() + t1[block_idx, codes[:, :, 1]].float()
    # decoded: [out, num_coded, 8]

    dense_vals_param = getattr(layer, f"{name_prefix}dense_values", None)
    if dense_vals_param is not None:
        coded_indices = getattr(layer, f"{name_prefix}coded_block_indices").tolist()
        dense_indices = getattr(layer, f"{name_prefix}dense_block_indices").tolist()
        total_blocks = len(coded_indices) + len(dense_indices)
        in_dim = total_blocks * 8
        coefficients = torch.zeros(out_features, in_dim, dtype=torch.float32,
                                   device=codes.device)
        for i, blk_idx in enumerate(coded_indices):
            coefficients[:, blk_idx * 8:(blk_idx + 1) * 8] = decoded[:, i, :]
        dv = dense_vals_param.float()
        for i, blk_idx in enumerate(dense_indices):
            coefficients[:, blk_idx * 8:(blk_idx + 1) * 8] = dv[:, i * 8:(i + 1) * 8]
    else:
        coefficients = decoded.reshape(out_features, -1)

    # Apply Q^T on weight side (inverse transform) if basis is not identity
    if basis_vectors is not None:
        coefficients = _apply_basis_qt(basis_vectors, coefficients, basis_type or "dct")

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


def _householder_sequence(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply H(v0)...H(vR-1) to rows of x (each row is a vector)."""
    y = x.float()
    norms_sq = (v * v).sum(dim=-1)  # [R]
    for i in range(len(v)):
        row = v[i].float()
        y = y - (2 * (y @ row) / norms_sq[i]).unsqueeze(-1) * row
    return y


def _householder_sequence_T(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply H(vR-1)...H(v0) to rows of x (transpose = reverse order)."""
    y = x.float()
    norms_sq = (v * v).sum(dim=-1)
    for i in range(len(v) - 1, -1, -1):
        row = v[i].float()
        y = y - (2 * (y @ row) / norms_sq[i]).unsqueeze(-1) * row
    return y


def _apply_basis_q(x: torch.Tensor, vectors: torch.Tensor, basis_type: str) -> torch.Tensor:
    """Apply Q to activation x: Q = H(vR-1)...H(v0) @ DCT (or identity)."""
    y = _dct(x) if basis_type == "dct" else x.float()
    return _householder_sequence(vectors, y)


def _apply_basis_qt(
    vectors: torch.Tensor, weight_rows: torch.Tensor, basis_type: str
) -> torch.Tensor:
    """Apply Q^T to weight rows (inverse transform)."""
    y = _householder_sequence_T(vectors, weight_rows)
    return _idct(y) if basis_type == "dct" else y
