"""Triton kernel for native codebook quantization (Stage 2).

Fuses per-block codebook lookup + additive decode + dot product into a
single GEMV kernel. Optionally prepends input-side DCT + Householder
basis transform (for 32B models) before the GEMV.

Design notes (task 3.1 research):
- Codebook layout: [num_blocks, 2, K, 8] — 2 tables per block, K entries, 8-wide
- Codes layout:    [out_features, num_blocks, 2] uint8
- Scales layout:   [out_features] bf16
- One program-instance handles one output row (GEMV decode mode).
- For prefill (large batch), we fall back to the PyTorch path in apply()
  and invoke kernel row-by-row via the GEMV path.
- Basis transform Q: DCT-II followed by R Householder reflections applied
  to the input vector once before the GEMV.

"""

import math
import os

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Helper: next power of 2
# ---------------------------------------------------------------------------

def _next_pow2(x: int) -> int:
    return 1 if x == 0 else 2 ** math.ceil(math.log2(max(x, 1)))


# Runtime gather micro-tuning switches (lookup-optimization program, exp. 17).
# VLLM_HBAR_CODEBOOK_GEMV_CACHE_MOD semantics: unset -> auto (threshold heuristic below);
# "" (set empty) -> force baseline (no modifier); ".ca"/".cg" -> forced.
# VLLM_HBAR_CODEBOOK_GEMV_GROUP_SIZE > 1 is only valid for checkpoints whose grouped
# rows share codes (plan-B shared-codeword format); on per-row-code
# checkpoints it silently corrupts output, so it stays an explicit opt-in.
_GEMV_CACHE_MOD = os.environ.get("VLLM_HBAR_CODEBOOK_GEMV_CACHE_MOD")
if _GEMV_CACHE_MOD is not None and _GEMV_CACHE_MOD not in ("", ".ca", ".cg"):
    raise ValueError(
        f"VLLM_HBAR_CODEBOOK_GEMV_CACHE_MOD must be one of '', '.ca', '.cg', "
        f"got {_GEMV_CACHE_MOD!r}")
_GEMV_BLOCK_BLOCKS = int(os.environ.get("VLLM_HBAR_CODEBOOK_GEMV_BLOCK_BLOCKS", "0"))
_GEMV_BLOCK_W = int(os.environ.get("VLLM_HBAR_CODEBOOK_GEMV_BLOCK_W", "0"))
_GEMV_GROUP_SIZE = int(os.environ.get("VLLM_HBAR_CODEBOOK_GEMV_GROUP_SIZE", "0"))

# Experiment-17 gate outcome: on the down_proj geometry (17.8 MiB table,
# far beyond L1) .cg on the codebook gather is worth +2-3% by skipping L1
# caching that cannot hit; on <=5 MiB tables it is neutral. Cache policy
# never changes values (bit-identical), so the auto default resolves by
# table size; the env switch or launcher kwarg (incl. explicit "") overrides.
_CG_TABLE_BYTES = 8 * 1024 * 1024


def _resolve_cache_mod(cache_mod: str | None,
                       codebooks: torch.Tensor) -> str:
    if cache_mod is None:
        cache_mod = _GEMV_CACHE_MOD
    if cache_mod is None:
        table_bytes = codebooks.numel() * codebooks.element_size()
        cache_mod = ".cg" if table_bytes > _CG_TABLE_BYTES else ""
    if cache_mod not in ("", ".ca", ".cg"):
        raise ValueError(f"cache_mod must be one of '', '.ca', '.cg', "
                         f"got {cache_mod!r}")
    return cache_mod


# Per-device placeholders for the optional dense-block pointers.
_EMPTY_BF16: dict = {}
_EMPTY_I32: dict = {}


# ---------------------------------------------------------------------------
# Kernel: fused codebook GEMV (decode-side)
# ---------------------------------------------------------------------------

@triton.jit
def _nc_gemv_kernel(
    # input (already basis-transformed if applicable)
    x_ptr,          # [in_features] bf16
    # coded params
    codes_ptr,      # [out_features, num_coded_blocks, 2] uint8
    codebooks_ptr,  # [num_coded_blocks, 2, K, 8] bf16
    scales_ptr,     # [out_features] bf16
    # coded block indices into the full in_features space
    coded_idx_ptr,  # [num_coded_blocks] int32
    # output
    out_ptr,        # [out_features] bf16
    # dense values (optional — pointer can be null sentinel via has_dense)
    dense_ptr,      # [out_features, num_dense * 8] bf16
    dense_idx_ptr,  # [num_dense_blocks] int32
    # shapes
    in_features: tl.constexpr,
    out_features: tl.constexpr,
    num_coded_blocks: tl.constexpr,
    num_coded_blocks_p2: tl.constexpr,
    K: tl.constexpr,
    num_dense_blocks: tl.constexpr,
    has_dense: tl.constexpr,
    NUM_TABLES: tl.constexpr,
    BLOCK_BLOCKS: tl.constexpr,
    BLOCK_W: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    CACHE_MOD: tl.constexpr = "",
):
    """One program per group of GROUP_SIZE output rows (broadcast)."""
    row0 = tl.program_id(0) * GROUP_SIZE
    b = tl.program_id(1)
    x_ptr = x_ptr + b * in_features
    out_ptr = out_ptr + b * out_features
    lane = tl.arange(0, BLOCK_W)  # [BLOCK_W]

    # Per-lane accumulator, reduced to a scalar once after the loops.
    acc = tl.zeros([BLOCK_BLOCKS, BLOCK_W], dtype=tl.float32)

    # -- Coded blocks --
    # Process in tiles of BLOCK_BLOCKS coded blocks
    for blk_start in range(0, num_coded_blocks, BLOCK_BLOCKS):
        blk_offs = blk_start + tl.arange(0, BLOCK_BLOCKS)
        blk_mask = blk_offs < num_coded_blocks

        # Load codebook entries: codebooks[blk, t, code, BLOCK_W-wide]
        code_base = (codes_ptr + row0 * num_coded_blocks * NUM_TABLES
                     + blk_offs * NUM_TABLES)
        book = codebooks_ptr + blk_offs[:, None] * NUM_TABLES * K * BLOCK_W
        w = tl.zeros([BLOCK_BLOCKS, BLOCK_W], dtype=tl.float32)
        for t in tl.static_range(NUM_TABLES):
            code_t = tl.load(code_base + t, mask=blk_mask, other=0).to(tl.int32)
            w += tl.load(
                book + t * K * BLOCK_W + code_t[:, None] * BLOCK_W + lane[None, :],
                mask=blk_mask[:, None], other=0.0, cache_modifier=CACHE_MOD,
            ).to(tl.float32)

        # Load input slices for each coded block
        # coded_idx[blk] gives the block column index in the full input
        blk_col = tl.load(coded_idx_ptr + blk_offs, mask=blk_mask, other=0).to(tl.int32)
        # input column offset = blk_col * BLOCK_W
        x_ptrs = x_ptr + blk_col[:, None] * BLOCK_W + lane[None, :]  # [BLOCK_BLOCKS, BLOCK_W]
        x_slice = tl.load(x_ptrs, mask=blk_mask[:, None], other=0.0).to(tl.float32)

        acc = acc + w * x_slice

    # Reduce [BLOCK_BLOCKS, BLOCK_W] -> scalar once, after all tiles.
    dot = tl.sum(tl.sum(acc, axis=1), axis=0)

    # -- Dense blocks (optional, shared by the group) --
    if has_dense:
        for d in range(0, num_dense_blocks):
            dense_col = tl.load(dense_idx_ptr + d).to(tl.int32)
            dw = tl.load(
                dense_ptr + row0 * num_dense_blocks * BLOCK_W + d * BLOCK_W + lane
            ).to(tl.float32)
            xi = tl.load(x_ptr + dense_col * BLOCK_W + lane).to(tl.float32)
            dot = dot + tl.sum(dw * xi, axis=0)

    # Broadcast the shared dot to GROUP_SIZE rows, applying per-row scale.
    for i in tl.static_range(GROUP_SIZE):
        row = row0 + i
        scale = tl.load(scales_ptr + row).to(tl.float32)
        tl.store(out_ptr + row, (dot * scale).to(tl.bfloat16))


# ---------------------------------------------------------------------------
# v3: grouped launch + block-dim split-K with deterministic two-step reduction
# ---------------------------------------------------------------------------

_MAX_SPLIT = 8
_SPLIT_BLOCKS_PER_SEGMENT = 400


def pick_split(num_coded_blocks: int, batch: int) -> int:
    """SPLIT = clamp(blocks // 400, 1, 8), rounded down to a power of two.

    Forced to 1 when batch > 1: the grid already carries the batch dimension.
    """
    if batch > 1:
        return 1
    split = max(1, min(_MAX_SPLIT, num_coded_blocks // _SPLIT_BLOCKS_PER_SEGMENT))
    while split & (split - 1):
        split -= 1
    return split


@triton.jit
def _nc_shard_of(row, row_offsets_ptr, NUM_SHARDS: tl.constexpr):
    shard = row * 0
    for i in tl.static_range(1, NUM_SHARDS):
        shard += (row >= tl.load(row_offsets_ptr + i)).to(tl.int32)
    return shard


@triton.jit
def _nc_group_kernel(
    x_ptr,           # [batch, in_features] bf16
    codes_ptr,       # [total_rows, num_coded_blocks, 2] uint8
    codebooks_ptr,   # [NUM_SHARDS * num_coded_blocks, 2, K, 8] bf16
    scales_ptr,      # [total_rows] bf16
    coded_idx_ptr,   # [NUM_SHARDS * num_coded_blocks] int32
    dense_ptr,       # [total_rows, num_dense_blocks * 8] bf16
    dense_idx_ptr,   # [NUM_SHARDS * num_dense_blocks] int32
    row_offsets_ptr,  # [NUM_SHARDS] int32, first group row of each shard
    blk_bases_ptr,   # [NUM_SHARDS] int32, first coded block of each shard
    dense_bases_ptr,  # [NUM_SHARDS] int32, first dense block of each shard
    col_starts_ptr,  # [NUM_SHARDS] int32, first output column of each shard
    bias_ptr,        # [total_out] or dummy
    out_ptr,         # [batch, total_out] bf16
    scratch_ptr,     # [SPLIT, batch, total_rows] fp32 (SPLIT > 1 only)
    in_features: tl.constexpr,
    total_rows: tl.constexpr,
    total_out: tl.constexpr,
    num_coded_blocks: tl.constexpr,
    K: tl.constexpr,
    num_dense_blocks: tl.constexpr,
    NUM_SHARDS: tl.constexpr,
    NUM_TABLES: tl.constexpr,
    SPLIT: tl.constexpr,
    HAS_DENSE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_BLOCKS: tl.constexpr,
    BLOCK_W: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    CACHE_MOD: tl.constexpr = "",
):
    """One program per (group of GROUP_SIZE rows, batch row, split segment)."""
    row0 = tl.program_id(0) * GROUP_SIZE
    b = tl.program_id(1)
    sp = tl.program_id(2)
    nb = tl.num_programs(1)
    shard = _nc_shard_of(row0, row_offsets_ptr, NUM_SHARDS)
    blk_base = tl.load(blk_bases_ptr + shard)
    x_row = x_ptr + b * in_features
    lane = tl.arange(0, BLOCK_W)

    chunk = (num_coded_blocks + SPLIT - 1) // SPLIT
    start = sp * chunk
    stop = tl.minimum(start + chunk, num_coded_blocks)

    acc = tl.zeros([BLOCK_BLOCKS, BLOCK_W], dtype=tl.float32)
    for blk_start in range(start, stop, BLOCK_BLOCKS):
        blk_offs = blk_start + tl.arange(0, BLOCK_BLOCKS)
        blk_mask = blk_offs < stop
        code_base = (codes_ptr + row0.to(tl.int64) * num_coded_blocks * NUM_TABLES
                     + blk_offs * NUM_TABLES)
        book = codebooks_ptr + (blk_base + blk_offs)[:, None] * NUM_TABLES * K * BLOCK_W
        w_sum = tl.zeros([BLOCK_BLOCKS, BLOCK_W], dtype=tl.float32)
        for t in tl.static_range(NUM_TABLES):
            code_t = tl.load(code_base + t, mask=blk_mask, other=0).to(tl.int32)
            w_sum += tl.load(
                book + t * K * BLOCK_W + code_t[:, None] * BLOCK_W + lane[None, :],
                mask=blk_mask[:, None], other=0.0, cache_modifier=CACHE_MOD,
            ).to(tl.float32)
        blk_col = tl.load(
            coded_idx_ptr + blk_base + blk_offs, mask=blk_mask, other=0
        ).to(tl.int32)
        xs = tl.load(
            x_row + blk_col[:, None] * BLOCK_W + lane[None, :],
            mask=blk_mask[:, None], other=0.0,
        ).to(tl.float32)
        acc = acc + w_sum * xs

    dot = tl.sum(tl.sum(acc, axis=1), axis=0)

    if SPLIT == 1:
        if HAS_DENSE:
            dense_base = tl.load(dense_bases_ptr + shard)
            for d in range(0, num_dense_blocks):
                dcol = tl.load(dense_idx_ptr + dense_base + d).to(tl.int32)
                dw = tl.load(
                    dense_ptr + row0.to(tl.int64) * num_dense_blocks * BLOCK_W
                    + d * BLOCK_W + lane
                ).to(tl.float32)
                xi = tl.load(x_row + dcol * BLOCK_W + lane).to(tl.float32)
                dot = dot + tl.sum(dw * xi, axis=0)
        # Broadcast the shared dot to GROUP_SIZE rows with per-row scale/col.
        for i in tl.static_range(GROUP_SIZE):
            row = row0 + i
            res = dot * tl.load(scales_ptr + row).to(tl.float32)
            col = tl.load(col_starts_ptr + shard) + (row - tl.load(row_offsets_ptr + shard))
            if HAS_BIAS:
                res = res + tl.load(bias_ptr + col).to(tl.float32)
            tl.store(out_ptr + b * total_out + col, res.to(tl.bfloat16))
    else:
        tl.store(scratch_ptr + (sp * nb + b) * total_rows + row0, dot)


@triton.jit
def _nc_reduce_kernel(
    x_ptr,
    dense_ptr,
    dense_idx_ptr,
    scales_ptr,
    row_offsets_ptr,
    dense_bases_ptr,
    col_starts_ptr,
    bias_ptr,
    out_ptr,
    scratch_ptr,
    in_features: tl.constexpr,
    total_rows: tl.constexpr,
    total_out: tl.constexpr,
    num_dense_blocks: tl.constexpr,
    NUM_SHARDS: tl.constexpr,
    SPLIT: tl.constexpr,
    HAS_DENSE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Sum splits in fixed order, add retained dense blocks once, scale, store."""
    row = tl.program_id(0)
    b = tl.program_id(1)
    nb = tl.num_programs(1)
    shard = _nc_shard_of(row, row_offsets_ptr, NUM_SHARDS)
    lane = tl.arange(0, BLOCK_W)

    dot = tl.load(scratch_ptr + b * total_rows + row)
    for sp in tl.static_range(1, SPLIT):
        dot = dot + tl.load(scratch_ptr + (sp * nb + b) * total_rows + row)

    if HAS_DENSE:
        x_row = x_ptr + b * in_features
        dense_base = tl.load(dense_bases_ptr + shard)
        for d in range(0, num_dense_blocks):
            dcol = tl.load(dense_idx_ptr + dense_base + d).to(tl.int32)
            dw = tl.load(
                dense_ptr + row.to(tl.int64) * num_dense_blocks * BLOCK_W
                + d * BLOCK_W + lane
            ).to(tl.float32)
            xi = tl.load(x_row + dcol * BLOCK_W + lane).to(tl.float32)
            dot = dot + tl.sum(dw * xi, axis=0)

    res = dot * tl.load(scales_ptr + row).to(tl.float32)
    col = tl.load(col_starts_ptr + shard) + (row - tl.load(row_offsets_ptr + shard))
    if HAS_BIAS:
        res = res + tl.load(bias_ptr + col).to(tl.float32)
    tl.store(out_ptr + b * total_out + col, res.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# Householder + DCT basis transform on input (batch of vectors)
# ---------------------------------------------------------------------------

def _dct_torch(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal DCT-II along last dimension."""
    n = x.shape[-1]
    x = x.float()
    angle = torch.arange(n, dtype=x.dtype, device=x.device) * (math.pi / (2 * n))
    spectrum = torch.fft.rfft(torch.cat((x, x.flip(-1)), dim=-1), dim=-1)[..., :n]
    result = (spectrum * torch.polar(torch.ones_like(angle), -angle)).real
    scale = torch.full_like(angle, math.sqrt(2 / n) / 2)
    scale[0] = 1 / (2 * math.sqrt(n))
    return result * scale


def apply_basis_q_batched(
    x: torch.Tensor,
    vectors: torch.Tensor,
    basis_type: str = "dct",
    factor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply Q = H(vR-1)...H(v0) @ DCT to each row of x.

    Uses the compact form I - V.T @ T @ V, which turns R sequential
    rank-one updates into three matmuls.

    Args:
        x: [batch, in_features] or [in_features]
        vectors: [R, in_features] Householder reflection vectors (bf16 or fp32)
        basis_type: "dct" or "identity"
        factor: precomputed T from the layer; derived from `vectors` if absent

    Returns tensor of same shape as x in float32.
    """
    squeeze = x.ndim == 1
    if squeeze:
        x = x.unsqueeze(0)

    y = _dct_torch(x) if basis_type == "dct" else x.float()
    v = vectors.float()
    if factor is None:
        gram = v @ v.T
        inverse = torch.triu(gram, diagonal=1) + torch.diag(gram.diagonal() * 0.5)
        eye = torch.eye(len(v), device=v.device, dtype=v.dtype)
        factor = torch.linalg.solve_triangular(inverse, eye, upper=True)
    else:
        factor = factor.float()

    y = y - ((y @ v.T) @ factor) @ v

    return y.squeeze(0) if squeeze else y


# ---------------------------------------------------------------------------
# Public entry: fused codebook GEMV using Triton kernel
# ---------------------------------------------------------------------------

def hbar_codebook_gemv(
    x: torch.Tensor,                     # [batch, in_features] bf16
    codes: torch.Tensor,                 # [out, num_coded_blocks, 2] uint8
    codebooks: torch.Tensor,             # [num_coded_blocks, 2, K, 8] bf16
    scales: torch.Tensor,                # [out] bf16
    coded_block_indices: torch.Tensor,   # [num_coded_blocks] int32
    dense_values: torch.Tensor | None,   # [out, num_dense*8] bf16
    dense_block_indices: torch.Tensor | None,  # [num_dense] int32
    basis_vectors: torch.Tensor | None,  # [R, in_features] bf16
    basis_type: str = "dct",
    basis_factor: torch.Tensor | None = None,  # precomputed T for the reflection chain
    group_size: int | None = None,             # rows sharing one codeword gather
    cache_mod: str | None = None,      # "", ".ca", ".cg" on the codebook gather
    block_blocks: int | None = None,   # coded-block tile; None = heuristic
) -> torch.Tensor:
    """Fused native codebook GEMV.

    Prefill-sized batches are served by the reconstruction path upstream; this
    kernel is used for decode, where it avoids materialising the dense weight.
    Returns [batch, out_features] bf16.

    `group_size`/`cache_mod`/`block_blocks` default to the VLLM_HBAR_CODEBOOK_GEMV_*
    switches (themselves defaulting to baseline behavior); explicit arguments
    take precedence so probes can sweep without mutating the environment.
    """
    assert x.ndim == 2, "x must be [batch, in_features]"
    batch, in_features = x.shape
    out_features = codes.shape[0]
    num_coded_blocks = codes.shape[1]
    K = codebooks.shape[2]
    block_width = codebooks.shape[3]
    num_dense = dense_block_indices.shape[0] if dense_block_indices is not None else 0
    has_dense = num_dense > 0

    if group_size is None:
        group_size = _GEMV_GROUP_SIZE or 1
    cache_mod = _resolve_cache_mod(cache_mod, codebooks)
    if _GEMV_BLOCK_W and _GEMV_BLOCK_W != block_width:
        raise ValueError(
            f"VLLM_HBAR_CODEBOOK_GEMV_BLOCK_W={_GEMV_BLOCK_W} but the codebook entry "
            f"width is {block_width}; BLOCK_W is fixed by the checkpoint")

    # Apply basis transform to x once for all output rows
    if basis_vectors is not None:
        x_t = apply_basis_q_batched(
            x, basis_vectors, basis_type, basis_factor
        ).to(torch.bfloat16)
    else:
        x_t = x
    if not x_t.is_contiguous():
        x_t = x_t.contiguous()

    output = torch.empty(batch, out_features, device=x.device, dtype=torch.bfloat16)

    # Flatten dense ptrs to avoid None in kernel
    if has_dense:
        dense_ptr_arg = dense_values
        dense_idx_arg = dense_block_indices
    else:
        # Cached dummies; the kernel only touches them under `has_dense`.
        dense_ptr_arg = _EMPTY_BF16.get(x.device)
        dense_idx_arg = _EMPTY_I32.get(x.device)
        if dense_ptr_arg is None:
            dense_ptr_arg = torch.empty(0, device=x.device, dtype=torch.bfloat16)
            dense_idx_arg = torch.empty(0, device=x.device, dtype=torch.int32)
            _EMPTY_BF16[x.device] = dense_ptr_arg
            _EMPTY_I32[x.device] = dense_idx_arg

    num_coded_blocks_p2 = _next_pow2(num_coded_blocks)

    # Fixed schedule: no autotuner dispatch on the decode hot path.
    if block_blocks is None:
        block_blocks = _GEMV_BLOCK_BLOCKS or (
            64 if num_coded_blocks >= 64 else 32)
    num_groups = out_features // group_size
    grid = (num_groups, batch)
    _nc_gemv_kernel[grid](
        x_t,
        codes,
        codebooks,
        scales,
        coded_block_indices,
        output,
        dense_ptr_arg,
        dense_idx_arg,
        in_features,
        out_features,
        num_coded_blocks,
        num_coded_blocks_p2,
        K,
        num_dense,
        has_dense,
        NUM_TABLES=codebooks.shape[1],
        BLOCK_BLOCKS=block_blocks,
        BLOCK_W=block_width,
        GROUP_SIZE=group_size,
        CACHE_MOD=cache_mod,
        num_warps=4,
        num_stages=2,
    )

    return output


_EMPTY_F32: dict = {}


def _placeholders(device):
    bf = _EMPTY_BF16.get(device)
    i32 = _EMPTY_I32.get(device)
    f32 = _EMPTY_F32.get(device)
    if bf is None or i32 is None or f32 is None:
        bf = torch.empty(1, device=device, dtype=torch.bfloat16)
        i32 = torch.empty(1, device=device, dtype=torch.int32)
        f32 = torch.empty(1, device=device, dtype=torch.float32)
        _EMPTY_BF16[device] = bf
        _EMPTY_I32[device] = i32
        _EMPTY_F32[device] = f32
    return bf, i32, f32


def hbar_codebook_group_gemv(
    x: torch.Tensor,
    group: dict,
    out: torch.Tensor,
    split: int | None = None,
    group_size: int | None = None,
    cache_mod: str | None = None,
    block_blocks: int | None = None,
) -> None:
    """Fused GEMV for one launch group; writes its columns of `out` in place.

    Args:
        x: `[batch, in_features]` basis-transformed activations, contiguous.
        group: launch group built by `_build_fused_groups`.
        out: `[batch, total_out]` bf16 buffer shared by all groups of the layer.
        split: block-dim segments; derived from `pick_split` when None.
        group_size/cache_mod/block_blocks: like `hbar_codebook_gemv`;
            None resolves to the VLLM_HBAR_CODEBOOK_GEMV_* switches (baseline defaults).
    """
    batch, in_features = x.shape
    total_rows = group['total_rows']
    num_coded = group['num_coded_blocks']
    num_dense = group['num_dense_blocks']
    has_dense = group['has_dense']
    block_width = group['codebooks'].shape[3]
    if group_size is None:
        group_size = _GEMV_GROUP_SIZE or 1
    cache_mod = _resolve_cache_mod(cache_mod, group['codebooks'])
    if _GEMV_BLOCK_W and _GEMV_BLOCK_W != block_width:
        raise ValueError(
            f"VLLM_HBAR_CODEBOOK_GEMV_BLOCK_W={_GEMV_BLOCK_W} but the codebook entry "
            f"width is {block_width}; BLOCK_W is fixed by the checkpoint")
    if group_size > 1:
        split = 1  # group-broadcast reduces the grid; disable split-K
    elif batch > 1:
        split = 1
    elif split is None:
        split = pick_split(num_coded, batch)
    ph_bf, ph_i32, ph_f32 = _placeholders(x.device)
    dense_vals = group['dense_values'] if has_dense else ph_bf
    dense_idx = group['dense_block_indices'] if has_dense else ph_i32
    if split > 1:
        scratch = torch.empty(
            split, batch, total_rows, device=x.device, dtype=torch.float32
        )
    else:
        scratch = ph_f32
    chunk = -(-num_coded // split)
    if block_blocks is None:
        block_blocks = _GEMV_BLOCK_BLOCKS or (64 if chunk >= 64 else 32)
    total_out = out.shape[1]

    _nc_group_kernel[(total_rows // group_size, batch, split)](
        x,
        group['codes'],
        group['codebooks'],
        group['scales'],
        group['coded_block_indices'],
        dense_vals,
        dense_idx,
        group['row_offsets'],
        group['blk_bases'],
        group['dense_blk_bases'],
        group['col_starts'],
        ph_bf,
        out,
        scratch,
        in_features=in_features,
        total_rows=total_rows,
        total_out=total_out,
        num_coded_blocks=num_coded,
        K=group['K'],
        num_dense_blocks=num_dense,
        NUM_SHARDS=group['num_shards'],
        NUM_TABLES=group['codebooks'].shape[1],
        SPLIT=split,
        HAS_DENSE=has_dense,
        HAS_BIAS=False,
        BLOCK_BLOCKS=block_blocks,
        BLOCK_W=block_width,
        GROUP_SIZE=group_size,
        CACHE_MOD=cache_mod,
        num_warps=4,
        num_stages=2,
    )
    if split > 1:
        _nc_reduce_kernel[(total_rows, batch)](
            x,
            dense_vals,
            dense_idx,
            group['scales'],
            group['row_offsets'],
            group['dense_blk_bases'],
            group['col_starts'],
            ph_bf,
            out,
            scratch,
            in_features=in_features,
            total_rows=total_rows,
            total_out=total_out,
            num_dense_blocks=num_dense,
            NUM_SHARDS=group['num_shards'],
            SPLIT=split,
            HAS_DENSE=has_dense,
            HAS_BIAS=False,
            BLOCK_W=block_width,
            num_warps=1,
        )


def hbar_codebook_fused_forward(
    x2d: torch.Tensor,
    x_t: torch.Tensor,
    groups: list,
    dense_shards: list,
    total_out: int,
    enable_split: bool = True,
    group_size: int = 1,
) -> torch.Tensor:
    """Run all launch groups and dense shards of one fused layer.

    Args:
        x2d: raw activations, used by the retained dense sub-projections.
        x_t: basis-transformed activations, used by the coded groups.
        groups: launch groups from `_build_fused_groups`.
        dense_shards: `(weight, col_start, col_end)` per dense sub-projection.
        total_out: width of the fused output.
        enable_split: allow block-dim split-K on batch 1.

    Returns:
        `[batch, total_out]` bf16, written column-range by column-range.
    """
    batch = x2d.shape[0]
    out = torch.empty(batch, total_out, device=x2d.device, dtype=torch.bfloat16)
    xt = x_t.contiguous()
    for g in groups:
        hbar_codebook_group_gemv(xt, g, out, None if enable_split else 1,
                                   group_size=group_size)
    for w, c0, c1 in dense_shards:
        if batch == 1:
            torch.mm(x2d, w.t(), out=out[:, c0:c1])
        else:
            out[:, c0:c1].copy_(torch.nn.functional.linear(x2d, w))
    return out


@triton.jit
def _nc_expand_kernel(
    codes_ptr, books_ptr, scales_ptr, cidx_ptr, out_ptr,
    num_pairs, num_coded, K,
    TOTAL_BLOCKS: tl.constexpr,
    BLOCK_W: tl.constexpr,
    NUM_TABLES: tl.constexpr,
    CONTIG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_pairs
    row = offs // num_coded
    blk = offs - row * num_coded
    w_offs = tl.arange(0, BLOCK_W)

    acc = tl.zeros((BLOCK, BLOCK_W), dtype=tl.float32)
    for t in tl.static_range(NUM_TABLES):
        code = tl.load(
            codes_ptr + (row * num_coded + blk) * NUM_TABLES + t,
            mask=mask, other=0,
        ).to(tl.int32)
        base = books_ptr + ((blk * NUM_TABLES + t) * K + code) * BLOCK_W
        acc += tl.load(
            base[:, None] + w_offs[None, :], mask=mask[:, None], other=0.0
        ).to(tl.float32)

    scale = tl.load(scales_ptr + row, mask=mask, other=0.0)
    res = (acc * scale[:, None]).to(tl.bfloat16)

    if CONTIG:
        dst_blk = blk
    else:
        dst_blk = tl.load(cidx_ptr + blk, mask=mask, other=0).to(tl.int32)
    dst = out_ptr + row * (TOTAL_BLOCKS * BLOCK_W) + dst_blk * BLOCK_W
    tl.store(dst[:, None] + w_offs[None, :], res, mask=mask[:, None])


def hbar_codebook_expand_weight(
    codes: torch.Tensor,
    codebooks: torch.Tensor,
    scales: torch.Tensor,
    coded_block_indices: torch.Tensor,
    dense_values: torch.Tensor | None,
    dense_block_indices: torch.Tensor | None,
    out: torch.Tensor,
    contiguous: bool = False,
    block: int = 64,
) -> torch.Tensor:
    """Expand coded blocks straight into a bf16 weight buffer.

    The reconstruction path materialises an `out x blocks x 8` float32
    intermediate, which is what made it ~10x slower than the fused pointwise
    code Inductor generated. Writing the finished bf16 tile per (row, block)
    pair avoids that buffer entirely.
    """
    rows, num_coded, num_tables = codes.shape
    K = codebooks.shape[2]
    block_width = codebooks.shape[3]
    total_blocks = out.shape[1] // block_width
    num_pairs = rows * num_coded
    grid = (triton.cdiv(num_pairs, block),)
    _nc_expand_kernel[grid](
        codes, codebooks, scales, coded_block_indices, out,
        num_pairs, num_coded, K,
        TOTAL_BLOCKS=total_blocks,
        BLOCK_W=block_width,
        NUM_TABLES=num_tables,
        CONTIG=contiguous,
        BLOCK=block,
        num_warps=4,
        num_stages=2,
    )
    if dense_values is not None:
        out.view(rows, total_blocks, block_width)[
            :, dense_block_indices.long()
        ] = dense_values.view(rows, -1, block_width)
    return out


@triton.jit
def _nc_fused_decode_gemm_kernel(
    x_ptr,              # [batch, in_features] bf16
    codes_ptr,          # [rows, nc, NUM_TABLES] uint8
    codebooks_ptr,      # [nc, NUM_TABLES, K, BLOCK_W] bf16
    scales_ptr,         # [rows] bf16
    out_ptr,            # [batch, total_out] bf16
    col_base,           # first output column of this shard
    rows,               # output rows in this shard
    batch,
    total_out,
    in_features,
    nc,
    K: tl.constexpr,
    NUM_TABLES: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Decode a codebook tile in place and multiply it, skipping the expand.

    `coded_block_indices` must be the identity, so BK consecutive blocks are
    BK*BLOCK_W consecutive input columns. Requires fp32 accumulation because
    the decoded tile is bf16 and the K dim is only BK*BLOCK_W.

    Args:
        col_base: first output column this shard writes.
        rows: output rows owned by this shard (codes/scales already sliced).
    """
    m0 = tl.program_id(0) * BM
    n0 = tl.program_id(1) * BN
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mask_m = rm < batch
    mask_n = rn < rows
    rw = tl.arange(0, BLOCK_W)

    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for b0 in range(0, nc, BK):
        rb = b0 + tl.arange(0, BK)
        mask_b = rb < nc
        mask_nb = mask_n[:, None] & mask_b[None, :]
        code_off = rn[:, None] * (nc * NUM_TABLES) + rb[None, :] * NUM_TABLES

        w = tl.zeros([BN, BK, BLOCK_W], dtype=tl.float32)
        for t in tl.static_range(NUM_TABLES):
            c = tl.load(codes_ptr + code_off + t, mask=mask_nb, other=0)
            base = codebooks_ptr + (
                (rb[None, :] * NUM_TABLES + t) * K + c.to(tl.int32)
            ) * BLOCK_W
            w += tl.load(
                base[:, :, None] + rw[None, None, :],
                mask=mask_nb[:, :, None], other=0.0,
            ).to(tl.float32)

        sc = tl.load(scales_ptr + rn, mask=mask_n, other=0.0).to(tl.float32)
        wt = tl.reshape(w * sc[:, None, None], (BN, BK * BLOCK_W))
        wt = wt.to(tl.bfloat16)

        ktot: tl.constexpr = BK * BLOCK_W
        rk = b0 * BLOCK_W + tl.arange(0, ktot)
        xt = tl.load(
            x_ptr + rm[:, None] * in_features + rk[None, :],
            mask=mask_m[:, None] & (rk[None, :] < in_features), other=0.0,
        )
        acc = tl.dot(xt, tl.trans(wt), acc)

    rcol = col_base + rn
    tl.store(out_ptr + rm[:, None] * total_out + rcol[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


def hbar_codebook_fused_decode_gemm(
    x: torch.Tensor,
    shard: dict,
    out: torch.Tensor,
    col_base: int,
    bm: int = 64,
    bn: int = 64,
    bk: int = 8,
    num_warps: int = 4,
    num_stages: int = 2,
) -> None:
    """Write one shard of `out` straight from its codebook, no expanded weight.

    Equivalent to `F.linear(x, hbar_codebook_expand_weight(...))` but never
    materialises the `[rows, in_features]` bf16 tile in HBM.

    Args:
        x: `[batch, in_features]` bf16 activations (identity basis).
        shard: dict with `codes`, `codebooks`, `scales` already sliced to this
            shard's rows and blocks.
        out: `[batch, total_out]` bf16 destination.
        col_base: first output column the shard owns.
    """
    codes = shard["codes"]
    codebooks = shard["codebooks"]
    rows, nc, num_tables = codes.shape
    K = codebooks.shape[2]
    block_width = codebooks.shape[3]
    batch, in_features = x.shape
    grid = (triton.cdiv(batch, bm), triton.cdiv(rows, bn))
    _nc_fused_decode_gemm_kernel[grid](
        x, codes, codebooks, shard["scales"], out,
        col_base, rows, batch, out.shape[1], in_features, nc,
        K=K, NUM_TABLES=num_tables, BLOCK_W=block_width,
        BM=bm, BN=bn, BK=bk,
        num_warps=num_warps, num_stages=num_stages,
    )
