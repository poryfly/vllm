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

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Helper: next power of 2
# ---------------------------------------------------------------------------

def _next_pow2(x: int) -> int:
    return 1 if x == 0 else 2 ** math.ceil(math.log2(max(x, 1)))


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
    BLOCK_BLOCKS: tl.constexpr,
):
    """One program per output row."""
    row = tl.program_id(0)
    b = tl.program_id(1)
    x_ptr = x_ptr + b * in_features
    out_ptr = out_ptr + b * out_features
    lane = tl.arange(0, 8)  # [8]

    # Per-lane accumulator, reduced to a scalar once after the loops.
    acc = tl.zeros([BLOCK_BLOCKS, 8], dtype=tl.float32)

    # -- Coded blocks --
    # Process in tiles of BLOCK_BLOCKS coded blocks
    for blk_start in range(0, num_coded_blocks, BLOCK_BLOCKS):
        blk_offs = blk_start + tl.arange(0, BLOCK_BLOCKS)
        blk_mask = blk_offs < num_coded_blocks

        # Load code indices for this row: codes[row, blk_offs, 0/1] -> uint8
        code0 = tl.load(
            codes_ptr + row * num_coded_blocks * 2 + blk_offs * 2 + 0,
            mask=blk_mask, other=0,
        ).to(tl.int32)  # [BLOCK_BLOCKS]
        code1 = tl.load(
            codes_ptr + row * num_coded_blocks * 2 + blk_offs * 2 + 1,
            mask=blk_mask, other=0,
        ).to(tl.int32)  # [BLOCK_BLOCKS]

        # Load codebook entries: codebooks[blk, t, code, 8-wide]
        # Pointer arithmetic: codebooks_ptr + blk*2*K*8 + t*K*8 + code*8 + lane
        book0_ptrs = (
            codebooks_ptr
            + blk_offs[:, None] * 2 * K * 8   # [BLOCK_BLOCKS, 1]
            + 0 * K * 8                        # table 0
            + code0[:, None] * 8               # [BLOCK_BLOCKS, 1]
            + lane[None, :]                    # [1, 8]
        )  # [BLOCK_BLOCKS, 8]
        book1_ptrs = (
            codebooks_ptr
            + blk_offs[:, None] * 2 * K * 8
            + 1 * K * 8                        # table 1
            + code1[:, None] * 8
            + lane[None, :]
        )  # [BLOCK_BLOCKS, 8]

        w0 = tl.load(book0_ptrs, mask=blk_mask[:, None], other=0.0).to(tl.float32)
        w1 = tl.load(book1_ptrs, mask=blk_mask[:, None], other=0.0).to(tl.float32)
        w = w0 + w1  # [BLOCK_BLOCKS, 8] decoded weight block

        # Load input slices for each coded block
        # coded_idx[blk] gives the block column index in the full input
        blk_col = tl.load(coded_idx_ptr + blk_offs, mask=blk_mask, other=0).to(tl.int32)
        # input column offset = blk_col * 8
        x_ptrs = x_ptr + blk_col[:, None] * 8 + lane[None, :]  # [BLOCK_BLOCKS, 8]
        x_slice = tl.load(x_ptrs, mask=blk_mask[:, None], other=0.0).to(tl.float32)

        acc = acc + w * x_slice

    # Reduce [BLOCK_BLOCKS, 8] -> scalar once, after all tiles.
    dot = tl.sum(tl.sum(acc, axis=1), axis=0)

    # -- Dense blocks (optional) --
    if has_dense:
        for d in range(0, num_dense_blocks):
            dense_col = tl.load(dense_idx_ptr + d).to(tl.int32)
            dw = tl.load(
                dense_ptr + row * num_dense_blocks * 8 + d * 8 + lane
            ).to(tl.float32)
            xi = tl.load(x_ptr + dense_col * 8 + lane).to(tl.float32)
            dot = dot + tl.sum(dw * xi, axis=0)

    # Apply output scale and store a scalar
    scale = tl.load(scales_ptr + row).to(tl.float32)
    tl.store(out_ptr + row, (dot * scale).to(tl.bfloat16))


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
) -> torch.Tensor:
    """Apply Q = H(vR-1)...H(v0) @ DCT to each row of x.

    Args:
        x: [batch, in_features] or [in_features]
        vectors: [R, in_features] Householder reflection vectors (bf16 or fp32)
        basis_type: "dct" or "identity"

    Returns tensor of same shape as x in float32.
    """
    squeeze = x.ndim == 1
    if squeeze:
        x = x.unsqueeze(0)

    y = _dct_torch(x) if basis_type == "dct" else x.float()
    v = vectors.float()
    norms_sq = (v * v).sum(dim=-1)  # [R]

    for i in range(len(v)):
        row = v[i]
        y = y - (2 * (y @ row) / norms_sq[i]).unsqueeze(-1) * row

    return y.squeeze(0) if squeeze else y


# ---------------------------------------------------------------------------
# Public entry: fused codebook GEMV using Triton kernel
# ---------------------------------------------------------------------------

def native_codebook_gemv(
    x: torch.Tensor,                     # [batch, in_features] bf16
    codes: torch.Tensor,                 # [out, num_coded_blocks, 2] uint8
    codebooks: torch.Tensor,             # [num_coded_blocks, 2, K, 8] bf16
    scales: torch.Tensor,                # [out] bf16
    coded_block_indices: torch.Tensor,   # [num_coded_blocks] int32
    dense_values: torch.Tensor | None,   # [out, num_dense*8] bf16
    dense_block_indices: torch.Tensor | None,  # [num_dense] int32
    basis_vectors: torch.Tensor | None,  # [R, in_features] bf16
    basis_type: str = "dct",
) -> torch.Tensor:
    """Fused native codebook GEMV.

    For batch > 1 (prefill), applies the kernel row-by-row over the batch.
    Returns [batch, out_features] bf16.
    """
    assert x.ndim == 2, "x must be [batch, in_features]"
    batch, in_features = x.shape
    out_features = codes.shape[0]
    num_coded_blocks = codes.shape[1]
    K = codebooks.shape[2]
    num_dense = dense_block_indices.shape[0] if dense_block_indices is not None else 0
    has_dense = num_dense > 0

    # Apply basis transform to x once for all output rows
    if basis_vectors is not None:
        x_t = apply_basis_q_batched(x, basis_vectors, basis_type).to(torch.bfloat16)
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
    block_blocks = 64 if num_coded_blocks >= 64 else 32
    grid = (out_features, batch)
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
        BLOCK_BLOCKS=block_blocks,
        num_warps=4,
        num_stages=2,
    )

    return output
