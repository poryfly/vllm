#!/usr/bin/env python3
"""Block-width-parameterized microbenchmark for native_codebook decode.

An independent Triton kernel (does not touch the vLLM kernels) that loads
block-width-8 vs block-width-16 codebooks and lets ncu measure the L2 codebook
read sectors. ``BLOCK_W=8`` reproduces the v3 kernel's coded path bit-for-bit,
which is checked by ``--verify``.

Usage:
  python microbench_block_width.py --verify
  ncu --metrics lts__t_sectors_srcunit_tex_op_read.sum \\
      --kernel-name regex:_nc_bw_kernel --launch-skip 10 --launch-count 1 \\
      python microbench_block_width.py --bw 8 --profile
  ncu ... --bw 16 --profile
"""

import argparse
import importlib.util
import pathlib
import sys

import torch
import triton
import triton.language as tl


def _source_dir() -> pathlib.Path:
    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm",
                 here.parents[2] / "vllm" / "vllm"):
        q = base / "model_executor" / "layers" / "quantization" / "native_codebook_triton.py"
        if q.exists():
            return q.parent
    raise SystemExit(f"cannot locate native_codebook_triton.py from {here}")


def _load_triton():
    q = _source_dir()
    spec = importlib.util.spec_from_file_location(
        "nc_triton_mb", q / "native_codebook_triton.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@triton.jit
def _nc_bw_kernel(
    x_ptr,               # [in_features] bf16
    codes_ptr,           # [out, num_coded, 2] uint8
    codebooks_ptr,       # [num_coded, 2, K, BLOCK_W] bf16
    scales_ptr,          # [out] bf16
    coded_idx_ptr,       # [num_coded] int32
    out_ptr,             # [out] bf16
    in_features: tl.constexpr,
    out_features: tl.constexpr,
    num_coded: tl.constexpr,
    K: tl.constexpr,
    BLOCK_BLOCKS: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)
    b = tl.program_id(1)
    x_ptr = x_ptr + b * in_features
    out_ptr = out_ptr + b * out_features
    lane = tl.arange(0, BLOCK_W)

    acc = tl.zeros([BLOCK_BLOCKS, BLOCK_W], dtype=tl.float32)
    for blk_start in range(0, num_coded, BLOCK_BLOCKS):
        blk_offs = blk_start + tl.arange(0, BLOCK_BLOCKS)
        blk_mask = blk_offs < num_coded

        code0 = tl.load(
            codes_ptr + row * num_coded * 2 + blk_offs * 2 + 0,
            mask=blk_mask, other=0,
        ).to(tl.int32)
        code1 = tl.load(
            codes_ptr + row * num_coded * 2 + blk_offs * 2 + 1,
            mask=blk_mask, other=0,
        ).to(tl.int32)

        book0_ptrs = (
            codebooks_ptr
            + blk_offs[:, None] * 2 * K * BLOCK_W
            + 0 * K * BLOCK_W
            + code0[:, None] * BLOCK_W
            + lane[None, :]
        )
        book1_ptrs = (
            codebooks_ptr
            + blk_offs[:, None] * 2 * K * BLOCK_W
            + 1 * K * BLOCK_W
            + code1[:, None] * BLOCK_W
            + lane[None, :]
        )
        w0 = tl.load(book0_ptrs, mask=blk_mask[:, None], other=0.0).to(tl.float32)
        w1 = tl.load(book1_ptrs, mask=blk_mask[:, None], other=0.0).to(tl.float32)
        w = w0 + w1

        blk_col = tl.load(coded_idx_ptr + blk_offs, mask=blk_mask, other=0).to(tl.int32)
        x_ptrs = x_ptr + blk_col[:, None] * BLOCK_W + lane[None, :]
        x_slice = tl.load(x_ptrs, mask=blk_mask[:, None], other=0.0).to(tl.float32)

        acc = acc + w * x_slice

    dot = tl.sum(tl.sum(acc, axis=1), axis=0)
    scale = tl.load(scales_ptr + row).to(tl.float32)
    tl.store(out_ptr + row, (dot * scale).to(tl.bfloat16))


@triton.jit
def _nc_group_broadcast_kernel(
    x_ptr,               # [batch, in_features] bf16
    codes_ptr,           # [num_groups, num_coded, 2] uint8 (组级索引)
    codebooks_ptr,       # [num_coded, 2, K, BLOCK_W] bf16
    scales_ptr,          # [out] bf16
    coded_idx_ptr,       # [num_coded] int32
    out_ptr,             # [batch, out] bf16
    in_features: tl.constexpr,
    out_features: tl.constexpr,
    num_coded: tl.constexpr,
    K: tl.constexpr,
    BLOCK_BLOCKS: tl.constexpr,
    BLOCK_W: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """One program per (group, batch): reads the group's codewords once and
    broadcasts the shared dot to GROUP_SIZE rows."""
    g = tl.program_id(0)
    b = tl.program_id(1)
    base_x = x_ptr + b * in_features
    base_out = out_ptr + b * out_features
    lane = tl.arange(0, BLOCK_W)

    acc = tl.zeros([BLOCK_BLOCKS, BLOCK_W], dtype=tl.float32)
    for blk_start in range(0, num_coded, BLOCK_BLOCKS):
        blk_offs = blk_start + tl.arange(0, BLOCK_BLOCKS)
        blk_mask = blk_offs < num_coded

        code0 = tl.load(
            codes_ptr + g * num_coded * 2 + blk_offs * 2 + 0,
            mask=blk_mask, other=0,
        ).to(tl.int32)
        code1 = tl.load(
            codes_ptr + g * num_coded * 2 + blk_offs * 2 + 1,
            mask=blk_mask, other=0,
        ).to(tl.int32)

        book0_ptrs = (
            codebooks_ptr
            + blk_offs[:, None] * 2 * K * BLOCK_W
            + 0 * K * BLOCK_W
            + code0[:, None] * BLOCK_W
            + lane[None, :]
        )
        book1_ptrs = (
            codebooks_ptr
            + blk_offs[:, None] * 2 * K * BLOCK_W
            + 1 * K * BLOCK_W
            + code1[:, None] * BLOCK_W
            + lane[None, :]
        )
        w0 = tl.load(book0_ptrs, mask=blk_mask[:, None], other=0.0).to(tl.float32)
        w1 = tl.load(book1_ptrs, mask=blk_mask[:, None], other=0.0).to(tl.float32)
        w = w0 + w1  # [BLOCK_BLOCKS, BLOCK_W] shared by the whole group

        blk_col = tl.load(coded_idx_ptr + blk_offs, mask=blk_mask, other=0).to(tl.int32)
        x_ptrs = base_x + blk_col[:, None] * BLOCK_W + lane[None, :]
        x_slice = tl.load(x_ptrs, mask=blk_mask[:, None], other=0.0).to(tl.float32)

        acc = acc + w * x_slice

    dot = tl.sum(tl.sum(acc, axis=1), axis=0)  # shared dot for the group

    for i in tl.static_range(GROUP_SIZE):
        row = g * GROUP_SIZE + i
        scale = tl.load(scales_ptr + row).to(tl.float32)
        tl.store(base_out + row, (dot * scale).to(tl.bfloat16))


def bw_gemv(x: torch.Tensor, codes: torch.Tensor, codebooks: torch.Tensor,
            scales: torch.Tensor, coded_idx: torch.Tensor, BLOCK_W: int,
            block_blocks: int = 64) -> torch.Tensor:
    batch, in_features = x.shape
    out = codes.shape[0]
    num_coded = codes.shape[1]
    K = codebooks.shape[2]
    output = torch.empty(batch, out, device=x.device, dtype=torch.bfloat16)
    grid = (out, batch)
    _nc_bw_kernel[grid](
        x, codes, codebooks, scales, coded_idx, output,
        in_features, out, num_coded, K,
        BLOCK_BLOCKS=block_blocks, BLOCK_W=BLOCK_W,
        num_warps=4, num_stages=2,
    )
    return output


def group_broadcast_gemv(x: torch.Tensor, codes: torch.Tensor,
                         codebooks: torch.Tensor, scales: torch.Tensor,
                         coded_idx: torch.Tensor, GROUP_SIZE: int,
                         BLOCK_W: int, block_blocks: int = 64) -> torch.Tensor:
    batch, in_features = x.shape
    num_groups = codes.shape[0]
    out = num_groups * GROUP_SIZE
    num_coded = codes.shape[1]
    K = codebooks.shape[2]
    output = torch.empty(batch, out, device=x.device, dtype=torch.bfloat16)
    grid = (num_groups, batch)
    _nc_group_broadcast_kernel[grid](
        x, codes, codebooks, scales, coded_idx, output,
        in_features, out, num_coded, K,
        BLOCK_BLOCKS=block_blocks, BLOCK_W=BLOCK_W, GROUP_SIZE=GROUP_SIZE,
        num_warps=4, num_stages=2,
    )
    return output


def make_data(bw: int, num_coded: int, K: int, out: int,
              batch: int = 1) -> tuple:
    """Build synthetic coded params with total in_features = num_coded * bw."""
    in_features = num_coded * bw
    torch.manual_seed(0)
    codebooks = (torch.randn(num_coded, 2, K, bw, device="cuda") * 0.1).to(torch.bfloat16)
    codes = torch.randint(0, K, (out, num_coded, 2), dtype=torch.uint8, device="cuda")
    scales = (torch.rand(out, device="cuda") + 0.5).to(torch.bfloat16)
    coded_idx = torch.arange(num_coded, dtype=torch.int32, device="cuda")
    x = (torch.randn(batch, in_features, device="cuda") * 0.1).to(torch.bfloat16).contiguous()
    return x, codes, codebooks, scales, coded_idx


def make_group_data(bw: int, num_coded: int, K: int, out: int,
                    GROUP_SIZE: int, batch: int = 1) -> tuple:
    """Build synthetic group-shared params: codes[out/G, num_coded, 2]."""
    in_features = num_coded * bw
    num_groups = out // GROUP_SIZE
    torch.manual_seed(0)
    codebooks = (torch.randn(num_coded, 2, K, bw, device="cuda") * 0.1).to(torch.bfloat16)
    codes = torch.randint(0, K, (num_groups, num_coded, 2), dtype=torch.uint8, device="cuda")
    scales = (torch.rand(out, device="cuda") + 0.5).to(torch.bfloat16)
    coded_idx = torch.arange(num_coded, dtype=torch.int32, device="cuda")
    x = (torch.randn(batch, in_features, device="cuda") * 0.1).to(torch.bfloat16).contiguous()
    return x, codes, codebooks, scales, coded_idx


def verify_against_v3() -> None:
    tr = _load_triton()
    x, codes, codebooks, scales, coded_idx = make_data(8, 3200, 128, 5120, batch=2)
    ref = tr.native_codebook_gemv(
        x, codes, codebooks, scales, coded_idx,
        None, None, None, "identity", None,
    )
    mine = bw_gemv(x, codes, codebooks, scales, coded_idx, BLOCK_W=8)
    assert torch.equal(ref, mine), "BLOCK_W=8 output diverges from v3"
    print("[verify] BLOCK_W=8 matches v3 native_codebook_gemv bit-for-bit")


def verify_group_broadcast() -> None:
    # GROUP_SIZE=1 reduces the broadcast kernel to per-row decode: must be
    # bit-for-bit equal to _nc_bw_kernel.
    bw, num_coded, K, out = 8, 3200, 128, 5120
    x, codes, codebooks, scales, coded_idx = make_data(bw, num_coded, K, out, batch=2)
    ref = bw_gemv(x, codes, codebooks, scales, coded_idx, BLOCK_W=bw)
    mine = group_broadcast_gemv(x, codes, codebooks, scales, coded_idx,
                                GROUP_SIZE=1, BLOCK_W=bw)
    assert torch.equal(ref, mine), "GROUP_SIZE=1 broadcast diverges from per-row kernel"
    print("[verify] GROUP_SIZE=1 broadcast matches per-row kernel bit-for-bit")


def run_profile(bw: int, num_coded: int, K: int, out: int, iters: int = 100) -> None:
    x, codes, codebooks, scales, coded_idx = make_data(bw, num_coded, K, out)
    for _ in range(10):  # warm-up (JIT + allocator)
        bw_gemv(x, codes, codebooks, scales, coded_idx, BLOCK_W=bw)
    torch.cuda.synchronize()
    for _ in range(iters):
        bw_gemv(x, codes, codebooks, scales, coded_idx, BLOCK_W=bw)
    torch.cuda.synchronize()
    print(f"[profile] bw={bw} num_coded={num_coded} K={K} out={out} "
          f"iters={iters} done")


def run_group_profile(bw: int, num_coded: int, K: int, out: int,
                      GROUP_SIZE: int, iters: int = 100) -> None:
    x, codes, codebooks, scales, coded_idx = make_group_data(
        bw, num_coded, K, out, GROUP_SIZE)
    for _ in range(10):  # warm-up (JIT + allocator)
        group_broadcast_gemv(x, codes, codebooks, scales, coded_idx,
                             GROUP_SIZE, BLOCK_W=bw)
    torch.cuda.synchronize()
    for _ in range(iters):
        group_broadcast_gemv(x, codes, codebooks, scales, coded_idx,
                             GROUP_SIZE, BLOCK_W=bw)
    torch.cuda.synchronize()
    print(f"[group-profile] bw={bw} num_coded={num_coded} K={K} out={out} "
          f"G={GROUP_SIZE} iters={iters} done")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--bw", type=int, default=8, choices=[8, 16, 32, 64])
    parser.add_argument("--num-coded", type=int, default=None)
    parser.add_argument("--K", type=int, default=128)
    parser.add_argument("--out", type=int, default=5120)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--group-profile", action="store_true",
                        help="profile the group-broadcast kernel")
    parser.add_argument("--group-verify", action="store_true",
                        help="verify GROUP_SIZE=1 broadcast matches per-row")
    parser.add_argument("--group-size", type=int, default=4, dest="group_size",
                        help="GROUP_SIZE for group-broadcast profile")
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("SKIP: CUDA required")

    if args.verify:
        verify_against_v3()
        return

    if args.group_verify:
        verify_group_broadcast()
        return

    # Equivalent workloads: same in_features, K, out; only block width differs.
    num_coded = args.num_coded
    if num_coded is None:
        num_coded = 3200 if args.bw == 8 else 1600
    if args.group_profile:
        run_group_profile(args.bw, num_coded, args.K, args.out,
                          args.group_size, args.iters)
        return
    run_profile(args.bw, num_coded, args.K, args.out, args.iters)


if __name__ == "__main__":
    main()
