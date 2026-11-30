#!/usr/bin/env python3
"""Verify Stage 2 (Triton kernel) vs Stage 1 (PyTorch reference) numerical equivalence.

Usage:
  python verify_triton_kernel.py
"""

import torch

# Synthetic test: coded projection with optional basis
def test_triton_vs_pytorch():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cpu":
        print("SKIP: Triton kernel requires CUDA")
        return

    # Synthetic params for a coded projection
    out_features = 128
    num_coded_blocks = 64
    K = 256
    batch = 4
    in_features = num_coded_blocks * 8

    codes = torch.randint(0, K, (out_features, num_coded_blocks, 2), dtype=torch.uint8, device=device)
    codebooks = torch.randn(num_coded_blocks, 2, K, 8, dtype=torch.bfloat16, device=device)
    scales = torch.randn(out_features, dtype=torch.bfloat16, device=device)
    coded_block_indices = torch.arange(num_coded_blocks, dtype=torch.int32, device=device)

    x = torch.randn(batch, in_features, dtype=torch.bfloat16, device=device)

    # PyTorch reference
    from vllm.model_executor.layers.quantization.native_codebook import _reconstruct_weight

    # Mock layer object
    class MockLayer:
        pass

    layer = MockLayer()
    layer.codes = codes
    layer.codebooks = codebooks
    layer.scales = scales
    layer.coded_block_indices = coded_block_indices

    w_pt = _reconstruct_weight(layer, "", None, None, torch.bfloat16)
    out_pt = torch.nn.functional.linear(x, w_pt)

    # Triton kernel
    from vllm.model_executor.layers.quantization.native_codebook_triton import native_codebook_gemv

    out_triton = native_codebook_gemv(
        x,
        codes,
        codebooks,
        scales,
        coded_block_indices,
        None,  # no dense_values
        None,  # no dense_block_indices
        None,  # no basis_vectors
        "identity",
    )

    # Compare — use output RMS to build a sensible tolerance
    diff = (out_pt.float() - out_triton.float()).abs()
    max_err = diff.max().item()
    rms = out_pt.float().pow(2).mean().sqrt().item()
    # 1.5% of output RMS, with a floor of 1.0 (covers large-magnitude BF16 ULP errors)
    tol = max(rms * 0.015, 1.0)

    print(f"Max absolute error:  {max_err:.2e}")
    print(f"Output RMS:          {rms:.2e}")
    print(f"Tolerance (1.5%rms): {tol:.2e}")

    if max_err <= tol:
        print("✓ PASS: Stage 2 (Triton) matches Stage 1 (PyTorch)")
        return True
    else:
        print(f"✗ FAIL: max_err {max_err:.3f} > tolerance {tol:.3f}")
        return False


def test_with_basis():
    torch.manual_seed(43)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cpu":
        print("SKIP: Triton kernel requires CUDA")
        return

    out_features = 64
    num_coded_blocks = 32
    K = 128
    batch = 2
    in_features = num_coded_blocks * 8
    R = 16  # Householder reflections

    codes = torch.randint(0, K, (out_features, num_coded_blocks, 2), dtype=torch.uint8, device=device)
    codebooks = torch.randn(num_coded_blocks, 2, K, 8, dtype=torch.bfloat16, device=device)
    scales = torch.randn(out_features, dtype=torch.bfloat16, device=device)
    coded_block_indices = torch.arange(num_coded_blocks, dtype=torch.int32, device=device)

    # Random Householder vectors
    basis_vectors = torch.randn(R, in_features, dtype=torch.bfloat16, device=device)
    basis_vectors = basis_vectors / basis_vectors.norm(dim=-1, keepdim=True)

    x = torch.randn(batch, in_features, dtype=torch.bfloat16, device=device)

    # PyTorch reference — applies Q^T to weight rows, raw x (method B)
    # The kernel applies Q to x and uses raw coded weights (method A).
    # Both are equivalent: W_coded @ (Qx) == (Q^T W_coded)^T x
    from vllm.model_executor.layers.quantization.native_codebook import (
        _reconstruct_weight,
    )

    class MockLayer:
        pass

    layer = MockLayer()
    layer.codes = codes
    layer.codebooks = codebooks
    layer.scales = scales
    layer.coded_block_indices = coded_block_indices

    # Reference: Q^T on weight side, raw x
    w_pt = _reconstruct_weight(layer, "", basis_vectors, "dct", torch.bfloat16)
    out_pt = torch.nn.functional.linear(x, w_pt)

    # Triton kernel
    from vllm.model_executor.layers.quantization.native_codebook_triton import native_codebook_gemv

    out_triton = native_codebook_gemv(
        x,
        codes,
        codebooks,
        scales,
        coded_block_indices,
        None,
        None,
        basis_vectors,
        "dct",
    )

    max_err = (out_pt.float() - out_triton.float()).abs().max().item()
    rms = out_pt.float().pow(2).mean().sqrt().item()
    tol = max(rms * 0.015, 1.0)

    print(f"[with basis] Max absolute error:  {max_err:.2e}")
    print(f"[with basis] Output RMS:          {rms:.2e}")
    print(f"[with basis] Tolerance (1.5%rms): {tol:.2e}")

    if max_err <= tol:
        print("✓ PASS: Stage 2 with basis matches Stage 1")
        return True
    else:
        print(f"✗ FAIL: max_err {max_err:.3f} > tolerance {tol:.3f}")
        return False


def test_v3_kernels():
    """v3 grouped launch + split-K cases; see verify_v3_kernel.py."""
    import pathlib
    import runpy

    if not torch.cuda.is_available():
        print("SKIP: Triton kernel requires CUDA")
        return
    script = pathlib.Path(__file__).resolve().with_name("verify_v3_kernel.py")
    try:
        runpy.run_path(str(script), run_name="__main__")
    except AssertionError as e:
        print(f"✗ FAIL: {e!r}")
        return False
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("Verifying Stage 2 (Triton) vs Stage 1 (PyTorch)")
    print("=" * 60)

    passed = 0
    total = 0

    print("\n[Test 1] Identity basis (no transform)")
    total += 1
    if test_triton_vs_pytorch():
        passed += 1

    print("\n[Test 2] DCT + Householder basis")
    total += 1
    if test_with_basis():
        passed += 1

    print("\n[Test 3] v3 grouped launch + split-K (K=128/256, dense, SPLIT 1/8, merged)")
    total += 1
    if test_v3_kernels():
        passed += 1

    print("\n" + "=" * 60)
    print(f"Result: {passed}/{total} tests passed")
    print("=" * 60)

    if passed == total:
        print("All numerical equivalence checks passed ✓")
    else:
        print("Some checks failed — review tolerance or implementation")
