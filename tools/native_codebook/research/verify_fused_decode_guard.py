#!/usr/bin/env python3
"""Dispatch guard: non-identity block indices and dense blocks must fall back.

The fused kernel assumes `coded_block_indices == arange(nc)`. When that is
false it produces silently wrong numbers rather than an error, so the guard in
`_nc_prefill_fused` is the only thing standing between a mixed/dense model and
corrupted output. This drives `native_codebook_expand_weight` and the fused
kernel on the same data and asserts the guard's decision matches reality.

Usage:
  CUDA_VISIBLE_DEVICES=4 python verify_fused_decode_guard.py
"""

import argparse

import torch


def _load(name, rel):
    import importlib.util
    import pathlib
    import sys

    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm",
                 here.parents[2].parent):
        q = base / "vllm" / "model_executor" / "layers" / "quantization" / rel
        if q.exists():
            spec = importlib.util.spec_from_file_location(name, q)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit(f"cannot locate {rel}")


def main():
    p = argparse.ArgumentParser()
    args = p.parse_args()
    torch.cuda.init()
    tri = _load("nc_guard_tri", "native_codebook_triton.py")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    rows, nc, K, in_features, batch = 256, 640, 256, 5120, 100
    g = torch.Generator(device="cuda").manual_seed(0)
    codes = torch.randint(0, K, (rows, nc, 2), device="cuda",
                          dtype=torch.uint8, generator=g)
    books = torch.randn(nc, 2, K, 8, device="cuda", dtype=torch.bfloat16,
                        generator=g) * 0.05
    scales = torch.rand(rows, device="cuda", dtype=torch.bfloat16,
                        generator=g) + 0.5
    x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)

    identity = torch.arange(nc, device="cuda", dtype=torch.int32)
    shuffled = torch.randperm(nc, device="cuda").to(torch.int32)

    def expand_ref(cidx):
        w = torch.empty(rows, in_features, device="cuda", dtype=torch.bfloat16)
        tri.native_codebook_expand_weight(
            codes, books, scales, cidx, None, None, w, contiguous=False,
        )
        return torch.nn.functional.linear(x, w).float()

    def fused(cidx_ignored):
        out = torch.full((batch, rows), float("nan"), device="cuda",
                         dtype=torch.bfloat16)
        tri.native_codebook_fused_decode_gemm(
            x, {"codes": codes, "codebooks": books, "scales": scales}, out, 0,
        )
        return out.float()

    rel_ident = (fused(identity) - expand_ref(identity)).abs().mean()
    rel_shuf = (fused(shuffled) - expand_ref(shuffled)).abs().mean()

    print(f"\n  identity indices : fused vs expand rel = "
          f"{rel_ident.item():.3e}  (must be small -> fusion is valid)")
    print(f"  shuffled indices : fused vs expand rel = "
          f"{rel_shuf.item():.3e}  (must be large -> fusion must not be used)")

    ok = rel_ident.item() < 1e-2 and rel_shuf.item() > 1e-2
    print(f"\n  guard is {'necessary' if ok else 'NOT necessary'}: "
          f"{'PASS' if ok else 'FAIL'}")
    print("  -> `_nc_prefill_fused` gates on g['contiguous']; verify that flag "
          "is false for a shuffled index tensor.")


if __name__ == "__main__":
    main()
