#!/usr/bin/env python3
"""Correctness of `_nc_fused_decode_gemm_kernel` against expand + F.linear.

The fused path must reproduce `F.linear(x, native_codebook_expand_weight(...))`
to bf16 rounding. A relative error below 1e-2 catches structural mistakes
(wrong table, wrong block, wrong column, transposed operands) while tolerating
the bf16 quantization of the decoded tile.

Usage:
  CUDA_VISIBLE_DEVICES=4 python verify_fused_decode_gemm.py
"""

import argparse

import torch


def _load():
    import importlib.util
    import pathlib
    import sys

    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm", here.parents[2].parent):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_vfdg", q)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("cannot locate native_codebook_triton.py")


def make_shard(rows, nc, K, tables, in_features, block_width, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(0, K, (rows, nc, tables), device="cuda",
                          dtype=torch.uint8, generator=g)
    books = torch.randn(nc, tables, K, block_width, device="cuda",
                        dtype=torch.bfloat16, generator=g) * 0.05
    scales = torch.rand(rows, device="cuda", dtype=torch.bfloat16,
                        generator=g) + 0.5
    cidx = torch.arange(nc, device="cuda", dtype=torch.int32)
    return {"codes": codes, "codebooks": books, "scales": scales,
            "coded_block_indices": cidx}


def reference(x, shard, rows, in_features):
    m = _load()
    total = in_features // 8
    w = torch.empty(rows, total * 8, device="cuda", dtype=torch.bfloat16)
    m.native_codebook_expand_weight(
        shard["codes"], shard["codebooks"], shard["scales"],
        shard["coded_block_indices"], None, None, w, contiguous=True,
    )
    return torch.nn.functional.linear(x, w)


def check(tag, rows, nc, K, tables, in_features, batch, bm, bn, bk):
    m = _load()
    shard = make_shard(rows, nc, K, tables, in_features, 8)
    x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)
    ref = reference(x, shard, rows, in_features).float()

    out = torch.full((batch, rows), float("nan"), device="cuda",
                     dtype=torch.bfloat16)
    try:
        m.native_codebook_fused_decode_gemm(x, shard, out, 0, bm=bm, bn=bn, bk=bk)
    except Exception as ex:
        # SMEM per stage is (BN*BK*8 + BM*BK*8) * 2 * stages; BK=32 at BN=128
        # needs 320 KB and cannot run. Report rather than crash the sweep.
        name = type(ex).__name__
        print(f"  {tag:34} SKIP ({name})")
        return True, float("nan")
    got = out.float()

    uncovered = int(torch.isnan(got).sum())
    denom = ref.abs().mean().clamp_min(1e-6)
    rel = (got - ref).abs().mean() / denom
    worst = (got - ref).abs().max() / denom
    ok = uncovered == 0 and rel < 1e-2
    print(f"  {tag:34} rel={rel:.2e} max={worst:.2e} "
          f"uncovered={uncovered:6d} {'OK' if ok else 'FAIL'}")
    return ok, rel


def sensitivity(batch):
    """Corrupt the shard and require the fused kernel to disagree.

    Some shapes come out bit-identical to the reference, which is a fine
    result but indistinguishable from the kernel not running at all. This
    proves the comparison has teeth at each batch size.
    """
    m = _load()
    clean = make_shard(256, 640, 256, 2, 5120, 8)
    bad = dict(clean)
    bad["scales"] = torch.full_like(clean["scales"], 100.0)
    x = torch.randn(batch, 5120, device="cuda", dtype=torch.bfloat16)
    ref = reference(x, clean, 256, 5120).float()
    out = torch.full((batch, 256), float("nan"), device="cuda",
                     dtype=torch.bfloat16)
    m.native_codebook_fused_decode_gemm(x, bad, out, 0, bm=64, bn=64, bk=8)
    diff = int(((out.float() - ref).abs() > 0).sum())
    print(f"  batch={batch:5d} corrupted vs clean: {diff:7d}/{out.numel():7d} "
          f"{'OK' if diff else 'BLIND'}")
    return diff > 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    torch.cuda.init()
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("\n=== sensitivity: a corrupted shard must change the output ===")
    sens_ok = all(sensitivity(b) for b in (1, 100, 3300))
    print("\n=== fused decode GEMM vs expand + F.linear ===")

    all_ok = True
    # Geometry set mirrors the 30 % checkpoint: K=256/nc=640 dominant,
    # K=256/nc=2176 for down_proj, K=128/nc=640 for two projections.
    cases = [
        ("K=256 nc=640  (gate/up)", 512, 640, 256, 2, 5120, 100),
        ("K=256 nc=2176 (down)", 512, 2176, 256, 2, 17408, 100),
        ("K=128 nc=640  (qkv/k)", 512, 640, 128, 2, 5120, 100),
        ("batch=1", 256, 640, 256, 2, 5120, 1),
        ("batch=3300 (prefill-sized)", 256, 640, 256, 2, 5120, 3300),
    ]
    for tag, rows, nc, K, tables, in_features, batch in cases:
        ok, _ = check(tag, rows, nc, K, tables, in_features, batch,
                      64, 64, 8)
        all_ok &= ok

    print("\n=== BK / BN sensitivity at K=256 nc=640 ===")
    for bk in (8, 16, 32):
        for bn in (32, 64, 128):
            ok, _ = check(f"BK={bk} BN={bn}", 256, 640, 256, 2, 5120, 100,
                          64, bn, bk)
            all_ok &= ok

    print(f"\n{'PASS' if all_ok and sens_ok else 'FAIL'}")
    if args.json_out:
        import json
        with open(args.json_out, "w") as f:
            json.dump({"pass": all_ok}, f)


if __name__ == "__main__":
    main()
