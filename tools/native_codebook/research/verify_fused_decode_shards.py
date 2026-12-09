#!/usr/bin/env python3
"""Multi-shard dispatch: every output column is written exactly once.

`native_codebook_fused_decode_gemm` writes one shard's column range into a
shared `[batch, total_out]` buffer. A wrong `col_base` or an overlapping range
is silent — the buffer simply keeps another shard's values. This uses a NaN
sentinel so an unwritten column is impossible to miss, and compares the whole
buffer against expand + F.linear shard by shard.

Usage:
  CUDA_VISIBLE_DEVICES=4 python verify_fused_decode_shards.py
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


def build_shard(rows, nc, K, in_features, tables=2, bw=8, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return {
        "codes": torch.randint(0, K, (rows, nc, tables), device="cuda",
                               dtype=torch.uint8, generator=g),
        "codebooks": torch.randn(nc, tables, K, bw, device="cuda",
                                 dtype=torch.bfloat16, generator=g) * 0.05,
        "scales": torch.rand(rows, device="cuda", dtype=torch.bfloat16,
                             generator=g) + 0.5,
        "coded_block_indices": torch.arange(nc, device="cuda",
                                            dtype=torch.int32),
    }


def ref_shard(m, x, shard, rows, in_features):
    w = torch.empty(rows, in_features, device="cuda", dtype=torch.bfloat16)
    m.native_codebook_expand_weight(
        shard["codes"], shard["codebooks"], shard["scales"],
        shard["coded_block_indices"], None, None, w, contiguous=True,
    )
    return torch.nn.functional.linear(x, w)


def main():
    p = argparse.ArgumentParser()
    args = p.parse_args()
    torch.cuda.init()
    m = _load("nc_shards", "native_codebook_triton.py")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # One group of 3 shards sharing (K=256, nc=640): gate, up, and a third.
    # total_out is the sum, mirroring `_nc_prefill_fused` writing into `out`.
    rows_each, nc, K, in_features, batch = 256, 640, 256, 5120, 100
    nshard = 3
    total_out = rows_each * nshard
    x = torch.randn(batch, in_features, device="cuda", dtype=torch.bfloat16)

    shards = [build_shard(rows_each, nc, K, in_features, seed=i)
              for i in range(nshard)]
    ref = torch.cat([ref_shard(m, x, s, rows_each, in_features)
                     for s in shards], dim=1).float()

    out = torch.full((batch, total_out), float("nan"), device="cuda",
                     dtype=torch.bfloat16)
    for i, s in enumerate(shards):
        m.native_codebook_fused_decode_gemm(
            x, s, out, i * rows_each,
        )
    got = out.float()

    uncovered = int(torch.isnan(got).sum())
    denom = ref.abs().mean().clamp_min(1e-6)
    rel = (got - ref).abs().mean() / denom
    # Column ranges must not have overwritten one another: check each slice.
    per = [((got[:, i * rows_each:(i + 1) * rows_each]
             - ref[:, i * rows_each:(i + 1) * rows_each]).abs().mean()
            / denom).item() for i in range(nshard)]

    print(f"\n  shards={nshard} rows/shard={rows_each} total_out={total_out} "
          f"batch={batch}")
    print(f"  uncovered columns : {uncovered}")
    print(f"  overall rel error : {rel:.3e}")
    for i, e in enumerate(per):
        print(f"    shard {i} rel      : {e:.3e}")

    ok = uncovered == 0 and rel < 1e-2 and all(e < 1e-2 for e in per)

    # Single-shard case.
    one = torch.full((batch, rows_each), float("nan"), device="cuda",
                     dtype=torch.bfloat16)
    m.native_codebook_fused_decode_gemm(x, shards[0], one, 0)
    r_one = (one.float() - ref[:, :rows_each]).abs().mean() / denom
    unc_one = int(torch.isnan(one).sum())
    print(f"\n  single shard: uncovered={unc_one} rel={r_one.item():.3e}")
    ok &= unc_one == 0 and r_one < 1e-2

    print(f"\n{'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
