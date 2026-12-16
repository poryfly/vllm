#!/usr/bin/env python3
"""Verify the batch-and-geometry fused-decode dispatch matrix.

Drives `_nc_prefill_fused` directly with synthetic groups and asserts the
path counters match the calibrated table (docs/hbar_codebook_27b_30pct_eval.md
§15): fused iff batch<=64 AND rows>=16*nc AND identity AND no dense blocks.
Also checks fused-arm numerics against expand+GEMM (established rel gate).

Loads the repo copies of hbar_codebook{,_triton}.py with the same overlay
trick as benchmark_hbar_codebook_serving.py, so the edited dispatch is what
runs. Must not be launched from the repo root (sys.path pollution).

Usage:
  CUDA_VISIBLE_DEVICES=5 VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM=1 \
      python verify_fused_dispatch.py [--source-dir <quantization dir>]
"""

import argparse
import importlib.util
import pathlib
import sys

import torch


def _load(source_dir):
    import vllm.model_executor.layers.quantization as quant_package

    source_dir = pathlib.Path(source_dir).resolve()
    loaded = {}
    for name in ("hbar_codebook_triton", "hbar_codebook"):
        path = source_dir / f"{name}.py"
        spec = importlib.util.spec_from_file_location(
            f"vllm.model_executor.layers.quantization.{name}", path
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        setattr(quant_package, name, module)
        loaded[name] = module
    return loaded["hbar_codebook"], loaded["hbar_codebook_triton"]


def _group(shards, K=256, identity=True, nc=640):
    """shards: list of rows. Each shard has its own nc blocks, in = nc*8."""
    bw = 8
    rows_total = sum(shards)
    g = torch.Generator(device="cuda").manual_seed(0)
    codes = torch.randint(0, K, (rows_total, nc, 2), device="cuda",
                          dtype=torch.uint8, generator=g)
    # Books and block indices are concatenated per shard (blk_bases stride).
    books = torch.randn(len(shards) * nc, 2, K, bw, device="cuda",
                        dtype=torch.bfloat16, generator=g) * 0.05
    scales = torch.rand(rows_total, device="cuda", dtype=torch.bfloat16,
                        generator=g) + 0.5
    if identity:
        cidx = torch.arange(nc, device="cuda", dtype=torch.int32).repeat(
            len(shards))
    else:
        cidx = torch.cat([
            torch.randperm(nc, device="cuda").to(torch.int32)
            for _ in shards])
    row_off, row_end, cols, cole = [0], [], [], []
    for r in shards:
        row_end.append(row_off[-1] + r)
        cols.append(row_off[-1])
        cole.append(row_off[-1] + r)
        row_off.append(row_off[-1] + r)
    return {
        "codes": codes, "codebooks": books, "scales": scales,
        "coded_block_indices": cidx,
        "dense_values": None, "dense_block_indices": None,
        "row_offsets": torch.tensor(row_off[:-1], device="cuda"),
        "row_ends": torch.tensor(row_end, device="cuda"),
        "blk_bases": torch.tensor([i * nc for i in range(len(shards))],
                                  dtype=torch.long, device="cuda"),
        "dense_blk_bases": torch.zeros(len(shards), dtype=torch.long,
                                       device="cuda"),
        "col_starts": torch.tensor(cols, device="cuda"),
        "col_ends": torch.tensor(cole, device="cuda"),
        "num_shards": len(shards), "has_dense": False,
        "num_coded_blocks": nc,
    }, nc * 8


def main():
    ap = argparse.ArgumentParser()
    here = pathlib.Path(__file__).resolve()
    default_src = (here.parents[3] / "vllm" / "model_executor" / "layers"
                   / "quantization")
    ap.add_argument("--source-dir", default=str(default_src))
    args = ap.parse_args()
    mod, tri = _load(args.source_dir)
    assert mod._ENABLE_FUSED_DECODE_GEMM, "set VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM=1"
    print(f"module: {mod.__file__}")
    print(f"ceiling={mod._FUSED_DECODE_MAX_BATCH} "
          f"min_rows_per_block={mod._FUSED_DECODE_MIN_ROWS_PER_BLOCK}")

    cases = [
        # (name, shard rows, nc, batch, want_fused, want_expand)
        ("gate_up pair, batch in window", [17408, 17408], 640, 8, 2, 0),
        ("gate_up pair, batch at ceiling", [17408, 17408], 640, 64, 2, 0),
        ("gate_up pair, batch above ceiling", [17408, 17408], 640, 100, 0, 2),
        ("mixed qkvz-like, batch in window", [10240, 6144], 640, 8, 1, 1),
        ("down-like geometry", [5120], 2176, 8, 0, 1),
    ]
    ok = True
    for name, shards, nc, batch, want_fused, want_expand in cases:
        g, in_f = _group(shards, nc=nc)
        flat, meta = mod._flatten_groups([g])
        x = torch.randn(batch, in_f, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(batch, sum(shards), device="cuda",
                          dtype=torch.bfloat16)
        mod.nc_path_calls_clear()
        mod._nc_prefill_fused(x, x, out, flat, meta, [], [])
        counts = mod.nc_path_call_counts()
        got_fused = counts.get("fused_decode", 0)
        got_expand = counts.get("expand+gemm", 0)
        passed = got_fused == want_fused and got_expand == want_expand
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {name}: "
              f"fused={got_fused}/{want_fused} "
              f"expand={got_expand}/{want_expand}")
        del x, out, flat, g
        torch.cuda.empty_cache()

    # Non-identity block indices must decline the fused path.
    g, in_f = _group([17408], identity=False)
    flat, meta = mod._flatten_groups([g])
    x = torch.randn(8, in_f, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(8, 17408, device="cuda", dtype=torch.bfloat16)
    mod.nc_path_calls_clear()
    mod._nc_prefill_fused(x, x, out, flat, meta, [], [])
    counts = mod.nc_path_call_counts()
    passed = counts.get("fused_decode", 0) == 0
    ok &= passed
    print(f"{'PASS' if passed else 'FAIL'}  non-identity declines: {counts}")
    del x, out, flat, g
    torch.cuda.empty_cache()

    # Numerics: fused arm vs expand+GEMM reference on the same weights.
    g, in_f = _group([17408])
    flat, meta = mod._flatten_groups([g])
    x = torch.randn(8, in_f, device="cuda", dtype=torch.bfloat16)
    out_f = torch.empty(8, 17408, device="cuda", dtype=torch.bfloat16)
    mod.nc_path_calls_clear()
    mod._nc_prefill_fused(x, x, out_f, flat, meta, [], [])
    assert mod.nc_path_call_counts().get("fused_decode") == 1
    w = torch.empty(17408, in_f, device="cuda", dtype=torch.bfloat16)
    tri.hbar_codebook_expand_weight(
        g["codes"], g["codebooks"], g["scales"], g["coded_block_indices"],
        None, None, w, contiguous=True)
    ref = torch.mm(x, w.t()).float()
    rel = ((out_f.float() - ref).abs().mean()
           / ref.abs().mean().clamp_min(1e-6)).item()
    passed = rel <= 1e-2
    ok &= passed
    print(f"{'PASS' if passed else 'FAIL'}  fused vs expand numerics: "
          f"rel={rel:.2e}")

    print("DISPATCH_MATRIX:", "ALL PASS" if ok else "FAILURES PRESENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
