#!/usr/bin/env python3
"""Dispatch selection: the switch must pick the intended path, per shard.

The fused kernel and expand+GEMM produce nearly the same numbers, so a wrong
dispatch decision is invisible in the output — it only shows up as a silent
performance loss. This asserts the decision directly by intercepting both
entry points and recording which one ran.

Cases:
  switch off       -> expand runs, fused never does
  switch on        -> fused runs for every shard, expand never does
  switch on, non-identity indices -> expand runs and a fallback is recorded
  switch on, dense blocks retained -> expand runs and a fallback is recorded

Usage:
  CUDA_VISIBLE_DEVICES=4 python verify_fused_decode_dispatch.py
"""

import argparse
import importlib.util
import pathlib
import sys
import types

import torch


def _load(name, rel):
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


PKG = "vllm.model_executor.layers.quantization"
BATCH, K, NC = 100, 256, 640


def build_layer(permute=False, dense=False):
    """A fused qkv_proj-shaped layer.

    `dense=True` builds a single shard: `_parse_group` derives a group's
    `num_dense_blocks` from the concatenated `dense_block_indices` length, so a
    multi-shard group with one dense block each reports 3 and every shard then
    sizes its expanded weight wrongly. That is a pre-existing defect in the
    mixed-block path, unreachable in the 30 % checkpoint (107 coded projections,
    all `num_dense_blocks = 0`); testing it here would just measure that bug.
    """
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    layer = types.SimpleNamespace(prefix="model.layers.0.self_attn.qkv_proj")
    sizes = [64] if dense else [64, 32, 32]
    names = ["q"] if dense else ["q", "k", "v"]
    for s, out in zip(names, sizes):
        codes = torch.randint(0, K, (out, NC, 2), device=dev,
                              dtype=torch.uint8, generator=g)
        setattr(layer, f"{s}_codes", codes)
        setattr(layer, f"{s}_codebooks",
                (torch.randn(NC, 2, K, 8, device=dev, generator=g) * 0.1)
                .to(torch.bfloat16))
        setattr(layer, f"{s}_scales",
                (torch.rand(out, device=dev, generator=g) + 0.5)
                .to(torch.bfloat16))
        idx = torch.arange(NC, device=dev, dtype=torch.int32)
        if permute:
            idx = idx[torch.randperm(NC, device=dev)]
        setattr(layer, f"{s}_coded_block_indices", idx)
        if dense:
            setattr(layer, f"{s}_dense_values",
                    (torch.randn(out, 8, device=dev, generator=g) * 0.1)
                    .to(torch.bfloat16))
            setattr(layer, f"{s}_dense_block_indices",
                    torch.tensor([NC], device=dev, dtype=torch.int32))
    layer._nc_shard_names = list(names)
    layer._nc_output_partition_sizes = sizes
    layer._nc_total_out = sum(sizes)
    return layer, (NC + (1 if dense else 0)) * 8


def run_case(nc, tr, label, *, switch, permute=False, dense=False):
    calls = {"fused": 0, "expand": 0}
    orig_f = tr.native_codebook_fused_decode_gemm
    orig_e = tr.native_codebook_expand_weight

    def spy_f(*a, **k):
        calls["fused"] += 1
        return orig_f(*a, **k)

    def spy_e(*a, **k):
        calls["expand"] += 1
        return orig_e(*a, **k)

    tr.native_codebook_fused_decode_gemm = spy_f
    tr.native_codebook_expand_weight = spy_e
    nc._ENABLE_FUSED_DECODE_GEMM = switch
    nc._FUSED_DECODE_FALLBACKS.clear()
    nc._FUSED_DECODE_FALLBACK_LOGGED.clear()

    try:
        method = nc.NativeCodebookLinearMethod(
            nc.NativeCodebookConfig.from_config({})
        )
        layer, in_features = build_layer(permute=permute, dense=dense)
        method._build_fused_groups(layer)
        # batch>1 in production goes through the custom op, which needs the
        # flattened group encoding; without it _apply_fused silently skips the
        # Triton branch entirely and the spies see nothing.
        method._cache_custom_op_meta(layer)
        nc._ENABLE_CUSTOM_OP = True
        x = torch.randn(BATCH, in_features, device="cuda",
                        dtype=torch.bfloat16)
        # batch > _NC_OP_MAX_BATCH so the batch>1 branch runs.
        assert BATCH > nc._NC_OP_MAX_BATCH
        out = method.apply(layer, x)
        ok_shape = out.shape == (BATCH, layer._nc_total_out)
    finally:
        tr.native_codebook_fused_decode_gemm = orig_f
        tr.native_codebook_expand_weight = orig_e

    fb = dict(nc._FUSED_DECODE_FALLBACKS)
    print(f"  {label:38} fused={calls['fused']} expand={calls['expand']} "
          f"fallbacks={fb or '{}'} nan={bool(torch.isnan(out).any())}")
    return calls, fb, ok_shape


def main():
    p = argparse.ArgumentParser()
    p.parse_args()
    torch.cuda.init()
    nc = _load(f"{PKG}.native_codebook", "native_codebook.py")
    tr = _load(f"{PKG}.native_codebook_triton", "native_codebook_triton.py")
    sys.modules[f"{PKG}.native_codebook"] = nc
    import vllm.model_executor.layers.quantization as qpkg
    setattr(qpkg, "native_codebook", nc)
    setattr(qpkg, "native_codebook_triton", tr)
    print(f"GPU: {torch.cuda.get_device_name(0)}  batch={BATCH} "
          f"(ceiling {nc._NC_OP_MAX_BATCH})\n")

    ok = True

    calls, fb, shp = run_case(nc, tr, "switch off, identity indices",
                              switch=False)
    ok &= calls["expand"] == 3 and calls["fused"] == 0 and not fb and shp

    calls, fb, shp = run_case(nc, tr, "switch on, identity indices",
                              switch=True)
    ok &= calls["fused"] == 3 and calls["expand"] == 0 and not fb and shp

    calls, fb, shp = run_case(nc, tr, "switch on, non-identity indices",
                              switch=True, permute=True)
    ok &= (calls["fused"] == 0 and calls["expand"] == 3
           and fb.get("non-identity-block-indices") == 1 and shp)

    calls, fb, shp = run_case(nc, tr, "switch on, dense blocks retained",
                              switch=True, dense=True)
    ok &= (calls["fused"] == 0 and calls["expand"] == 1
           and fb.get("dense-blocks-retained") == 1 and shp)

    print(f"\n{'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
