#!/usr/bin/env python3
'''Fallback check for the v3 paths (task 3.3); needs a CUDA device.

Injects one exception into the grouped-launch path of a fused layer and into
the split-K path of a standalone projection. Each case must emit exactly one
warning and return a result bitwise equal to the reconstruction path.
The repo sources are loaded in-process; the installed package is not touched.

Usage: verify_v3_fallback.py
'''

import importlib.util
import pathlib
import sys
import types
import warnings

import torch

if not torch.cuda.is_available():
    raise SystemExit('SKIP: Triton kernel requires CUDA')

def _source_dir():
    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / 'vllm',
                 here.parents[2] / 'vllm' / 'vllm'):
        q = base / 'model_executor' / 'layers' / 'quantization' / 'native_codebook.py'
        if q.exists():
            return q.parent
    raise SystemExit(f'cannot locate native_codebook.py from {here}')


SRC = _source_dir()
PKG = 'vllm.model_executor.layers.quantization'

import vllm.model_executor.layers.quantization as qpkg  # noqa: E402

for name in ('native_codebook_triton', 'native_codebook'):
    spec = importlib.util.spec_from_file_location(f'{PKG}.{name}', SRC / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f'{PKG}.{name}'] = mod
    spec.loader.exec_module(mod)
    setattr(qpkg, name, mod)

nc = sys.modules[f'{PKG}.native_codebook']
tr = sys.modules[f'{PKG}.native_codebook_triton']
assert pathlib.Path(nc.__file__).resolve() == SRC / 'native_codebook.py'
method = nc.NativeCodebookLinearMethod(nc.NativeCodebookConfig.from_config({}))
DEV = 'cuda'
torch.manual_seed(0)


def add_coded(layer, prefix, out, nc_blocks, K):
    setattr(layer, f'{prefix}codes', torch.randint(
        0, K, (out, nc_blocks, 2), dtype=torch.uint8, device=DEV))
    setattr(layer, f'{prefix}codebooks', (torch.randn(
        nc_blocks, 2, K, 8, device=DEV) * 0.1).to(torch.bfloat16))
    setattr(layer, f'{prefix}scales', (torch.rand(
        out, device=DEV) + 0.5).to(torch.bfloat16))
    setattr(layer, f'{prefix}coded_block_indices', torch.arange(
        nc_blocks, dtype=torch.int32, device=DEV))


def fused_layer():
    layer = types.SimpleNamespace(prefix='model.layers.0.self_attn.qkv_proj')
    sizes = [64, 32, 32]
    for s, out in zip(['q', 'k', 'v'], sizes):
        add_coded(layer, f'{s}_', out, 640, 128)
    layer._nc_shard_names = ['q', 'k', 'v']
    layer._nc_output_partition_sizes = sizes
    layer._nc_total_out = sum(sizes)
    method._build_fused_groups(layer)
    return layer, 640 * 8


def standalone_layer():
    layer = types.SimpleNamespace(prefix='model.layers.0.mlp.down_proj')
    add_coded(layer, '', 64, 3200, 256)
    method._build_standalone_group(layer)
    return layer, 3200 * 8


def apply_pt(layer, x):
    layer._force_pt_path = True
    try:
        return method.apply(layer, x)
    finally:
        layer._force_pt_path = False


def boom(*args, **kwargs):
    raise RuntimeError('injected failure')


def check(label, layer, in_features, target):
    x = torch.randn(1, in_features, device=DEV).to(torch.bfloat16)
    ref = apply_pt(layer, x)
    fast = method.apply(layer, x)
    unit_diff = (fast.float() - ref.float()).abs().max().item()
    print(f'{label}: optimized vs reconstruction max abs diff {unit_diff:.4f}')

    original = getattr(tr, target)
    setattr(tr, target, boom)
    nc._TRITON_FALLBACK_WARNED = False
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            out1 = method.apply(layer, x)
            out2 = method.apply(layer, x)
    finally:
        setattr(tr, target, original)
    hits = [w for w in caught if 'Triton path failed' in str(w.message)]
    print(f'{label}: warnings emitted over two failing calls: {len(hits)}')
    assert len(hits) == 1, (label, [str(w.message) for w in caught])
    assert torch.equal(out1, ref) and torch.equal(out2, ref), label
    print(f'{label}: fallback output bitwise equal to reconstruction path')


layer, n = fused_layer()
check('fused qkv (grouped launch)', layer, n, 'native_codebook_fused_forward')
layer, n = standalone_layer()
check('standalone down_proj (split-K)', layer, n, 'native_codebook_group_gemv')
print('v3 fallback checks passed')
