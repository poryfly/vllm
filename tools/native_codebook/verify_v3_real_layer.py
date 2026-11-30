#!/usr/bin/env python3
'''Real-weight check of the v3 kernel on a mixed projection (task 2.4).

Usage: verify_v3_real_layer.py <converted_model_dir> [layer] [proj]
Compares SPLIT=1 and SPLIT=8 on the real tensors of one projection against the
reconstruction reference, in bf16 units of the largest output.
'''

import importlib.util
import json
import math
import pathlib
import sys
import types

import torch
from safetensors import safe_open

if not torch.cuda.is_available():
    raise SystemExit('SKIP: Triton kernel requires CUDA')

model_dir = pathlib.Path(sys.argv[1])
layer_idx = sys.argv[2] if len(sys.argv) > 2 else '40'
proj = sys.argv[3] if len(sys.argv) > 3 else 'up_proj'
DEV = 'cuda'
def _source_dir():
    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / 'vllm',
                 here.parents[2] / 'vllm' / 'vllm'):
        q = base / 'model_executor' / 'layers' / 'quantization' / 'native_codebook.py'
        if q.exists():
            return q.parent
    raise SystemExit(f'cannot locate native_codebook.py from {here}')


_Q = _source_dir()


def _load(alias, filename):
    spec = importlib.util.spec_from_file_location(alias, _Q / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


nc_mod = _load('nc_src', 'native_codebook.py')
tr = _load('nc_triton_src', 'native_codebook_triton.py')
method = nc_mod.NativeCodebookLinearMethod(
    nc_mod.NativeCodebookConfig.from_config({})
)

cfg = json.load(open(model_dir / 'config.json'))
meta = cfg['quantization_config']['layers'][layer_idx][proj]
print('metadata:', meta)
assert meta['mode'] == 'mixed', 'expected a mixed projection'
weight_map = json.load(open(model_dir / 'model.safetensors.index.json'))['weight_map']
prefix = f'model.layers.{layer_idx}.mlp.{proj}.'
names = ('codes', 'codebooks', 'scales', 'coded_block_indices',
         'dense_values', 'dense_block_indices')
t = {}
for name in names:
    key = prefix + name
    with safe_open(str(model_dir / weight_map[key]), framework='pt', device=DEV) as f:
        t[name] = f.get_tensor(key)
    print(f'  {name:<22} {tuple(t[name].shape)} {t[name].dtype}')

out_rows = t['codes'].shape[0]
in_features = (meta['num_coded_blocks'] + meta['num_dense_blocks']) * 8
layer = types.SimpleNamespace()
for name in names:
    setattr(layer, f'x_{name}', t[name])
layer._nc_shard_names = ['x']
layer._nc_output_partition_sizes = [out_rows]
layer._nc_total_out = out_rows
method._build_fused_groups(layer)
assert len(layer._nc_groups) == 1
g = layer._nc_groups[0]

torch.manual_seed(0)
x = torch.randn(1, in_features, device=DEV).to(torch.bfloat16).contiguous()
view = types.SimpleNamespace(**t)
w = nc_mod._reconstruct_weight(view, '', None, None, torch.float32)
ref = x.float() @ w.t()
del w
unit = 2.0 ** (math.floor(math.log2(ref.abs().max().item())) - 7)


def run(split):
    out = torch.empty(1, out_rows, device=DEV, dtype=torch.bfloat16)
    tr.native_codebook_group_gemv(x, g, out, split)
    return out


outs = {}
for split in (1, 8):
    outs[split] = run(split)
    r = (outs[split].float() - ref).abs().max().item() / unit
    print(f'SPLIT={split}: max_err/bf16_unit = {r:.3f}')
    assert r <= 1.0, (split, r)
assert all(torch.equal(run(8), outs[8]) for _ in range(3)), 'not deterministic'
print('SPLIT=8 three repeated runs: bitwise identical')
d = (outs[1].float() - outs[8].float()).abs().max().item() / unit
print(f'SPLIT=1 vs SPLIT=8 max diff / bf16_unit = {d:.3f}')
assert d <= 1.0, d
print('real-layer check passed')
