#!/usr/bin/env python3
'''Profile a single decode (batch=1) launch of the v3 grouped kernel.

Allows `ncu` to attribute DRAM bytes per launch to `_nc_group_kernel` (v3).

Usage:
  ncu --kernel-name-base demangled --launch-count 1 \
      --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct \
      python tools/native_codebook/profile_decode_launch.py \
          models/qwen3-32b-native-codebook-hf 40 down_proj
'''

import importlib.util
import json
import pathlib
import sys
import types

import torch
from safetensors import safe_open

if not torch.cuda.is_available():
    raise SystemExit('SKIP: requires CUDA')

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

model_dir = pathlib.Path(sys.argv[1])
layer_idx = sys.argv[2]
proj = sys.argv[3]
version = sys.argv[4] if len(sys.argv) > 4 else 'v3'

cfg = json.load(open(model_dir / 'config.json'))
meta = cfg['quantization_config']['layers'][layer_idx][proj]
weight_map = json.load(open(model_dir / 'model.safetensors.index.json'))['weight_map']

if proj in ('gate_proj', 'up_proj'):
    shards = ['gate', 'up']
    metas = {
        'gate': cfg['quantization_config']['layers'][layer_idx]['gate_proj'],
        'up': cfg['quantization_config']['layers'][layer_idx]['up_proj'],
    }
    prefix = f'model.layers.{layer_idx}.mlp.'
else:
    shards = ['']
    metas = {'': meta}
    prefix = f'model.layers.{layer_idx}.mlp.'

names = ('codes', 'codebooks', 'scales', 'coded_block_indices',
         'dense_values', 'dense_block_indices')

layer = types.SimpleNamespace()
in_blocks = 0
for s in shards:
    sm = metas[s]
    hf = {'': proj, 'gate': 'gate_proj', 'up': 'up_proj'}[s]
    p = f'{prefix}{hf}.'
    for name in names:
        key = p + name
        if key not in weight_map:
            continue
        with safe_open(str(model_dir / weight_map[key]), framework='pt', device=DEV) as f:
            setattr(layer, f'{s}_{name}', f.get_tensor(key))
    in_blocks = max(in_blocks,
                    getattr(layer, f'{s}_codes').shape[1]
                    + (getattr(layer, f'{s}_dense_block_indices', None).shape[0]
                       if getattr(layer, f'{s}_dense_block_indices', None) is not None
                       else 0))

layer.in_features = in_blocks * 8
layer._nc_shard_names = shards
layer._nc_output_partition_sizes = [getattr(layer, f'{s}_codes').shape[0] for s in shards]
layer._nc_total_out = sum(layer._nc_output_partition_sizes)
method._build_fused_groups(layer)

g = layer._nc_groups[0]
num_coded = g['num_coded_blocks']
split = tr.pick_split(num_coded, 1)
print(f'proj={proj} version={version} num_coded={num_coded} K={g["K"]} '
      f'total_rows={g["total_rows"]} split={split} in_features={layer.in_features}')

torch.manual_seed(0)
x = torch.randn(1, layer.in_features, device=DEV).to(torch.bfloat16).contiguous()
out = torch.empty(1, layer._nc_total_out, device=DEV, dtype=torch.bfloat16)

if version == 'v4':
    raise SystemExit('v4 block-major kernel was removed; use the v3 path')
for _ in range(3):
    tr.native_codebook_group_gemv(x, g, out, split)
torch.cuda.synchronize()
tr.native_codebook_group_gemv(x, g, out, split)
torch.cuda.synchronize()
print('done', out[0, :3].tolist())
