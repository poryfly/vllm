#!/usr/bin/env python3
'''Check v3 launch-group planning (tasks 1.1-1.3); runs on CPU/meta tensors.

Usage: verify_v3_grouping.py <converted_model_dir>
'''

import json
import sys
import types

import torch
import torch.nn as nn

import importlib.util
import pathlib

def _source_dir():
    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / 'vllm',
                 here.parents[2] / 'vllm' / 'vllm'):
        q = base / 'model_executor' / 'layers' / 'quantization' / 'native_codebook.py'
        if q.exists():
            return q.parent
    raise SystemExit(f'cannot locate native_codebook.py from {here}')


_SRC = _source_dir() / 'native_codebook.py'
_spec = importlib.util.spec_from_file_location('nc_src', _SRC)
_nc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_nc)
_FUSED_PROJS = _nc._FUSED_PROJS
_HF_PROJ_NAME = _nc._HF_PROJ_NAME
NativeCodebookConfig = _nc.NativeCodebookConfig
NativeCodebookLinearMethod = _nc.NativeCodebookLinearMethod
_reconstruct_weight = _nc._reconstruct_weight

model_dir = sys.argv[1]
cfg = json.load(open(f'{model_dir}/config.json'))
# Multimodal wrappers (e.g. nc05) nest the LM config under `text_config`
# while quantization_config stays at the top level.
qc = NativeCodebookConfig.from_config(cfg['quantization_config'])
cfg = cfg.get('text_config', cfg)
method = NativeCodebookLinearMethod(qc)
hidden = cfg['hidden_size']
head_dim = cfg.get('head_dim') or hidden // cfg['num_attention_heads']
q_out = cfg['num_attention_heads'] * head_dim
kv_out = cfg['num_key_value_heads'] * head_dim
inter = cfg['intermediate_size']
n_layers = cfg['num_hidden_layers']
SIZES = {'qkv_proj': [q_out, kv_out, kv_out], 'gate_up_proj': [inter, inter]}


def meta(*shape, dtype=torch.bfloat16):
    return torch.empty(*shape, dtype=dtype, device='meta')


def make_layer(idx, fused):
    layer = nn.Module()
    shards = _FUSED_PROJS[fused]
    sizes = SIZES[fused]
    for shard, out in zip(shards, sizes):
        m = qc.layers[str(idx)][_HF_PROJ_NAME[shard]]
        if m.get('mode', 'dense') == 'dense':
            setattr(layer, f'{shard}_weight', meta(out, hidden))
            continue
        K, nc = m['codebook_size'], m['num_coded_blocks']
        nd = m.get('num_dense_blocks', 0)
        setattr(layer, f'{shard}_codes', meta(out, nc, 2, dtype=torch.uint8))
        setattr(layer, f'{shard}_codebooks', meta(nc, 2, K, 8))
        setattr(layer, f'{shard}_scales', meta(out))
        setattr(layer, f'{shard}_coded_block_indices', meta(nc, dtype=torch.int32))
        if nd:
            setattr(layer, f'{shard}_dense_values', meta(out, nd * 8))
            setattr(layer, f'{shard}_dense_block_indices', meta(nd, dtype=torch.int32))
    layer._nc_shard_names = shards
    layer._nc_output_partition_sizes = list(sizes)
    layer._nc_total_out = sum(sizes)
    method._build_fused_groups(layer)
    return layer


print('== task 1.1: grouping plan ==')
for idx in (0, 5, 40, 51):
    for fused in _FUSED_PROJS:
        layer = make_layer(idx, fused)
        plan = [(g['shards'], g['signature']) for g in layer._nc_groups]
        dense = [d[0] for d in layer._nc_dense_shards]
        print(f'layer {idx:>2} {fused:<13} groups={plan} dense={dense}')

assert [g['shards'] for g in make_layer(5, 'qkv_proj')._nc_groups] == [['q', 'k', 'v']]
assert [g['shards'] for g in make_layer(40, 'qkv_proj')._nc_groups] == [['q']]
for fused in _FUSED_PROJS:
    assert make_layer(51, fused)._nc_groups == []
print('task 1.1 assertions passed')

print('== tasks 1.2 / 1.3: shapes and column ranges on all layers ==')
n_groups = 0
for idx in range(n_layers):
    for fused in _FUSED_PROJS:
        layer = make_layer(idx, fused)
        total = layer._nc_total_out
        expect = {}
        cur = 0
        for s, sz in zip(_FUSED_PROJS[fused], SIZES[fused]):
            expect[s] = (cur, cur + sz)
            cur += sz
        spans = []
        for g in layer._nc_groups:
            n_groups += 1
            sizes = [c1 - c0 for c0, c1 in g['col_ranges']]
            assert g['codes'].shape[0] == sum(sizes) == g['total_rows']
            assert g['scales'].shape[0] == sum(sizes)
            assert g['codebooks'].shape[0] == g['num_shards'] * g['num_coded_blocks']
            for s, r in zip(g['shards'], g['col_ranges']):
                assert r == expect[s], (idx, fused, s, r, expect[s])
            spans += g['col_ranges']
        spans += [(c0, c1) for _, c0, c1 in layer._nc_dense_shards]
        spans.sort()
        cursor = 0
        for c0, c1 in spans:
            assert c0 == cursor, (idx, fused, spans)
            cursor = c1
        assert cursor == total, (idx, fused, cursor, total)
print(f'checked {n_layers} layers, {n_groups} groups: rows, blocks and column ranges consistent')


def synthetic():
    torch.manual_seed(0)
    layer = nn.Module()
    sizes = [16, 8, 8]
    K, nc = 16, 4
    for s, out in zip(['q', 'k', 'v'], sizes):
        setattr(layer, f'{s}_codes', torch.randint(0, K, (out, nc, 2), dtype=torch.uint8))
        setattr(layer, f'{s}_codebooks', torch.randn(nc, 2, K, 8, dtype=torch.bfloat16))
        setattr(layer, f'{s}_scales', torch.randn(out, dtype=torch.bfloat16))
        setattr(layer, f'{s}_coded_block_indices', torch.arange(nc, dtype=torch.int32))
    layer._nc_shard_names = ['q', 'k', 'v']
    layer._nc_output_partition_sizes = sizes
    layer._nc_total_out = sum(sizes)
    method._build_fused_groups(layer)
    assert len(layer._nc_groups) == 1
    g = layer._nc_groups[0]
    worst = 0.0
    for i, s in enumerate(g['shards']):
        r0, r1 = int(g['row_offsets'][i]), int(g['row_ends'][i])
        b0 = int(g['blk_bases'][i])
        view = types.SimpleNamespace(
            codes=g['codes'][r0:r1],
            codebooks=g['codebooks'][b0:b0 + nc],
            scales=g['scales'][r0:r1],
            coded_block_indices=g['coded_block_indices'][b0:b0 + nc],
        )
        w_group = _reconstruct_weight(view, '', None, None, torch.bfloat16)
        w_single = _reconstruct_weight(layer, f'{s}_', None, None, torch.bfloat16)
        worst = max(worst, (w_group.float() - w_single.float()).abs().max().item())
    return worst


err = synthetic()
print(f'task 1.2 group-vs-single reconstruction max error: {err}')
assert err == 0.0
print('v3 grouping checks passed')
