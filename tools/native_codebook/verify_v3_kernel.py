#!/usr/bin/env python3
'''Numerical checks for the v3 kernels (tasks 2.1-2.4); needs a CUDA device.

Usage: verify_v3_kernel.py
Ratios are max abs error divided by one bf16 unit at the largest output.
'''

import importlib.util
import math
import pathlib
import sys
import types

import torch

if not torch.cuda.is_available():
    raise SystemExit('SKIP: Triton kernel requires CUDA')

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
torch.manual_seed(0)


def make_layer(spec):
    layer = types.SimpleNamespace()
    in_blocks = max(nc + nd for _, kind, _, _, nc, nd in spec if kind == 'c')
    layer.in_features = in_blocks * 8
    for s, kind, out, K, nc, nd in spec:
        if kind == 'd':
            w = torch.randn(out, layer.in_features, device=DEV) * 0.05
            setattr(layer, f'{s}_weight', w.to(torch.bfloat16))
            continue
        perm = torch.randperm(in_blocks)
        coded = perm[:nc].sort().values.to(torch.int32).to(DEV)
        codes = torch.randint(0, K, (out, nc, 2), dtype=torch.uint8, device=DEV)
        books = (torch.randn(nc, 2, K, 8, device=DEV) * 0.1).to(torch.bfloat16)
        scales = (torch.rand(out, device=DEV) + 0.5).to(torch.bfloat16)
        setattr(layer, f'{s}_codes', codes)
        setattr(layer, f'{s}_codebooks', books)
        setattr(layer, f'{s}_scales', scales)
        setattr(layer, f'{s}_coded_block_indices', coded)
        if nd:
            dense = perm[nc:nc + nd].sort().values.to(torch.int32).to(DEV)
            dv = (torch.randn(out, nd * 8, device=DEV) * 0.1).to(torch.bfloat16)
            setattr(layer, f'{s}_dense_values', dv)
            setattr(layer, f'{s}_dense_block_indices', dense)
    layer._nc_shard_names = [t[0] for t in spec]
    layer._nc_output_partition_sizes = [t[2] for t in spec]
    layer._nc_total_out = sum(layer._nc_output_partition_sizes)
    method._build_fused_groups(layer)
    return layer


def rand_x(layer, batch):
    x = torch.randn(batch, layer.in_features, device=DEV)
    return x.to(torch.bfloat16).contiguous()


def shard_view(layer, s):
    return types.SimpleNamespace(
        codes=getattr(layer, f'{s}_codes'),
        codebooks=getattr(layer, f'{s}_codebooks'),
        scales=getattr(layer, f'{s}_scales'),
        coded_block_indices=getattr(layer, f'{s}_coded_block_indices'),
        dense_values=getattr(layer, f'{s}_dense_values', None),
        dense_block_indices=getattr(layer, f'{s}_dense_block_indices', None),
    )


def ref_layer(layer, x):
    cols = []
    for s in layer._nc_shard_names:
        if hasattr(layer, f'{s}_weight'):
            w = getattr(layer, f'{s}_weight').float()
        else:
            w = nc_mod._reconstruct_weight(
                shard_view(layer, s), '', None, None, torch.float32
            )
        cols.append(x.float() @ w.t())
    return torch.cat(cols, dim=1)


def run(layer, x, split):
    out = torch.empty(
        x.shape[0], layer._nc_total_out, device=DEV, dtype=torch.bfloat16
    )
    for g in layer._nc_groups:
        tr.native_codebook_group_gemv(x, g, out, split)
    for s, c0, c1 in layer._nc_dense_shards:
        w = getattr(layer, f'{s}_weight')
        out[:, c0:c1] = torch.nn.functional.linear(x, w)
    return out


def run_production(layer, x):
    dense = [
        (getattr(layer, f'{s}_weight'), c0, c1)
        for s, c0, c1 in layer._nc_dense_shards
    ]
    return tr.native_codebook_fused_forward(
        x, x, layer._nc_groups, dense, layer._nc_total_out, True
    )


def old_kernel_equal(layer, x, new_out):
    for s in layer._nc_shard_names:
        if hasattr(layer, f'{s}_weight'):
            continue
        v = shard_view(layer, s)
        old = tr.native_codebook_gemv(
            x, v.codes, v.codebooks, v.scales, v.coded_block_indices,
            v.dense_values, v.dense_block_indices, None, 'identity',
        )
        c0, c1 = layer._nc_col_ranges[s]
        if not torch.equal(old, new_out[:, c0:c1]):
            return False
    return True


def bf16_unit(ref):
    return 2.0 ** (math.floor(math.log2(ref.abs().max().item())) - 7)


def ratio(got, ref):
    return (got.float() - ref).abs().max().item() / bf16_unit(ref)


print('== task 2.3: SPLIT selection ==')
for nb in (201, 640, 1024, 3200):
    print(f'  blocks={nb:>5}  batch=1 -> SPLIT={tr.pick_split(nb, 1)}  '
          f'batch=16 -> SPLIT={tr.pick_split(nb, 16)}')
assert tr.pick_split(640, 1) == 1
assert tr.pick_split(1024, 1) == 2
assert tr.pick_split(3200, 1) == 8
assert all(tr.pick_split(n, 16) == 1 for n in (201, 640, 1024, 3200))

CASES = [
    ('K128 qkv merged, 640 blocks',
     [('q', 'c', 64, 128, 640, 0), ('k', 'c', 32, 128, 640, 0),
      ('v', 'c', 32, 128, 640, 0)]),
    ('K256 down-like, 3200 blocks', [('d', 'c', 64, 256, 3200, 0)]),
    ('K256 gate + mixed up 201+439',
     [('gate', 'c', 64, 256, 640, 0), ('up', 'c', 64, 256, 201, 439)]),
    ('K128 mixed 201+439', [('m', 'c', 48, 128, 201, 439)]),
    ('q256 k128 v256 (q,v merged)',
     [('q', 'c', 64, 256, 640, 0), ('k', 'c', 32, 128, 640, 0),
      ('v', 'c', 32, 256, 640, 0)]),
    ('coded q + dense k,v',
     [('q', 'c', 64, 256, 640, 0), ('k', 'd', 32, 0, 0, 0),
      ('v', 'd', 32, 0, 0, 0)]),
]

for tag, spec in CASES:
    layer = make_layer(spec)
    plan = [g['shards'] for g in layer._nc_groups]
    print(f'== {tag}  groups={plan} ==')
    x = rand_x(layer, 1)
    ref = ref_layer(layer, x)
    unit = bf16_unit(ref)
    outs = {}
    for split in (1, 8):
        outs[split] = run(layer, x, split)
        r = ratio(outs[split], ref)
        print(f'  SPLIT={split}: max_err/bf16_unit = {r:.3f}')
        assert r <= 1.0, (tag, split, r)
    again = [run(layer, x, 8) for _ in range(3)]
    assert all(torch.equal(a, outs[8]) for a in again), (tag, 'not deterministic')
    print('  SPLIT=8 three repeated runs: bitwise identical')
    d = (outs[1].float() - outs[8].float()).abs().max().item() / unit
    print(f'  SPLIT=1 vs SPLIT=8 max diff / bf16_unit = {d:.3f}')
    assert d <= 1.0, (tag, d)
    same = old_kernel_equal(layer, x, outs[1])
    print(f'  SPLIT=1 vs previous kernel bitwise equal: {same}')
    assert same, (tag, 'differs from previous kernel')
    r = ratio(run_production(layer, x), ref)
    print(f'  production forward (auto SPLIT): max_err/bf16_unit = {r:.3f}')
    assert r <= 1.0, (tag, 'production', r)
    if len(spec) > 1 or spec[0][4] < 1000:
        x16 = rand_x(layer, 16)
        r16 = ratio(run(layer, x16, None), ref_layer(layer, x16))
        print(f'  batch=16 (SPLIT forced to 1): max_err/bf16_unit = {r16:.3f}')
        assert r16 <= 1.0, (tag, 'batch16', r16)

print('all v3 kernel checks passed')
