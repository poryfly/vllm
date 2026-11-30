#!/usr/bin/env python3
'''Greedy-generation check that runs the repo sources of native_codebook*.py.

The installed vllm package is not modified: the two modules are loaded from
the source tree in-process and replace the installed ones before the engine
is built (VLLM_ENABLE_V1_MULTIPROCESSING=0 keeps everything in one process).

Usage: run_native_codebook_local.py --model DIR [--gpu 0] [--max-tokens 16]
[--baseline 12095,13,...]  # token ids to compare against, element by element
'''

import argparse
import importlib.util
import os
import pathlib
import sys

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--gpu', default='0')
p.add_argument('--prompt', default='The capital of France is')
p.add_argument('--max-tokens', type=int, default=16)
p.add_argument('--max-model-len', type=int, default=128)
p.add_argument('--gpu-mem-util', type=float, default=0.85)
p.add_argument('--baseline', default=None)
args = p.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')

import warnings  # noqa: E402

warnings.simplefilter('always')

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
cls = qpkg.get_quantization_config('native_codebook')
assert pathlib.Path(sys.modules[cls.__module__].__file__).resolve() == (
    SRC / 'native_codebook.py'
), f'installed module still active: {sys.modules[cls.__module__].__file__}'
assert hasattr(nc.NativeCodebookLinearMethod, '_build_fused_groups')
print('using repo sources:', SRC)

from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(
    model=args.model,
    quantization='native_codebook',
    dtype='bfloat16',
    tensor_parallel_size=1,
    enforce_eager=True,
    enable_prefix_caching=False,
    max_model_len=args.max_model_len,
    gpu_memory_utilization=args.gpu_mem_util,
    trust_remote_code=True,
)
sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
out = llm.generate([args.prompt], sp)[0].outputs[0]
tokens = list(out.token_ids)
print('prompt :', repr(args.prompt))
print('tokens :', tokens)
print('text   :', repr(out.text))
print('triton fallback warned:', nc._TRITON_FALLBACK_WARNED)

if args.baseline:
    base = [int(t) for t in args.baseline.split(',')]
    same = len(base) == len(tokens) and all(a == b for a, b in zip(base, tokens))
    print(f'baseline compare ({len(base)} ids, element by element):',
          'IDENTICAL' if same else 'DIFFERENT')
    if not same:
        for i, (a, b) in enumerate(zip(base, tokens)):
            if a != b:
                print(f'  first difference at step {i}: baseline {a} vs v3 {b}')
                break
    sys.exit(0 if same else 1)
