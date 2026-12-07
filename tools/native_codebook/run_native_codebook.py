#!/usr/bin/env python3
# Run a native_codebook checkpoint through the patched vLLM (TP=1 only).
# TP>1 is not validated: o_proj/down_proj are row-parallel but the basis vectors act on the full input dim.
import argparse
import os

p = argparse.ArgumentParser()
p.add_argument('--model', required=True, help='converted HF-style directory')
p.add_argument('--gpu', default='2', help='CUDA_VISIBLE_DEVICES, a single idle card')
p.add_argument('--prompt', action='append', default=None)
p.add_argument('--max-tokens', type=int, default=16)
p.add_argument('--max-model-len', type=int, default=128)
p.add_argument('--gpu-mem-util', type=float, default=0.85)
p.add_argument('--enforce-eager', action='store_true',
               help='disable CUDA graphs; costs 1.7-3x on decode')
args = p.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')

import warnings

warnings.simplefilter('always')  # surfaces the 'Triton path failed' fallback warning

from vllm import LLM, SamplingParams

llm = LLM(
    model=args.model,
    quantization='native_codebook',  # optional: config.json already declares it
    dtype='bfloat16',
    tensor_parallel_size=1,
    enforce_eager=args.enforce_eager,
    enable_prefix_caching=False,
    max_model_len=args.max_model_len,
    gpu_memory_utilization=args.gpu_mem_util,
    trust_remote_code=True,
)
prompts = args.prompt or ['The capital of France is']
sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
for prompt, out in zip(prompts, llm.generate(prompts, sp)):
    o = out.outputs[0]
    print('prompt :', repr(prompt))
    print('tokens :', list(o.token_ids))
    print('text   :', repr(o.text))
