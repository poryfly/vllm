#!/usr/bin/env python3
"""Per-kernel decode breakdown for native codebook models.

Uses torch.profiler, which records kernel durations passively: unlike ncu it
does not replay the kernel or flush caches between passes, so the distribution
reflects the state real serving sees. (ncu's default cache flush inflates
memory-bound gathers by more than 10x on this codebase.)

CUDA graphs are disabled here on purpose: under graph replay the individual
kernels are not separately attributable. Kernel GPU time is therefore an
eager-mode measurement; compare it against graph-mode TPOT, which brackets the
scheduler gaps graph capture removes.

Usage:
  python profile_kernel_breakdown.py --model models/qwen3.8-27b-native-codebook-hf
"""

import argparse
import json
import os
import re

# The profiler runs in this process; under the default multiprocessing mode the
# engine lives in a child process and no kernels are attributed here.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch


BUCKETS = [
    ("gemv_codebook", r"_nc_group_kernel|_nc_gemv_kernel|_nc_reduce_kernel"),
    ("gemm", r"nvjet|cublas|cutlass|gemm|sgemm|matmul"),
    ("attention_gdn", r"attention|gdn|mamba|conv|flash|delta_rule"),
    ("norm_act_rope", r"rms_norm|norm|silu|gelu|rotary|rope|act_and_mul"),
    ("copy_cast_cat", r"copy|cast|cat|contiguous|elementwise|fill|memset"),
    ("embedding", r"embedding|index_select|gather"),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=512)
    p.add_argument("--json-out", default=None)
    return p.parse_args()


def bucket_of(key: str) -> str:
    for name, pat in BUCKETS:
        if re.search(pat, key, re.I):
            return name
    return "other"


def main():
    args = parse_args()
    from vllm import LLM, SamplingParams
    from torch.profiler import ProfilerActivity, profile

    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
              enforce_eager=True, enable_prefix_caching=False,
              max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
              gpu_memory_utilization=args.gpu_mem_util, trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=args.tokens, ignore_eos=True)
    for _ in range(2):
        llm.generate([args.prompt], sp)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        llm.generate([args.prompt], sp)
        torch.cuda.synchronize()

    events = [e for e in prof.key_averages() if e.device_time_total > 0]
    total = sum(e.device_time_total for e in events)
    per_tok = args.tokens

    agg = {}
    calls = {}
    for e in events:
        b = bucket_of(e.key)
        agg[b] = agg.get(b, 0.0) + e.device_time_total
        calls[b] = calls.get(b, 0) + e.count

    result = {
        "model": args.model,
        "tokens": per_tok,
        "gpu_ms_per_token": total / per_tok / 1e3,
        "buckets": {k: {"ms_per_token": v / per_tok / 1e3,
                        "calls_per_token": calls[k] / per_tok,
                        "pct": 100.0 * v / total}
                    for k, v in agg.items()},
        "top_kernels": [
            {"ms_per_token": e.device_time_total / per_tok / 1e3,
             "calls_per_token": e.count / per_tok,
             "pct": 100.0 * e.device_time_total / total,
             "name": e.key[:80]}
            for e in sorted(events, key=lambda x: -x.device_time_total)[:12]
        ],
    }

    print(f"\n=== {args.model} ===")
    print(f"GPU time {result['gpu_ms_per_token']:.2f} ms/token "
          f"({per_tok} tokens, eager)")
    print(f"{'bucket':18} {'ms/token':>9} {'pct':>6} {'calls/tok':>10}")
    for k, v in sorted(result["buckets"].items(), key=lambda x: -x[1]["ms_per_token"]):
        print(f"{k:18} {v['ms_per_token']:9.2f} {v['pct']:6.1f} "
              f"{v['calls_per_token']:10.0f}")
    print("top kernels:")
    for k in result["top_kernels"][:8]:
        print(f"  {k['ms_per_token']:7.2f} ms {k['pct']:5.1f}% "
              f"x{k['calls_per_token']:.0f}  {k['name']}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
