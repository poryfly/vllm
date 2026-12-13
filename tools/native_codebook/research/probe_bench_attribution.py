#!/usr/bin/env python3
"""Attribution of the real throughput benchmark, with reconciliation.

Built to satisfy docs/native_codebook_perf_methodology.md. The load must be the
benchmark's own load, so prompts come from the repo's RandomDataset with the
same parameters the bench was given (100 x 512 in / 64 out).

Two arms, because the prefill/decode split cannot be read off a single run:

  out=1   prefill only (the first output token is emitted by prefill)
  out=64  the benchmark, with 63 decode steps per request

Invariants printed and checked (methodology B1):
  1. sum(kernel) / wall            -> GPU duty cycle, must be plausible
  2. buckets sum to the kernel total
  3. FLOPs / time <= measured peak

Cross-checks that catch workload mistakes (methodology A1):
  - expand kernel launches / 107 coded projections = number of layer passes
  - when both arms have matching prefill and full graph replay is captured,
    decode passes = passes(out=64) - passes(out=1)

Usage:
  CUDA_VISIBLE_DEVICES=4 python probe_bench_attribution.py
"""

import argparse
import json
import os
import re
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch

# Measured on GPU 4 from probe_fused_tile_gemm.py (whole-layer steady state).
PEAK_TFLOPS = 137.0
# Exact, from the checkpoint: sum over all 456 linear layers of 2*out*in,
# with coded layers sized as codes[out, nc, 2] and in = nc*8.
GFLOP_PER_TOKEN = 48.97
N_CODED_PROJECTIONS = 107

BUCKETS = [
    ("nc_fused_gemm", r"_nc_fused_decode_gemm_kernel"),
    ("nc_expand", r"_nc_expand_kernel"),
    ("nc_gemv", r"_nc_group_kernel|_nc_gemv_kernel|_nc_reduce_kernel"),
    ("gemm", r"nvjet|cublasLt|cublas|cutlass|gemm|sgemm|matmul"),
    ("attention", r"attention|gdn|mamba|conv1d|flash|delta_rule|chunk"),
    ("norm_act_rope", r"rms_norm|norm|silu|gelu|rotary|rope|act_and_mul"),
    ("copy_cast_cat", r"copy|cast|cat|contiguous|elementwise|fill|memset|where"),
    ("embedding", r"embedding|index_select|gather"),
]


def bucket_of(name):
    for b, pat in BUCKETS:
        if re.search(pat, name, re.I):
            return b
    return "other"


def build_prompts(model_dir, n, input_len):
    """Use the benchmark's own dataset so the load is identical, not similar."""
    from vllm.benchmarks.datasets import RandomDataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    ds = RandomDataset(random_seed=0)
    samples = ds.sample(tok, num_requests=n, input_len=input_len,
                        output_len=64, no_oversample=True)
    # `prompt` is a string the dataset decoded and re-truncated so that the
    # re-encoded length matches the requested input_len.
    prompts = [s.prompt for s in samples]
    lens = [len(tok(p)["input_ids"]) for p in prompts]
    return prompts, lens


def build_llm(args):
    from vllm import LLM
    return LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
               enable_prefix_caching=False, max_model_len=args.max_model_len,
               max_num_seqs=args.max_num_seqs,
               gpu_memory_utilization=args.gpu_mem_util,
               trust_remote_code=True)


def run_arm(llm, prompts, max_tokens, profile_it):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens,
                        ignore_eos=True)
    for _ in range(2):
        llm.generate(prompts, sp)
    torch.cuda.synchronize()

    result = {}
    if profile_it:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            t0 = time.perf_counter()
            out = llm.generate(prompts, sp)
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
        ev = [e for e in prof.key_averages() if e.device_time_total > 0]
        total = sum(e.device_time_total for e in ev) / 1e3
        agg, calls = {}, {}
        for e in ev:
            b = bucket_of(e.key)
            agg[b] = agg.get(b, 0.0) + e.device_time_total / 1e3
            calls[b] = calls.get(b, 0) + e.count
        result.update(gpu_ms=total, buckets_ms=agg, calls=calls,
                      top=[(e.key[:60], e.device_time_total / 1e3, e.count)
                           for e in sorted(ev, key=lambda x: -x.device_time_total)[:8]])
    else:
        t0 = time.perf_counter()
        out = llm.generate(prompts, sp)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    result["wall_s"] = wall
    result["tokens"] = sum(len(o.outputs[0].token_ids) for o in out)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data3/xiongchenhui/qwen38-27b-nc03-hf")
    ap.add_argument("--prompts", type=int, default=100)
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--max-num-seqs", type=int, default=500)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    torch.cuda.init()
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"load fingerprint: prompts={args.prompts} input_len={args.input_len} "
          f"output_len=64 max_num_seqs={args.max_num_seqs} "
          f"max_model_len={args.max_model_len}")

    # Prefill chunk sizes, recorded at the Python dispatch layer. Decode runs
    # inside CUDA graphs and will not appear here per step; that is expected
    # and is itself a cross-check (chunks should be few and large).
    import vllm.model_executor.layers.quantization.native_codebook as ncm
    chunks = []
    orig = ncm._nc_prefill_fused

    def spy(x2d, x_t, out, *a, **kw):
        chunks.append(int(x2d.size(0)))
        return orig(x2d, x_t, out, *a, **kw)

    ncm._nc_prefill_fused = spy
    try:
        prompts, lens = build_prompts(args.model, args.prompts, args.input_len)
        print(f"prompt token lens: min/median/max = "
              f"{min(lens)}/{sorted(lens)[len(lens)//2]}/{max(lens)}, "
              f"total = {sum(lens)}")
        llm = build_llm(args)

        chunks.clear()
        r1 = run_arm(llm, prompts, 1, True)
        chunks_1 = sorted(chunks)
        chunks.clear()
        r64 = run_arm(llm, prompts, 64, True)
        chunks_64 = sorted(chunks)
    finally:
        ncm._nc_prefill_fused = orig

    dec_steps = r64["tokens"] // args.prompts      # tokens per request

    print(f"\n=== arm out=1  (prefill + 1 decode step) ===")
    print(f"  wall {r1['wall_s']:.2f}s  gpu {r1['gpu_ms']/1e3:.2f}s  "
          f"duty {100*r1['gpu_ms']/1e3/r1['wall_s']:.0f}%  tokens {r1['tokens']}")
    print(f"\n=== arm out=64 (the benchmark) ===")
    print(f"  wall {r64['wall_s']:.2f}s  gpu {r64['gpu_ms']/1e3:.2f}s  "
          f"duty {100*r64['gpu_ms']/1e3/r64['wall_s']:.0f}%  tokens {r64['tokens']}")

    print(f"\n=== reconcile (methodology B1) ===")
    prefill_tokens = sum(lens)
    dec_tokens = r64["tokens"] - prefill_tokens if r64["tokens"] > prefill_tokens else 0
    tot_tokens_64 = sum(lens) + r64["tokens"]
    fl_64 = tot_tokens_64 * GFLOP_PER_TOKEN / 1e3          # TFLOP
    print(f"  prefill tokens {prefill_tokens}  generated {r64['tokens']}  "
          f"total {tot_tokens_64}")
    print(f"  FLOPs {fl_64:.2f} TFLOP -> {fl_64/r64['wall_s']:.1f} TFLOP/s = "
          f"{100*fl_64/r64['wall_s']/PEAK_TFLOPS:.0f}% of {PEAK_TFLOPS}")

    dec_wall = (r64["wall_s"] - r1["wall_s"]) / max(1, dec_steps - 1)
    print(f"  differential decode step = ({r64['wall_s']:.2f} - "
          f"{r1['wall_s']:.2f}) / {dec_steps-1} = {1000*dec_wall:.1f} ms")

    print(f"\n=== prefill chunks (python dispatch, CUDA-graph decode invisible) ===")
    print(f"  out=1 : {len(chunks_1)} calls, sizes {sorted(set(chunks_1))}")
    print(f"  out=64: {len(chunks_64)} calls, sizes {sorted(set(chunks_64))}")

    exp1 = r1["calls"].get("nc_expand", 0)
    exp64 = r64["calls"].get("nc_expand", 0)
    passes1 = exp1 / N_CODED_PROJECTIONS
    passes64 = exp64 / N_CODED_PROJECTIONS
    print(f"\n=== launch-count cross-check (methodology A1) ===")
    print(f"  expand launches: out=1 {exp1} ({passes1:.1f} passes)  "
          f"out=64 {exp64} ({passes64:.1f} passes)")
    print(f"  implied decode steps = {passes64 - passes1 + 1:.1f}  "
          f"(expected {dec_steps})")

    print(f"\n=== buckets, out=64 (the benchmark) ===")
    tot = r64["gpu_ms"]
    print(f"  {'bucket':>16} {'ms':>9} {'pct':>6} {'calls':>9} {'us/call':>9}")
    for k, v in sorted(r64["buckets_ms"].items(), key=lambda x: -x[1]):
        c = r64["calls"].get(k, 0)
        print(f"  {k:>16} {v:9.1f} {100*v/tot:5.1f}% {c:9d} "
              f"{(1e3*v/c if c else 0):9.1f}")

    print(f"\n=== buckets, out=1 (prefill-dominated) ===")
    tot1 = r1["gpu_ms"]
    for k, v in sorted(r1["buckets_ms"].items(), key=lambda x: -x[1]):
        c = r1["calls"].get(k, 0)
        print(f"  {k:>16} {v:9.1f} {100*v/tot1:5.1f}% {c:9d} "
              f"{(1e3*v/c if c else 0):9.1f}")

    print(f"\n=== top kernels, out=64 ===")
    for name, ms, cnt in r64["top"]:
        print(f"  {ms:9.1f} ms x{cnt:7d}  {name}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"r1": {k: v for k, v in r1.items() if k != "top"},
                       "r64": {k: v for k, v in r64.items() if k != "top"},
                       "chunks_1": chunks_1, "chunks_64": chunks_64,
                       "dec_step_ms": 1e3 * dec_wall,
                       "gflop_per_token": GFLOP_PER_TOKEN}, f, indent=2)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
