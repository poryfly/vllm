#!/usr/bin/env python3
"""What batch does the batch>1 (prefill/expand) path actually see?

`probe_traffic_attribution.py --part r2` counts the *lookup* path's batch, but
that path runs zero times under the default `_NC_OP_MAX_BATCH=1`. The path that
matters here is `_nc_prefill_fused`, so this records the row count of every call
into it and splits the calls into prefill and decode by their shape.

This decides whether the fused decode GEMM's winning region (batch <= 64, see
diagnose_fused_decode_loss.py) is reachable in the shipped benchmark, or whether
it only exists at concurrency below what the benchmark uses.

Usage:
  CUDA_VISIBLE_DEVICES=5 python probe_batch_distribution.py
"""

import argparse
import os
import statistics

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch

PROMPT = ("Explain in detail how a modern operating system schedules "
          "processes on multiple CPU cores, covering run queues, priority "
          "inversion, and the tradeoffs between throughput and latency. ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data3/xiongchenhui/qwen38-27b-nc03-hf")
    ap.add_argument("--prompts", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-num-seqs", type=int, default=500)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    torch.cuda.init()

    import vllm.model_executor.layers.quantization.native_codebook as ncm

    calls: list[int] = []
    orig = ncm._nc_prefill_fused

    def spy(x2d, x_t, out, *a, **kw):
        calls.append(int(x2d.size(0)))
        return orig(x2d, x_t, out, *a, **kw)

    ncm._nc_prefill_fused = spy
    # `_prefill_fused` resolves the name at call time, so the module attribute
    # is what gets hit.
    try:
        from vllm import LLM, SamplingParams
        llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
                  enable_prefix_caching=False, max_model_len=args.max_model_len,
                  max_num_seqs=args.max_num_seqs,
                  gpu_memory_utilization=0.85, trust_remote_code=True)
        sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens,
                            ignore_eos=True)
        prompts = [PROMPT] * args.prompts
        llm.generate(prompts[:4], sp)
        calls.clear()
        llm.generate(prompts, sp)
        torch.cuda.synchronize()
    finally:
        ncm._nc_prefill_fused = orig

    print(f"\n  total batch>1 calls: {len(calls)}")
    if not calls:
        print("  none — the batch>1 path never ran")
        return
    prefill = [c for c in calls if c > 256]
    decode = [c for c in calls if c <= 256]
    for name, xs in (("prefill (>256)", prefill), ("decode (<=256)", decode)):
        if not xs:
            print(f"  {name:<16} none")
            continue
        h = {}
        for v in xs:
            h[v] = h.get(v, 0) + 1
        top = sorted(h.items(), key=lambda x: -x[1])[:6]
        print(f"  {name:<16} n={len(xs):6d}  min/median/max = "
              f"{min(xs)}/{statistics.median(xs)}/{max(xs)}")
        print(f"      most common: " +
              ", ".join(f"{v}×{c}" for v, c in top))
    if decode:
        in_win = sum(1 for c in decode if c <= 64)
        print(f"\n  decode calls with batch <= 64 (the fused-win region): "
              f"{in_win}/{len(decode)} = {100 * in_win / len(decode):.1f}%")
    if args.json_out:
        import json
        with open(args.json_out, "w") as f:
            json.dump({"calls": calls}, f)


if __name__ == "__main__":
    main()
