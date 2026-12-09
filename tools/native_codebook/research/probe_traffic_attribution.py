#!/usr/bin/env python3
"""Probe 2: where does the time actually go, at the concurrency that matters?

Probe 1 settles the kernel-level question (the gather is at the L2 ceiling; a
coefficient LUT would cut bytes 8x). This probe answers whether that matters
for the number the project is judged on — `vllm bench throughput` at
`max_num_seqs=500`, 100 prompts, 512 in / 64 out (258.56 tok/s for 30 %).

Three quantities decide it, and none is currently measured:

  R1  prefill share. Run 512 in / 1 out and 512 in / 64 out on the same
      prompts; the difference is pure decode, the rest is prefill. If prefill
      dominates, a decode-side optimisation cannot move the headline number.

  R2  decode batch size, per decode step. `_NC_OP_MAX_BATCH` defaults to 1, so
      a batch of 90 takes the *expand + GEMM* path, not the lookup kernel. The
      LUT idea is batch=1 only (s depends on x, so a batched LUT is B x larger
      and dies on memory). If the benchmarked configuration never runs batch 1
      during decode, the LUT is a latency feature, not a throughput feature —
      and the batched path needs a different fix.

  R3  the expand cost inside a real decode step, and the GEMM's TFLOPS. §9.3
      puts expand at 30 ps/pair (~33 ms at 30 %), but if the GEMM is
      compute-bound the write can hide behind it. Whether it does is the
      difference between "expand is 60 % of decode" and "expand is free".

Usage:
  CUDA_VISIBLE_DEVICES=4 python probe_traffic_attribution.py --json-out r.json
  CUDA_VISIBLE_DEVICES=4 python probe_traffic_attribution.py --part r3
"""

import argparse
import json
import os
import re

# The profiler must live in the engine's process to see its kernels.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import torch

BUCKETS = [
    ("gemv_codebook", r"_nc_group_kernel|_nc_gemv_kernel|_nc_reduce_kernel"),
    ("nc_expand", r"_nc_expand_kernel"),
    ("gemm", r"nvjet|cublasLt|cublas|cutlass|gemm|sgemm|matmul"),
    ("attention", r"attention|gdn|mamba|conv1d|flash|delta_rule|chunk"),
    ("norm_act_rope", r"rms_norm|norm|silu|gelu|rotary|rope|act_and_mul"),
    ("copy_cast_cat", r"copy|cast|cat|contiguous|elementwise|fill|memset|where"),
    ("embedding", r"embedding|index_select|gather"),
]

PROMPT = ("Explain in detail how a modern operating system schedules "
          "processes on multiple CPU cores, covering run queues, priority "
          "inversion, and the tradeoffs between throughput and latency. ")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/qwen3.8-27b-native-codebook-hf")
    p.add_argument("--part", default="all", help="r1,r2,r3 or all")
    p.add_argument("--prompts", type=int, default=100)
    p.add_argument("--max-num-seqs", type=int, default=500)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--json-out", default=None)
    return p.parse_args()


def bucket_of(key):
    for name, pat in BUCKETS:
        if re.search(pat, key, re.I):
            return name
    return "other"


def build_llm(args):
    from vllm import LLM
    return LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
               enforce_eager=False, enable_prefix_caching=False,
               max_model_len=args.max_model_len,
               max_num_seqs=args.max_num_seqs,
               gpu_memory_utilization=args.gpu_mem_util,
               trust_remote_code=True)


def run_profile(llm, prompts, max_tokens):
    """Profile one generate() and bucket GPU time."""
    from vllm import SamplingParams
    from torch.profiler import ProfilerActivity, profile

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    for _ in range(2):
        llm.generate(prompts, sp)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        out = llm.generate(prompts, sp)
        torch.cuda.synchronize()

    produced = sum(len(o.outputs[0].token_ids) for o in out)
    events = [e for e in prof.key_averages() if e.device_time_total > 0]
    total = sum(e.device_time_total for e in events)
    agg, calls = {}, {}
    for e in events:
        b = bucket_of(e.key)
        agg[b] = agg.get(b, 0.0) + e.device_time_total
        calls[b] = calls.get(b, 0) + e.count
    return {
        "tokens": produced,
        "gpu_ms_total": total / 1e3,
        "buckets_ms": {k: v / 1e3 for k, v in agg.items()},
        "calls": calls,
        "top": [(e.key[:70], e.device_time_total / 1e3, e.count)
                for e in sorted(events, key=lambda x: -x.device_time_total)[:10]],
    }


def part_r1(args):
    """Prefill vs decode split."""
    print("\n=== P2.R1: prefill vs decode attribution (512 in, N out) ===")
    llm = build_llm(args)
    prompts = [PROMPT] * args.prompts
    short = run_profile(llm, prompts, 1)
    long_ = run_profile(llm, prompts, 64)

    print(f"\n  {'run':>14} {'tokens':>8} {'GPU ms':>10} {'ms/token':>10}")
    for tag, r in [("512in/1out", short), ("512in/64out", long_)]:
        print(f"  {tag:>14} {r['tokens']:8d} {r['gpu_ms_total']:10.2f} "
              f"{r['gpu_ms_total'] / max(1, r['tokens']):10.3f}")

    # decode-only = (long - short) over the extra tokens
    extra_tokens = long_["tokens"] - short["tokens"]
    extra_ms = long_["gpu_ms_total"] - short["gpu_ms_total"]
    print(f"\n  prefill  (from 512in/1out): {short['gpu_ms_total']:8.2f} ms "
          f"over {short['tokens']} tokens")
    print(f"  decode   (difference)      : {extra_ms:8.2f} ms over "
          f"{extra_tokens} tokens => {extra_ms / max(1, extra_tokens):.3f} ms/token")
    share = short["gpu_ms_total"] / long_["gpu_ms_total"] * 100
    print(f"  prefill share of the 64-out run: {share:.1f} %")
    print("  >70 % => the headline throughput number is prefill-bound and a")
    print("           decode-side optimisation cannot move it.")

    print(f"\n  {'bucket':>16} {'512/1 ms':>10} {'512/64 ms':>11} "
          f"{'decode delta':>13}")
    keys = sorted(set(short["buckets_ms"]) | set(long_["buckets_ms"]))
    for k in keys:
        a = short["buckets_ms"].get(k, 0.0)
        b = long_["buckets_ms"].get(k, 0.0)
        print(f"  {k:>16} {a:10.2f} {b:11.2f} {b - a:13.2f}")
    llm.llm_engine.model_executor.shutdown() if hasattr(
        llm.llm_engine.model_executor, "shutdown") else None
    return {"short": {"tokens": short["tokens"], "gpu_ms": short["gpu_ms_total"]},
            "long": {"tokens": long_["tokens"], "gpu_ms": long_["gpu_ms_total"]},
            "decode_ms_per_token": extra_ms / max(1, extra_tokens),
            "prefill_share_pct": share,
            "buckets_short": short["buckets_ms"],
            "buckets_long": long_["buckets_ms"]}


def part_r2(args):
    """Which decode path runs, and at what batch?

    Instruments the Triton entry points, not `_nc_fused_forward_impl`: the
    custom op binds its implementation at registration time
    (`torch.library.custom_op(..., op_func=_nc_fused_forward_impl)`), so
    rebinding the module attribute after import has no effect on the call.
    The Triton functions are imported inside the impl on every call, so
    patching them is visible.
    """
    print("\n=== P2.R2: decode path and batch size ===")
    import vllm.model_executor.layers.quantization.native_codebook as ncm
    import vllm.model_executor.layers.quantization.native_codebook_triton as nct
    print(f"  _NC_OP_MAX_BATCH = {ncm._NC_OP_MAX_BATCH}  "
          f"_ENABLE_CUSTOM_OP = {ncm._ENABLE_CUSTOM_OP}  "
          f"_GROUP_SIZE = {ncm._GROUP_SIZE}")

    counts = {"lookup": 0, "expand": 0, "gemv": 0, "batches": []}
    o_lut = nct.native_codebook_group_gemv
    o_exp = nct.native_codebook_expand_weight
    o_gemv = nct.native_codebook_gemv

    def w_lut(x, group, out, split=None, group_size=1):
        counts["lookup"] += 1
        counts["batches"].append(x.size(0))
        return o_lut(x, group, out, split, group_size)

    def w_exp(*a, **kw):
        counts["expand"] += 1
        return o_exp(*a, **kw)

    def w_gemv(*a, **kw):
        counts["gemv"] += 1
        return o_gemv(*a, **kw)

    patched = [("native_codebook_group_gemv", w_lut),
               ("native_codebook_expand_weight", w_exp),
               ("native_codebook_gemv", w_gemv)]
    saved = [(n, getattr(nct, n)) for n, _ in patched]
    for n, f in patched:
        setattr(nct, n, f)
    try:
        from vllm import SamplingParams
        llm = build_llm(args)
        prompts = [PROMPT] * args.prompts
        sp = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
        llm.generate(prompts[:4], sp)          # warm
        for k in ("lookup", "expand", "gemv"):
            counts[k] = 0
        counts["batches"].clear()
        llm.generate(prompts, sp)
        torch.cuda.synchronize()
    finally:
        for n, f in saved:
            setattr(nct, n, f)

    b = counts["batches"]
    print(f"\n  group_gemv (lookup path) calls : {counts['lookup']}")
    print(f"  expand_weight calls            : {counts['expand']}")
    print(f"  single-projection gemv calls   : {counts['gemv']}")
    if b:
        import statistics
        hist = {}
        for v in b:
            hist[v] = hist.get(v, 0) + 1
        print(f"  lookup batch min/median/max: {min(b)}/{statistics.median(b)}/{max(b)}")
        print("  lookup batch histogram (top 8):")
        for v, c in sorted(hist.items(), key=lambda x: -x[1])[:8]:
            print(f"    batch={v:5d}  {c:6d} calls")
    return {"lookup_calls": counts["lookup"], "expand_calls": counts["expand"],
            "gemv_calls": counts["gemv"],
            "lookup_batch_median": (sorted(b)[len(b) // 2] if b else None),
            "lookup_batch_max": (max(b) if b else None),
            "lookup_batch_hist": {str(k): v for k, v in
                                  sorted((hist if b else {}).items())}}


def part_r3(args):
    """Expand vs GEMM inside a real decode step."""
    print("\n=== P2.R3: expand share of decode (per-kernel bucket) ===")
    llm = build_llm(args)
    prompts = [PROMPT] * args.prompts
    r = run_profile(llm, prompts, 64)
    tot = r["gpu_ms_total"]
    print(f"\n  GPU {tot:.1f} ms for {r['tokens']} tokens "
          f"({r['tokens'] / (tot * 1e-3) / 1e3:.2f} k tok/s)")
    print(f"  {'bucket':>16} {'ms':>9} {'pct':>7}")
    for k, v in sorted(r["buckets_ms"].items(), key=lambda x: -x[1]):
        print(f"  {k:>16} {v:9.1f} {100 * v / tot:7.1f}")
    print("\n  top kernels:")
    for name, ms, cnt in r["top"]:
        print(f"    {ms:8.1f} ms  x{cnt:6d}  {name}")
    return {"gpu_ms": tot, "tokens": r["tokens"],
            "buckets_ms": r["buckets_ms"], "top": r["top"]}


def main():
    args = parse_args()
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}  SM={props.multi_processor_count}")
    print(f"model: {args.model}  prompts={args.prompts}  "
          f"max_num_seqs={args.max_num_seqs}")

    parts = args.part.split(",") if args.part != "all" else ["r2", "r1", "r3"]
    out = {}
    fns = {"r1": part_r1, "r2": part_r2, "r3": part_r3}
    for k in parts:
        out[k] = fns[k](args)

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
