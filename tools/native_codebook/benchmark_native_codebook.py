#!/usr/bin/env python3
"""End-to-end benchmark: TTFT and TPOT for native codebook models.

TPOT is derived differentially from two generations of different length:

    T(n) = TTFT + (n - 1) * TPOT   =>   TPOT = (T(n) - T(1)) / (n - 1)

Averaging ``total / num_tokens`` instead folds TTFT into every token, which
inflated earlier measurements by ~4% and biased cross-config comparisons
(different TTFT => different bias).

CUDA graphs are on by default: vLLM ships with them enabled, and eager mode is
launch-bound in a way that differs per model, so eager numbers are not
comparable across models.

Usage:
  python benchmark_native_codebook.py --model models/qwen3.8-27b-native-codebook-hf
  python benchmark_native_codebook.py --model DIR --mode both --bench-tokens 65
"""

import argparse
import statistics
import time

import torch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Path to converted HF model directory")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--bench-tokens", type=int, default=65,
                   help="Long-run length; TPOT is derived against a 1-token run")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--mode", choices=["eager", "graph", "both"], default="graph",
                   help="CUDA graph capture: graph (default), eager, or both")
    p.add_argument("--stage", choices=["1", "2", "both"], default="2",
                   help="1 = forced PyTorch reconstruction path, 2 = Triton path")
    p.add_argument("--max-num-seqs", type=int, default=64,
                   help="Capped so CUDA graphs can be captured on hybrid models")
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int, default=512)
    return p.parse_args()


def build_llm(args, enforce_eager, force_pt):
    from vllm import LLM

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        trust_remote_code=True,
        enforce_eager=enforce_eager,
        enable_prefix_caching=False,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_mem_util,
    )
    if force_pt:
        model = llm.llm_engine.model_executor.driver_worker.model_runner.model
        for module in model.modules():
            if hasattr(module, "quant_method"):
                module._force_pt_path = True
    return llm


def timed(llm, prompt, max_tokens, warmup, runs):
    """Median wall time for one greedy generation of ``max_tokens``."""
    from vllm import SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    for _ in range(warmup):
        llm.generate([prompt], sp)
    samples = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        llm.generate([prompt], sp)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1000)
    return statistics.median(samples), samples


def run_config(args, enforce_eager, force_pt):
    llm = build_llm(args, enforce_eager, force_pt)
    t1, s1 = timed(llm, args.prompt, 1, args.warmup, args.runs)
    tn, sn = timed(llm, args.prompt, args.bench_tokens, args.warmup, args.runs)
    n = args.bench_tokens
    tpot = (tn - t1) / (n - 1)
    return {
        "ttft_ms": t1,
        "tpot_ms": tpot,
        "tps": 1000.0 / tpot,
        "long_ms": tn,
        "t1_runs": s1,
        "tn_runs": sn,
    }


def main():
    args = parse_args()
    torch.cuda.init()
    print(f"Model: {args.model}")
    print(f"Prompt: {args.prompt!r}  bench_tokens={args.bench_tokens}  "
          f"runs={args.runs}")
    print("=" * 72)

    stages = [("1", True), ("2", False)] if args.stage == "both" else \
             [("1", True)] if args.stage == "1" else [("2", False)]
    modes = [("eager", True), ("graph", False)] if args.mode == "both" else \
             [("eager", True)] if args.mode == "eager" else [("graph", False)]

    rows = []
    for stage, force_pt in stages:
        for mode, enforce_eager in modes:
            print(f"\n[{mode} / stage {stage}] building engine...", flush=True)
            r = run_config(args, enforce_eager, force_pt)
            rows.append((mode, stage, r))
            print(f"  TTFT       {r['ttft_ms']:8.2f} ms")
            print(f"  TPOT       {r['tpot_ms']:8.2f} ms/token")
            print(f"  throughput {r['tps']:8.2f} tok/s")
            print(f"  T(1) samples  {[f'{x:.1f}' for x in r['t1_runs']]}")
            print(f"  T(n) samples  {[f'{x:.1f}' for x in r['tn_runs']]}")

    print("\n" + "=" * 72)
    print(f"{'mode':>7} {'stage':>6} {'TTFT ms':>9} {'TPOT ms':>9} {'tok/s':>8}")
    for mode, stage, r in rows:
        print(f"{mode:>7} {stage:>6} {r['ttft_ms']:9.2f} {r['tpot_ms']:9.2f} "
              f"{r['tps']:8.2f}")


if __name__ == "__main__":
    main()
