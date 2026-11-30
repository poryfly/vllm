#!/usr/bin/env python3
"""End-to-end benchmark: TPOT and TTFT for 0.6B and 32B native codebook models.

Usage:
  python benchmark_native_codebook.py \
      --model models/qwen3-0.6b-native-codebook-hf \
      --prompt "What is the capital of France?" \
      --max-tokens 32
"""

import argparse
import time

import torch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Path to converted HF model directory")
    p.add_argument("--prompt", default="Hello, my name is", help="Prompt text")
    p.add_argument("--max-tokens", type=int, default=32, help="Number of tokens to generate")
    p.add_argument("--warmup", type=int, default=2, help="Warm-up runs")
    p.add_argument("--runs", type=int, default=5, help="Benchmark runs")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--stage", choices=["1", "2", "both"], default="1",
                   help="Stage 1 (PyTorch), Stage 2 (Triton), or both")
    return p.parse_args()


def run_vllm_benchmark(model_path: str, prompt: str, max_tokens: int,
                        tp_size: int, warmup: int, runs: int,
                        force_pt: bool = False) -> dict:
    """Run vLLM LLM and measure TTFT + TPOT."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        tensor_parallel_size=tp_size,
        dtype="bfloat16",
        trust_remote_code=True,
        enforce_eager=True,  # disable CUDA graph for benchmarking stage 1
    )

    # Optionally force PyTorch path by patching layers
    if force_pt:
        for module in llm.llm_engine.model_executor.driver_worker.model_runner.model.modules():
            if hasattr(module, "quant_method"):
                module._force_pt_path = True

    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)

    # Warm-up
    for _ in range(warmup):
        llm.generate([prompt], params)

    # Benchmark
    ttft_list = []
    tpot_list = []

    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs = llm.generate([prompt], params)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        total_ms = (t1 - t0) * 1000
        num_new_tokens = len(outputs[0].outputs[0].token_ids)

        # TTFT: total_ms is total latency for 1 request
        # With max_tokens=1 we could isolate TTFT; here approximate:
        # TTFT ≈ latency for prefill (we use a separate single-token run)
        tpot = total_ms / max(num_new_tokens, 1)
        ttft_list.append(total_ms - tpot * (num_new_tokens - 1))
        tpot_list.append(tpot)

    # Measure pure TTFT separately (1 token)
    params_1tok = SamplingParams(temperature=0.0, max_tokens=1)
    ttft_isolated = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        llm.generate([prompt], params_1tok)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        ttft_isolated.append((t1 - t0) * 1000)

    return {
        "ttft_ms": sum(ttft_isolated) / len(ttft_isolated),
        "tpot_ms": sum(tpot_list) / len(tpot_list),
        "ttft_isolated_ms": sum(ttft_isolated) / len(ttft_isolated),
        "num_tokens": max_tokens,
    }


def main():
    args = parse_args()

    print(f"Model: {args.model}")
    print(f"Prompt: {args.prompt!r}")
    print(f"Max tokens: {args.max_tokens}")
    print(f"TP size: {args.tensor_parallel_size}")
    print(f"Stage: {args.stage}")
    print("=" * 60)

    if args.stage in ("1", "both"):
        print("\n[Stage 1 - PyTorch reference path]")
        results1 = run_vllm_benchmark(
            args.model, args.prompt, args.max_tokens,
            args.tensor_parallel_size, args.warmup, args.runs,
            force_pt=True,
        )
        print(f"  TTFT (isolated):  {results1['ttft_isolated_ms']:.2f} ms")
        print(f"  TPOT (avg):       {results1['tpot_ms']:.2f} ms/token")

    if args.stage in ("2", "both"):
        print("\n[Stage 2 - Triton fused kernel]")
        results2 = run_vllm_benchmark(
            args.model, args.prompt, args.max_tokens,
            args.tensor_parallel_size, args.warmup, args.runs,
            force_pt=False,
        )
        print(f"  TTFT (isolated):  {results2['ttft_isolated_ms']:.2f} ms")
        print(f"  TPOT (avg):       {results2['tpot_ms']:.2f} ms/token")

    if args.stage == "both":
        speedup_tpot = results1['tpot_ms'] / max(results2['tpot_ms'], 1e-6)
        speedup_ttft = results1['ttft_isolated_ms'] / max(results2['ttft_isolated_ms'], 1e-6)
        print(f"\n  TPOT speedup Stage2/Stage1: {speedup_tpot:.2f}x")
        print(f"  TTFT speedup Stage2/Stage1: {speedup_ttft:.2f}x")


if __name__ == "__main__":
    main()
