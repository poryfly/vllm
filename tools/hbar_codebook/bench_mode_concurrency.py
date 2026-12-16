#!/usr/bin/env python3
"""Compare CUDA-graph vs eager at 1 and N concurrent requests.

Metrics per (model, mode, concurrency):

  batch TTFT  time for every request in the batch to emit its first token
  TPOT        (T(n) - T(1)) / (n - 1), the same differential method the
              single-stream benchmark uses, extended to a batch: n tokens are
              generated with all requests decoding together, so the delta is
              the steady-state per-token cost of the batch
  TPS         total output tokens / wall time

Requests are submitted in one ``generate`` call so vLLM schedules them
concurrently. Prompt token ids are fixed, so prefill length is exact.

Usage:
  python bench_mode_concurrency.py --models models/A models/B \
      --modes eager,graph --concurrency 1,32
"""

import argparse
import statistics
import time

import torch

from vllm import SamplingParams


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--modes", default="eager,graph")
    p.add_argument("--concurrency", default="1,32",
                   help="comma-separated batch sizes")
    p.add_argument("--input-len", type=int, default=512)
    p.add_argument("--output-len", type=int, default=64)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--runs", type=int, default=3)
    return p.parse_args()


def build(model, enforce_eager, args):
    from vllm import LLM
    return LLM(
        model=model,
        dtype="bfloat16",
        trust_remote_code=True,
        enforce_eager=enforce_eager,
        enable_prefix_caching=False,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_mem_util,
    )


def make_prompts(n, length, seed=0):
    g = torch.Generator().manual_seed(seed)
    # Low ids avoid special/reserved tokens; content is irrelevant, length is not.
    return [{"prompt_token_ids": torch.randint(0, 1000, (length,),
                                               generator=g).tolist()}
            for _ in range(n)]


def timed(llm, prompts, max_tokens, warmup, runs):
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    for _ in range(warmup):
        llm.generate(prompts, sp, use_tqdm=False)
    samples = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        llm.generate(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples), samples


def main() -> None:
    args = parse_args()
    modes = [m for m in args.modes.split(",") if m]
    concs = [int(c) for c in args.concurrency.split(",") if c]

    print(f"{'model':>28} {'mode':>6} {'conc':>5} {'TTFT ms':>9} "
          f"{'TPOT ms':>9} {'TPS':>8}")
    rows = []
    for model in args.models:
        tag = model.rstrip("/").split("/")[-1]
        for mode in modes:
            llm = build(model, mode == "eager", args)
            for b in concs:
                prompts = make_prompts(b, args.input_len)
                t1, _ = timed(llm, prompts, 1, args.warmup, args.runs)
                tn, tn_samples = timed(llm, prompts, args.output_len,
                                       args.warmup, args.runs)
                tpot = (tn - t1) / (args.output_len - 1)
                tps = b * args.output_len / (tn / 1000.0)
                rows.append((tag, mode, b, t1, tpot, tps))
                print(f"{tag:>28} {mode:>6} {b:>5} {t1:>9.2f} "
                      f"{tpot:>9.2f} {tps:>8.1f}", flush=True)
                print(f"    raw T(1)={t1:.2f} ms  T({args.output_len})="
                      f"{[round(x, 1) for x in tn_samples]}", flush=True)
            del llm
            torch.cuda.empty_cache()

    print("\n=== summary ===")
    for tag in dict.fromkeys(r[0] for r in rows):
        for mode in dict.fromkeys(r[1] for r in rows):
            for b in concs:
                r = next((x for x in rows if x[0] == tag and x[1] == mode
                          and x[2] == b), None)
                if r:
                    print(f"{tag} | {mode} | c{b} | TTFT {r[3]:.2f} ms | "
                          f"TPOT {r[4]:.2f} ms | {r[5]:.1f} tok/s")


if __name__ == "__main__":
    main()
