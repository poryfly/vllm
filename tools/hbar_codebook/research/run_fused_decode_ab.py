#!/usr/bin/env python3
"""End-to-end A/B: fused decode GEMM vs expand+GEMM on the 30 % model.

Runs the same prompts twice in one process, toggling
`VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM`, and compares greedy token ids plus throughput and
latency.

Two constraints this has to respect, both learned the hard way:

- The env var is read once at import, so the toggle has to happen through the
  module attribute, not the environment, if both arms run in one process.
  Running them in separate processes avoids that entirely and is what the
  `--arm` mode is for.
- `VLLM_HBAR_CODEBOOK_*` is not part of the torch.compile cache key. Separate arms in
  separate processes must also use separate `VLLM_CACHE_ROOT`s, or the second
  arm silently reuses the first one's graph.

Usage:
  # both arms, separate processes, separate compile caches:
  python run_fused_decode_ab.py --all
  # one arm (the harness calls this internally):
  VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM=1 python run_fused_decode_ab.py --arm fused
"""

import argparse
import json
import os
import subprocess
import sys


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/data3/xiongchenhui/qwen38-27b-nc03-hf")
    p.add_argument("--arm", choices=["baseline", "fused", "all"], default="all")
    p.add_argument("--prompts", type=int, default=100)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--max-num-seqs", type=int, default=500)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--json-out", default=None)
    return p.parse_args()


PROMPT = ("Explain in detail how a modern operating system schedules "
          "processes on multiple CPU cores, covering run queues, priority "
          "inversion, and the tradeoffs between throughput and latency. ")


def run_arm(args, fused):
    os.environ["VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM"] = "1" if fused else "0"
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import time

    import torch
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1,
              enable_prefix_caching=False, max_model_len=args.max_model_len,
              max_num_seqs=args.max_num_seqs,
              gpu_memory_utilization=args.gpu_mem_util,
              trust_remote_code=True)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens,
                        ignore_eos=True)
    prompts = [PROMPT] * args.prompts

    llm.generate(prompts[:4], sp)          # warm

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    tokens = sum(len(o.outputs[0].token_ids) for o in outs)
    ids = [list(o.outputs[0].token_ids) for o in outs]
    return {"fused": fused, "tokens": tokens, "wall_s": wall,
            "tok_per_s": tokens / wall, "ids": ids}


def main():
    args = parse_args()
    if args.arm != "all":
        r = run_arm(args, args.arm == "fused")
        if args.json_out:
            with open(args.json_out, "w") as f:
                json.dump(r, f)
        print("RESULT " + json.dumps(r))
        return

    results = {}
    for name, fused in (("baseline", False), ("fused", True)):
        cache = f"/tmp/vllm_cache_nc_{name}"
        env = dict(os.environ)
        env["VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM"] = "1" if fused else "0"
        env["VLLM_CACHE_ROOT"] = cache
        print(f"\n=== arm {name} (VLLM_CACHE_ROOT={cache}) ===", flush=True)
        out = subprocess.run(
            [sys.executable, __file__, "--arm", name, "--model", args.model,
             "--prompts", str(args.prompts),
             "--max-tokens", str(args.max_tokens),
             "--max-num-seqs", str(args.max_num_seqs),
             "--max-model-len", str(args.max_model_len),
             "--gpu-mem-util", str(args.gpu_mem_util)],
            env=env, capture_output=True, text=True,
        )
        if out.returncode != 0:
            print(out.stdout[-3000:])
            print(out.stderr[-3000:], file=sys.stderr)
            raise SystemExit(f"arm {name} failed")
        line = [ln for ln in out.stdout.splitlines()
                if ln.startswith("RESULT ")]
        if not line:
            print(out.stdout[-3000:])
            raise SystemExit(f"arm {name} produced no RESULT line")
        results[name] = json.loads(line[-1][len("RESULT "):])
        print(f"  tokens={results[name]['tokens']} "
              f"wall={results[name]['wall_s']:.2f}s "
              f"{results[name]['tok_per_s']:.2f} tok/s")

    base, fused = results["baseline"], results["fused"]
    speedup = fused["tok_per_s"] / base["tok_per_s"]
    print(f"\n  baseline : {base['tok_per_s']:7.2f} tok/s")
    print(f"  fused    : {fused['tok_per_s']:7.2f} tok/s")
    print(f"  speedup  : {speedup:.3f}x ({100 * (speedup - 1):+.1f}%)")

    # Greedy token ids must match exactly: the fused path is the same
    # arithmetic in a different order, not a different computation.
    a, b = base.get("ids") or [], fused.get("ids") or []
    same = len(a) == len(b) and all(x == y for x, y in zip(a, b))
    if a and b:
        ndiff = sum(1 for x, y in zip(a, b) if x != y)
        print(f"  token ids: {len(a)} sequences, {ndiff} differing "
              f"-> {'IDENTICAL' if same else 'DIFFERENT'}")
    else:
        print("  token ids: not captured")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"baseline": base, "fused": fused,
                       "speedup": speedup, "token_ids_match": same}, f,
                      indent=2)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
