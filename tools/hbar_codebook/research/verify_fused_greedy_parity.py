#!/usr/bin/env python3
"""Greedy token-id parity between the fused-decode arm and the expand arm.

Runs a small greedy generation with the fused dispatch enabled or disabled
(`VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM`), writes the token ids to JSON; run twice (once
per arm) and diff the files. With `--dump-dispatch` it also prints the
capture-time path map (`nc_path_by_batch`): buckets <= the ceiling must show
`fused_decode`, buckets above it must not.

Must not be launched from the repo root (sys.path pollution). Env honoured:
VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM (0/1), VLLM_HBAR_CODEBOOK_FUSED_DECODE_MAX_BATCH, VLLM_CACHE_ROOT.

Usage:
  python verify_fused_greedy_parity.py --model /data3/xiongchenhui/qwen38-27b-nc05-hf \
      --source-dir <quantization dir> --gpu 5 --out ids_fused.json --dump-dispatch
"""

import argparse
import importlib.util
import json
import os
import pathlib
import sys

PROMPTS = [
    "The capital of France is",
    "In a quiet village at the foot of the mountains,",
    "The quick brown fox",
    "Water is composed of hydrogen and",
    "Once upon a time there was a",
    "The theory of relativity states that",
    "To bake a chocolate cake, first",
    "The stock market closed yesterday at",
]


def load_native_modules(source_dir):
    import vllm.model_executor.layers.quantization as quant_package

    source_dir = pathlib.Path(source_dir).resolve()
    loaded = {}
    for name in ("hbar_codebook_triton", "hbar_codebook"):
        path = source_dir / f"{name}.py"
        spec = importlib.util.spec_from_file_location(
            f"vllm.model_executor.layers.quantization.{name}", path
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        setattr(quant_package, name, module)
        loaded[name] = module
    return loaded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--output-len", type=int, default=64)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--mtp", type=int, default=0,
                    help="speculative tokens (0 = off); MTP smoke uses 3")
    ap.add_argument("--dump-dispatch", action="store_true")
    args = ap.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, str(args.gpu)):
        raise RuntimeError("CUDA_VISIBLE_DEVICES conflicts with --gpu")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    native = load_native_modules(args.source_dir)
    from vllm import LLM, SamplingParams

    spec = None
    if args.mtp > 0:
        spec = {"method": "mtp", "num_speculative_tokens": args.mtp}
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_num_seqs=args.max_num_seqs,
        max_model_len=2048,
        gpu_memory_utilization=0.85,
        enforce_eager=False,
        speculative_config=spec,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.output_len,
                        logprobs=5)
    outs = llm.generate(PROMPTS, sp)
    ids = [list(o.outputs[0].token_ids) for o in outs]
    lps = []
    for o in outs:
        per_pos = []
        for entry in o.outputs[0].logprobs:
            best = max(entry.items(), key=lambda kv: kv[1].logprob)
            per_pos.append([best[0], round(best[1].logprob, 6)])
        lps.append(per_pos)
    with open(args.out, "w") as fh:
        json.dump({
            "fused_env": os.environ.get("VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM", "0"),
            "ceiling": os.environ.get("VLLM_HBAR_CODEBOOK_FUSED_DECODE_MAX_BATCH", "64"),
            "prompts": PROMPTS,
            "token_ids": ids,
            "top1_logprobs": lps,
        }, fh, indent=1)
    print(f"[written] {args.out}")

    if args.dump_dispatch:
        mod = native["hbar_codebook"]
        by_batch = mod.nc_path_by_batch()
        print("capture-time path map (batch -> path -> shard calls):")
        for b in sorted(by_batch):
            print(f"  batch={b:4d}  {by_batch[b]}")
        print("path calls:", mod.nc_path_call_counts())
        fallbacks = getattr(mod, "_FUSED_DECODE_FALLBACKS", {})
        print("fallback reasons:", dict(fallbacks))


if __name__ == "__main__":
    main()
