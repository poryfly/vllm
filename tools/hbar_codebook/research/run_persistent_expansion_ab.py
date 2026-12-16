#!/usr/bin/env python
"""Task 3.3: persistent-expansion candidate-set measurement harness.

For each candidate set from `enumerate_expansion_candidates.py` (empty set,
top-k prefix sets, single projection, ALL upper bound), run the serving-path
benchmark with `VLLM_HBAR_CODEBOOK_PERSISTENT_EXPANSIONS` set, on GPU 4/5 exclusive,
fresh cache root per arm.  Per set it reports:

  - single-step decode forward ms (CUDA event, pure-decode iterations)
  - prefill forward ms (pure-prefill iterations)
  - startup / engine-init time (from the bench log's "init engine ... took"
    line — includes expansion materialisation + graph capture)
  - allocated weight memory (from the log's "Actual usage" line)
  - KV capacity and max concurrency (from the log's KV lines)

Verifies GPU exclusivity before and after every arm.

Usage:
  python run_persistent_expansion_ab.py --out-dir DIR --gpu 4 \
      --model .../qwen38-27b-nc03-hf --source-dir .../quantization \
      --sets none top8 top32 top107 --rounds 2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ENV_PY = "/data2/workscpace/xiongchenhui/envs/vllm_debug/bin/python"
BENCH = ("/data2/workscpace/xiongchenhui/vllm_dev/vllm/tools/"
         "hbar_codebook/research/benchmark_hbar_codebook_serving.py")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--gpu", type=int, choices=(4, 5), required=True)
    ap.add_argument("--sets", nargs="+", default=["none", "top8", "top32",
                                                  "top107"])
    ap.add_argument("--candidates-json", default=None,
                    help="expansion_candidates.json for prefix sets")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--mns", type=int, default=500)
    ap.add_argument("--prompts", type=int, default=100)
    return ap.parse_args()


def gpu_exclusive(gpu: int) -> dict:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
         "--format=csv,noheader,nounits", "-i", str(gpu)],
        capture_output=True, text=True, check=True).stdout.strip()
    mem, util = (int(s.strip()) for s in out.split(","))
    return {"nvidia_smi": out, "memory_used_mib": mem,
            "utilization_pct": util, "exclusive": mem <= 1 and util == 0}


def selector_for(set_name: str, candidates: list[dict]) -> str:
    """Env value for VLLM_HBAR_CODEBOOK_PERSISTENT_EXPANSIONS."""
    if set_name == "none":
        return ""
    if set_name == "all" or set_name == "top107":
        return "ALL"
    if set_name.startswith("top"):
        k = int(set_name[3:])
        # Prefix set from the sorted candidates: select by trailing kind of
        # the top-k entries is ambiguous (same kind across layers); the env
        # accepts full prefixes, comma-joined.
        return ",".join(c["prefix"] for c in candidates[:k])
    return set_name  # assume a kind or full name


def run_arm(selector: str, tag: str, round_idx: int, args,
            cache_root: str) -> tuple[Path, Path]:
    out = Path(args.out_dir) / f"{tag}_r{round_idx}.json"
    log = out.with_suffix(".log")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["VLLM_CACHE_ROOT"] = cache_root
    if selector:
        env["VLLM_HBAR_CODEBOOK_PERSISTENT_EXPANSIONS"] = selector
    else:
        env.pop("VLLM_HBAR_CODEBOOK_PERSISTENT_EXPANSIONS", None)
    env.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    cmd = [ENV_PY, "-I", BENCH,
           "--arm", "native", "--gpu", str(args.gpu), "--model", args.model,
           "--source-dir", args.source_dir,
           "--prompts", str(args.prompts), "--input-len", "512",
           "--output-len", "64", "--max-num-seqs", str(args.mns),
           "--runs", "1", "--json-out", str(out)]
    with open(log, "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True,
                       env=env)
    return out, log


def parse_log(log: Path) -> dict:
    text = log.read_text(errors="ignore")
    out = {}
    m = re.search(r"init engine \(profile, create kv cache, warmup model\)"
                  r" took ([\d.]+) s", text)
    out["engine_init_s"] = float(m.group(1)) if m else None
    m = re.search(r"Actual usage is ([\d.]+) GiB for consumed memory", text)
    out["weights_gib"] = float(m.group(1)) if m else None
    m = re.search(r"GPU KV cache size: ([\d,]+) tokens, Maximum concurrency"
                  r" for 2,048 tokens per request: ([\d.]+)x", text)
    out["kv_tokens"] = int(m.group(1).replace(",", "")) if m else None
    out["max_concurrency"] = float(m.group(2)) if m else None
    out["persistent_expansion_layers"] = text.count(
        "persistent expansion active")
    return out


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = []
    if args.candidates_json:
        candidates = json.loads(
            Path(args.candidates_json).read_text())["candidates"]

    pre = gpu_exclusive(args.gpu)
    if not pre["exclusive"]:
        raise SystemExit(f"GPU {args.gpu} not exclusive: {pre}")

    summary = {"protocol": {
        "sets": args.sets, "rounds": args.rounds, "mns": args.mns,
        "pre_run_gpu_check": pre}, "rounds": []}
    try:
        for round_idx in range(1, args.rounds + 1):
            order = list(args.sets) if round_idx % 2 else list(
                reversed(args.sets))
            for set_name in order:
                selector = selector_for(set_name, candidates)
                tag = set_name
                cache = f"/tmp/nc_pexp_cache_{tag}"
                shutil.rmtree(cache, ignore_errors=True)
                path, log = run_arm(selector, tag, round_idx, args, cache)
                d = json.loads(path.read_text())
                log_info = parse_log(log)
                rec = {
                    "set": set_name, "round": round_idx, "file": path.name,
                    "selector": (selector[:80] + "…") if len(selector) > 80
                    else selector,
                    "decode_fwd_ms": (d["phase_forward_trace"]
                                      .get("pure_decode", {})
                                      .get("forward_ms_median")),
                    "prefill_fwd_ms": (d["phase_forward_trace"]
                                       .get("pure_prefill", {})
                                       .get("forward_ms_median")),
                    "batch_TPOT_ms": d["timing"]["TPOT_ms_per_output_token"],
                    "output_tok_s": d["timing"]["aggregate_output_tok_s"],
                    **log_info,
                }
                summary["rounds"].append(rec)
                print(f"round {round_idx} {set_name}: decode "
                      f"{rec['decode_fwd_ms']} ms, weights "
                      f"{rec['weights_gib']} GiB, KV "
                      f"{rec['kv_tokens']} tok, init {rec['engine_init_s']} s"
                      f", layers {rec['persistent_expansion_layers']}")
    finally:
        summary["protocol"]["post_run_gpu_check"] = gpu_exclusive(args.gpu)

    for set_name in args.sets:
        recs = [r for r in summary["rounds"] if r["set"] == set_name]
        if not recs:
            continue
        summary[f"set_{set_name}"] = {
            "decode_fwd_ms_median": statistics.median(
                r["decode_fwd_ms"] for r in recs),
            "kv_tokens": recs[0]["kv_tokens"],
            "weights_gib": recs[0]["weights_gib"],
            "engine_init_s": recs[0]["engine_init_s"],
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("summary written")


if __name__ == "__main__":
    main()
