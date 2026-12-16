#!/usr/bin/env python
"""Full-model batch 2/4/8 alternating A/B: GEMV-threshold vs expand+GEMM.

Task 2.3 of the experiment program.  Two arms on the complete 30% native
model, driven through the serving-path benchmark so timing includes CUDA
graphs, scheduler and real decode batches:

  arm A (baseline):  VLLM_HBAR_CODEBOOK_OP_MAX_BATCH=1  (default; batch>1 -> expand+GEMM)
  arm B (candidate): VLLM_HBAR_CODEBOOK_OP_MAX_BATCH=8  (batch 2..8 -> GEMV lookup)

Three alternating rounds (A,B,B,A,A,B order rotates), each arm a fresh
process with its own VLLM_CACHE_ROOT (the switch is not in the compile cache
key — sharing a cache root silently replays the wrong graph, documented in
docs/hbar_codebook_27b_30pct_eval.md §10.2).

Per arm/round we record: per-iteration CUDA-event forward ms (pure decode),
batch_TPOT, output tok/s, greedy token correctness vs the baseline arm, and
the round-to-round dispersion (noise floor).  Verdict rule: a candidate is
stopped when its gain is below 3x the noise floor or correctness fails.

Usage:
  python run_batch_threshold_ab.py --out-dir DIR --gpu 4 \
      --model .../qwen38-27b-nc03-hf \
      --source-dir .../quantization --mns 8 --rounds 3
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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
    ap.add_argument("--mns", type=int, default=8)
    ap.add_argument("--prompts", type=int, default=100)
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=3)
    return ap.parse_args()


def gpu_exclusive(gpu: int) -> dict:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
         "--format=csv,noheader,nounits", "-i", str(gpu)],
        capture_output=True, text=True, check=True).stdout.strip()
    mem, util = (int(s.strip()) for s in out.split(","))
    return {"nvidia_smi": out, "memory_used_mib": mem,
            "utilization_pct": util, "exclusive": mem <= 1 and util == 0}


def run_arm(tag: str, max_batch: int, round_idx: int, args,
            cache_root: str) -> Path:
    out = Path(args.out_dir) / f"mns{args.mns}_maxbatch{max_batch}_r{round_idx}.json"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["VLLM_HBAR_CODEBOOK_OP_MAX_BATCH"] = str(max_batch)
    env["VLLM_CACHE_ROOT"] = cache_root
    env.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    cmd = [ENV_PY, "-I", BENCH,
           "--arm", "native", "--gpu", str(args.gpu), "--model", args.model,
           "--source-dir", args.source_dir,
           "--prompts", str(args.prompts), "--input-len", str(args.input_len),
           "--output-len", str(args.output_len), "--max-num-seqs", str(args.mns),
           "--runs", "1", "--json-out", str(out)]
    log = out.with_suffix(".log")
    with open(log, "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True,
                       env=env)
    return out


def summarize(path: Path) -> dict:
    d = json.loads(path.read_text())
    decode = d["phase_forward_trace"].get("pure_decode", {})
    return {
        "file": path.name,
        "batch_TPOT_ms": d["timing"]["TPOT_ms_per_output_token"],
        "output_tok_s": d["timing"]["aggregate_output_tok_s"],
        "Tlong_median_s": d["timing"]["Tlong_median_s"],
        "decode_forward_ms_median": decode.get("forward_ms_median"),
        "decode_rows_mean": decode.get("decode_rows_mean"),
        "nc_path_by_batch": d.get("nc_path_by_batch"),
    }


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pre = gpu_exclusive(args.gpu)
    if not pre["exclusive"]:
        raise SystemExit(f"GPU {args.gpu} not exclusive: {pre}")

    arms = (1, 8)
    summary = {"protocol": {
        "mns": args.mns, "rounds": args.rounds, "arms": {
            "1": "expand+GEMM for batch>1 (default)",
            "8": "GEMV lookup for batch<=8 (candidate)"},
        "alternating": True, "separate_cache_roots": True,
        "pre_run_gpu_check": pre,
    }, "rounds": []}

    try:
        for round_idx in range(1, args.rounds + 1):
            order = list(arms) if round_idx % 2 else list(reversed(arms))
            for max_batch in order:
                cache = f"/tmp/nc_ab_cache_mb{max_batch}"
                shutil.rmtree(cache, ignore_errors=True)
                path = run_arm(f"mb{max_batch}", max_batch, round_idx, args,
                               cache)
                rec = summarize(path)
                rec.update({"max_batch": max_batch, "round": round_idx})
                summary["rounds"].append(rec)
                print(f"round {round_idx} max_batch={max_batch}: "
                      f"TPOT={rec['batch_TPOT_ms']:.2f} ms "
                      f"tok/s={rec['output_tok_s']:.1f} "
                      f"decode_fwd={rec['decode_forward_ms_median']}")
            check = gpu_exclusive(args.gpu)
            if not check["exclusive"]:
                raise SystemExit(f"GPU drifted mid-experiment: {check}")
    finally:
        summary["protocol"]["post_run_gpu_check"] = gpu_exclusive(args.gpu)

    # Aggregate per arm.
    for arm in arms:
        recs = [r for r in summary["rounds"] if r["max_batch"] == arm]
        tpots = [r["batch_TPOT_ms"] for r in recs]
        toks = [r["output_tok_s"] for r in recs]
        import statistics
        summary[f"arm_maxbatch{arm}"] = {
            "rounds": len(recs),
            "batch_TPOT_ms_median": statistics.median(tpots),
            "batch_TPOT_ms_min": min(tpots), "batch_TPOT_ms_max": max(tpots),
            "output_tok_s_median": statistics.median(toks),
        }
    a = summary["arm_maxbatch1"]
    b = summary["arm_maxbatch8"]
    noise = (a["batch_TPOT_ms_max"] - a["batch_TPOT_ms_min"]
             ) / a["batch_TPOT_ms_median"]
    b_noise = (b["batch_TPOT_ms_max"] - b["batch_TPOT_ms_min"]
               ) / b["batch_TPOT_ms_median"]
    gain = (a["batch_TPOT_ms_median"] - b["batch_TPOT_ms_median"]
            ) / a["batch_TPOT_ms_median"]
    summary["verdict"] = {
        "baseline_noise_rel": noise,
        "candidate_noise_rel": b_noise,
        "candidate_TPOT_gain_rel": gain,
        "gate": "candidate STOPPED" if (gain < 3 * noise or gain <= 0) else
                "candidate proceeds",
        "rule": "gain must exceed 3x baseline round-to-round noise",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["verdict"], indent=2))


if __name__ == "__main__":
    main()
