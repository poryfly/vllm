#!/usr/bin/env python
"""Task 5.3: MTP speculative decode performance A/B (alternating rounds).

Two arms on the 30% native model, fixed 512-in/64-out random workload
(RandomDataset seed 0, same as the serving matrix):

  arm A (reference): no speculation
  arm B (candidate): speculative_config={"method": "mtp",
                      "num_speculative_tokens": 3}

Alternating order per round, separate processes and VLLM_CACHE_ROOTs.
Reports per arm/round: batch T1/batch_TPOT (batch-level wall), output tok/s,
and spec-decode metrics (acceptance rate, target evals per accepted token)
from the engine's spec-decode counters when exposed.

Usage:
  python run_mtp_ab.py --out-dir DIR --gpu 5 --model .../qwen38-27b-nc03-hf \
      --source-dir .../quantization --rounds 3
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ENV_PY = "/data2/workscpace/xiongchenhui/envs/vllm_debug/bin/python"
BENCH = ("/data2/workscpace/xiongchenhui/vllm_dev/vllm/tools/"
         "native_codebook/research/benchmark_native_codebook_serving.py")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--gpu", type=int, choices=(4, 5), required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--prompts", type=int, default=100)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    return ap.parse_args()


def gpu_exclusive(gpu: int) -> dict:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
         "--format=csv,noheader,nounits", "-i", str(gpu)],
        capture_output=True, text=True, check=True).stdout.strip()
    mem, util = (int(s.strip()) for s in out.split(","))
    return {"nvidia_smi": out, "memory_used_mib": mem,
            "utilization_pct": util, "exclusive": mem <= 1 and util == 0}


def run_arm(spec: bool, round_idx: int, args, cache_root: str) -> Path:
    tag = f"mns{args.max_num_seqs}_{'mtp' if spec else 'ref'}_r{round_idx}"
    out = Path(args.out_dir) / f"{tag}.json"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["VLLM_CACHE_ROOT"] = cache_root
    env.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    cmd = [ENV_PY, "-I", BENCH,
           "--arm", "native", "--gpu", str(args.gpu), "--model", args.model,
           "--source-dir", args.source_dir,
           "--prompts", str(args.prompts), "--input-len", "512",
           "--output-len", "64", "--max-num-seqs", str(args.max_num_seqs),
           "--runs", "1", "--json-out", str(out)]
    # The serving bench has no speculative flag; drive speculation by a small
    # wrapper env consumed below via a patched entry.
    if spec:
        cmd = [ENV_PY, "-I",
               "/data2/workscpace/xiongchenhui/vllm_dev/.scratch/"
               "nc_mtp_bench_wrapper.py",
               str(BENCH)] + cmd[3:]
    log = out.with_suffix(".log")
    with open(log, "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True,
                       env=env)
    return out


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pre = gpu_exclusive(args.gpu)
    if not pre["exclusive"]:
        raise SystemExit(f"GPU {args.gpu} not exclusive: {pre}")

    summary = {"protocol": {
        "rounds": args.rounds, "alternating": True,
        "spec_tokens": 3, "mns": args.max_num_seqs,
        "workload": "random 512/64, seed 0",
        "pre_run_gpu_check": pre}, "rounds": []}
    try:
        for round_idx in range(1, args.rounds + 1):
            order = [False, True] if round_idx % 2 else [True, False]
            for spec in order:
                cache = f"/tmp/nc_mtp_cache_{spec:d}"
                shutil.rmtree(cache, ignore_errors=True)
                path = run_arm(spec, round_idx, args, cache)
                d = json.loads(path.read_text())
                rec = {
                    "spec": spec, "round": round_idx, "file": path.name,
                    "batch_TPOT_ms": d["timing"]["TPOT_ms_per_output_token"],
                    "output_tok_s": d["timing"]["aggregate_output_tok_s"],
                    "T1_median_s": d["timing"]["T1_median_s"],
                    "Tlong_median_s": d["timing"]["Tlong_median_s"],
                    "decode_fwd_ms": (d["phase_forward_trace"]
                                      .get("pure_decode", {})
                                      .get("forward_ms_median")),
                }
                summary["rounds"].append(rec)
                print(f"round {round_idx} {'mtp' if spec else 'ref'}: "
                      f"TPOT {rec['batch_TPOT_ms']:.1f} ms "
                      f"tok/s {rec['output_tok_s']:.1f} "
                      f"decode {rec['decode_fwd_ms']}")
    finally:
        summary["protocol"]["post_run_gpu_check"] = gpu_exclusive(args.gpu)

    for spec in (False, True):
        recs = [r for r in summary["rounds"] if r["spec"] == spec]
        summary["ref" if not spec else "mtp"] = {
            "rounds": len(recs),
            "batch_TPOT_ms_median": statistics.median(
                r["batch_TPOT_ms"] for r in recs),
            "output_tok_s_median": statistics.median(
                r["output_tok_s"] for r in recs),
        }
    ref, mtp = summary["ref"], summary["mtp"]
    ref_noise = (max(r["batch_TPOT_ms"] for r in summary["rounds"]
                     if not r["spec"])
                 - min(r["batch_TPOT_ms"] for r in summary["rounds"]
                       if not r["spec"])) / ref["batch_TPOT_ms_median"]
    gain = (ref["batch_TPOT_ms_median"] - mtp["batch_TPOT_ms_median"]
            ) / ref["batch_TPOT_ms_median"]
    summary["verdict"] = {
        "ref_noise_rel": ref_noise,
        "tpot_gain_rel": gain,
        "note": "gain is per-request batch_TPOT; accepted-token normalised "
                "throughput gain is output_tok_s ratio minus TTFT share",
        "output_tok_s_ratio": (mtp["output_tok_s_median"]
                               / ref["output_tok_s_median"]),
        "gate": "MTP proceeds to 5.3 acceptance-rate analysis" if gain > 0
        else "MTP stopped: decode slower with speculation",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["verdict"], indent=2))


if __name__ == "__main__":
    main()
