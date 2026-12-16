#!/usr/bin/env python
"""Bursty-arrival serving A/B harness for hbar_codebook (spec D1/D8).

Drives the full bursty protocol the `native-codebook-serving-optimization`
spec requires, fixing the gaps of the 2026-12-09 ad-hoc run:

1. **Repeated rounds per rate**: every arm x rate runs N rounds (default 3),
   reporting per-round values plus the dispersion across rounds.  A single
   bursty run is an observation, not a statistic.
2. **Alternating arm order**: round k starts with `native` if k is even,
   `dense` if odd, and the other arm runs immediately after on the same
   server pair, so slow server-state drift hits both arms equally.
3. **Server start time**: each server records its startup timestamp
   (from the server log's "Starting vLLM server on" line) into every result
   JSON, so queue growth can be attributed to a server's age.
4. **Server-side queue histogram diff**: `/metrics` is scraped before and
   after each round; the *delta* of `vllm:request_queue_time_seconds_*`
   (count / sum / buckets) and `vllm:num_requests_waiting` gauges is stored,
   not the cumulative value.
5. **Per-rate new preemptions**: `vllm:num_preemptions_total` is cumulative;
   each round stores the pre- and post-value and the added count per rate
   level (rate_k minus rate_{k-1} post-values within the same server).

Everything lands in one summary JSON (one per experiment) that embeds an
experiment_manifest per arm, so `experiment_manifest.py check` can validate
it.

Usage (smoke-scale example; the real matrix uses more prompts):

    python run_bursty_ab.py --out-dir /path/to/out \
        --dense-model /data2/.cache/modelscope/models/Qwen/Qwen3.8-27B \
        --native-model .../qwen38-27b-nc03-hf \
        --source-dir .../vllm/vllm/model_executor/layers/quantization \
        --gpu 4 --rates 1.0 --rounds 1 --prompts 8 --input-len 512 \
        --output-len 64 --smoke
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from experiment_manifest import build_manifest  # noqa: E402

ENV_PY = "/data2/workscpace/xiongchenhui/envs/vllm_debug/bin/python"
OVERLAY = "/data2/workscpace/xiongchenhui/vllm_dev/.scratch/nc_overlay.py"
SERVE = "/data2/workscpace/xiongchenhui/vllm_dev/.scratch/nc_serve.py"

PORT = 8120
PORT_DENSE = 8121


def port_for(arm: str) -> int:
    return PORT if arm == "native" else PORT_DENSE


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dense-model", required=True)
    ap.add_argument("--native-model", required=True)
    ap.add_argument("--source-dir", default=None)
    ap.add_argument("--gpu", type=int, choices=(4, 5), required=True)
    ap.add_argument("--rates", type=float, nargs="+", default=[1.0, 2.0])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--prompts", type=int, default=240)
    ap.add_argument("--input-len", type=int, default=1536)
    ap.add_argument("--output-len", type=int, default=512)
    ap.add_argument("--max-num-seqs", type=int, default=500)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--speculative-config", default=None,
                    help="JSON string forwarded to both arms' vllm serve "
                         "as --speculative-config (e.g. MTP). Default: off.")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run that only checks result-file fields")
    return ap.parse_args()


def scrape_metrics(port: int) -> dict[str, dict]:
    """Fetch /metrics and parse the counters/histograms we diff later."""
    text = urllib.request.urlopen(
        f"http://127.0.0.1:{port}/metrics", timeout=30).read().decode()
    out: dict[str, dict] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"([a-zA-Z_:0-9]+)(\{[^}]*\})?\s+([^\s]+)", line)
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or "", m.group(3)
        if not any(k in name for k in (
                "request_queue_time_seconds", "num_requests_waiting",
                "num_preemptions", "request_num_preemptions")):
            continue
        key = f"{name}{labels}"
        if name.endswith("_bucket"):
            out.setdefault(name, {})[labels] = float(value)
        else:
            out[key] = {"name": name, "value": float(value)}
    # buckets stored per-metric for easy diffing
    hist: dict[str, dict] = {}
    for k, v in out.items():
        if isinstance(v, dict) and "value" in v:
            hist[k] = v["value"]
    return {"scalars": hist, "buckets": {
        n: d for n, d in out.items() if isinstance(n, str) and n.endswith("_bucket")}}


def diff_metrics(pre: dict, post: dict) -> dict:
    """Delta of queue/preemption metrics across one benchmark round."""
    scalars = {}
    for key in set(pre["scalars"]) | set(post["scalars"]):
        a = pre["scalars"].get(key)
        b = post["scalars"].get(key)
        if a is None or b is None:
            continue
        if "num_requests_waiting" in key:
            scalars[key + "_pre"] = a
            scalars[key + "_post"] = b  # gauge: report both ends
        else:
            scalars[key + "_delta"] = b - a
    # Label-free aliases (Prometheus keys carry {engine, model_name} labels;
    # the summary and docs quote the bare metric names).
    for bare, tagged in (
        ("vllm:num_preemptions_total",
         "vllm:num_preemptions_total{"),
        ("vllm:request_queue_time_seconds_count",
         "vllm:request_queue_time_seconds_count{"),
        ("vllm:request_queue_time_seconds_sum",
         "vllm:request_queue_time_seconds_sum{"),
    ):
        match = [k for k in scalars if k.startswith(tagged) and k.endswith("_delta")]
        if match:
            scalars[bare + "_delta"] = scalars[match[0]]
    bucket_deltas = {}
    for name, buckets in post.get("buckets", {}).items():
        pre_b = pre.get("buckets", {}).get(name, {})
        bucket_deltas[name] = {
            lbl: b - pre_b.get(lbl, b) for lbl, b in buckets.items()}
    return {"scalars": scalars, "bucket_deltas": bucket_deltas}


def wait_for_server(port: int, log_path: Path, timeout: int = 1800) -> float:
    """Wait for 'Starting vLLM server'; return the startup wall time (s)."""
    t0 = time.perf_counter()
    ready = re.compile(r"Starting vLLM server on")
    while time.perf_counter() - t0 < timeout:
        if log_path.exists() and ready.search(log_path.read_text(errors="ignore")):
            for _ in range(120):
                try:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=5)
                    return time.perf_counter() - t0
                except Exception:
                    time.sleep(5)
            break
        time.sleep(5)
    raise RuntimeError(f"server on port {port} not ready within {timeout}s")


def start_server(arm: str, model: str, args, out_dir: Path,
                 env_extra: dict[str, str]) -> tuple[subprocess.Popen, Path, float]:
    port = port_for(arm)
    log_path = out_dir / f"server_{arm}_{port}.log"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    env.update(env_extra)
    # Task 3.4 driver flips this env between the base and expansion runs.
    selector = os.environ.get("NC_PEXP_ARM_SELECTOR")
    if selector:
        env["VLLM_HBAR_CODEBOOK_PERSISTENT_EXPANSIONS"] = selector
    cmd = [ENV_PY, OVERLAY, SERVE, "serve", model,
           "--dtype", "bfloat16", "--port", str(port),
           "--max-model-len", str(args.max_model_len),
           "--gpu-memory-utilization", "0.85",
           "--no-enable-prefix-caching",
           "--max-num-seqs", str(args.max_num_seqs)]
    if args.speculative_config:
        cmd += ["--speculative-config", args.speculative_config]
    if arm == "native":
        if not args.source_dir:
            raise RuntimeError("native arm needs --source-dir")
        # nc_overlay already shadows site-packages from the repo.
        pass
    proc = subprocess.Popen(cmd, stdout=open(log_path, "w"),
                            stderr=subprocess.STDOUT, env=env)
    startup_s = wait_for_server(port, log_path)
    return proc, log_path, startup_s


def server_start_time(log_path: Path) -> str:
    """First timestamped log line == server process start; the 'Starting
    vLLM server on' line itself is untimestamped."""
    text = log_path.read_text(errors="ignore")
    if "Starting vLLM server on" not in text:
        return "not-ready-line"
    m = re.search(r"INFO (\d{2}-\d{2} \d{2}:\d{2}:\d{2})", text)
    return m.group(1) if m else "unknown"


def bench_one_round(arm: str, rate: float, round_idx: int, args,
                    out_dir: Path) -> dict:
    port = port_for(arm)
    tag = f"{arm}_rate{rate:g}_r{round_idx}"
    json_out = out_dir / f"bench_{tag}.json"
    log_out = out_dir / f"bench_{tag}.log"
    cmd = [ENV_PY, "-m", "vllm.entrypoints.cli.main", "bench", "serve",
           "--backend", "vllm", "--host", "127.0.0.1", "--port", str(port),
           "--endpoint", "/v1/completions",
           "--model", (args.native_model if arm == "native" else args.dense_model),
           "--dataset-name", "random", "--random-input-len", str(args.input_len),
           "--random-output-len", str(args.output_len),
           "--random-range-ratio", "0.0",
           "--num-prompts", str(args.prompts),
           "--request-rate", str(rate), "--burstiness", "1.0",
           "--ignore-eos", "--num-warmups", "0",
           "--save-result", "--result-filename", str(json_out)]
    pre = scrape_metrics(port)
    t_start = datetime.datetime.now().isoformat()
    with open(log_out, "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
    post = scrape_metrics(port)
    result = json.loads(json_out.read_text())
    result["server_start_time"] = server_start_time(
        out_dir / f"server_{arm}_{port_for(arm)}.log")
    result["round_started_at"] = t_start
    result["metrics_diff"] = diff_metrics(pre, post)
    result["metrics_pre"] = {"scalars": {
        k: v for k, v in pre["scalars"].items()
        if "preemption" in k or "queue_time_seconds_count" in k}}
    result["metrics_post"] = {"scalars": {
        k: v for k, v in post["scalars"].items()
        if "preemption" in k or "queue_time_seconds_count" in k}}
    json_out.write_text(json.dumps(result, indent=2))
    return result


def stop(proc: subprocess.Popen):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke_marker = out_dir / "summary.json"

    from experiment_manifest import validate_manifest  # noqa: F401

    # GPU exclusivity check before/after each server (rule A0).
    def gpu_check():
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits", "-i", str(args.gpu)],
            capture_output=True, text=True, check=True).stdout.strip()
        mem, util = (int(s.strip()) for s in out.split(","))
        return {"nvidia_smi": out, "memory_used_mib": mem,
                "utilization_pct": util, "exclusive": mem <= 1 and util == 0}

    pre_check = gpu_check()
    if not pre_check["exclusive"]:
        raise SystemExit(f"GPU {args.gpu} not exclusive: {pre_check}")

    arms = ("dense", "native")
    summary: dict = {
        "protocol": {
            "rounds_per_rate": args.rounds,
            "alternating_arm_order": True,
            "server_placement": "sequential per round (one arm on the GPU at "
                                 "a time; H20 96GB cannot host both 27B arms)",
            "rates": args.rates,
            "prompts": args.prompts, "input_len": args.input_len,
            "output_len": args.output_len, "max_num_seqs": args.max_num_seqs,
            "gpu": args.gpu, "smoke": args.smoke,
            "pre_run_gpu_check": pre_check,
        },
        "rounds": [],
    }

    def run_round_for_arm(arm: str, round_idx: int):
        """Start the arm's server, run every rate, stop the server.

        Server placement is sequential: only one 27B arm occupies the GPU at
        a time.  Alternating order means round k starts with a different arm,
        and within a round the arms run back-to-back so slow machine-level
        drift hits both equally (within what a restart can control).
        """
        model = args.native_model if arm == "native" else args.dense_model
        proc, log_path, startup_s = start_server(arm, model, args, out_dir, {})
        try:
            for rate in args.rates:
                res = bench_one_round(arm, rate, round_idx, args, out_dir)
                manifest = build_manifest(
                    arm=arm, model=model, tokenizer=model, seed=0,
                    workload={"num_prompts": args.prompts,
                              "input_len": args.input_len,
                              "output_len": args.output_len,
                              "max_num_seqs": args.max_num_seqs},
                    gpu=args.gpu,
                    cache_root=os.environ.get("VLLM_CACHE_ROOT", "default"),
                    cuda_graph=True, prefix_caching=False,
                    source_dir=args.source_dir,
                    started_at=res["round_started_at"],
                )
                res["manifest"] = manifest
                res["server_startup_s"] = startup_s
                tag = f"{arm}_rate{rate:g}_r{round_idx}"
                (out_dir / f"bench_{tag}.json").write_text(
                    json.dumps(res, indent=2))
                summary["rounds"].append({
                    "arm": arm, "rate": rate, "round": round_idx,
                    "file": f"bench_{tag}.json",
                    "server_startup_s": startup_s,
                    "mean_ttft_ms": res.get("mean_ttft_ms"),
                    "p99_ttft_ms": res.get("p99_ttft_ms"),
                    "mean_tpot_ms": res.get("mean_tpot_ms"),
                    "p99_tpot_ms": res.get("p99_tpot_ms"),
                    "request_throughput": res.get("request_throughput"),
                    "output_throughput": res.get("output_throughput"),
                    "queue_count_delta": res["metrics_diff"]["scalars"].get(
                        "vllm:request_queue_time_seconds_count_delta"),
                    "queue_sum_delta_s": res["metrics_diff"]["scalars"].get(
                        "vllm:request_queue_time_seconds_sum_delta"),
                    "preemptions_added": res["metrics_diff"]["scalars"].get(
                        "vllm:num_preemptions_total_delta"),
                })
        finally:
            stop(proc)
        # The GPU must return to exclusive-idle before the other arm starts.
        for _ in range(60):
            check = gpu_check()
            if check["exclusive"]:
                return
            time.sleep(5)
        raise SystemExit(
            f"GPU {args.gpu} did not return to idle after stopping {arm}: "
            f"{check}")

    try:
        for round_idx in range(1, args.rounds + 1):
            order = list(arms) if round_idx % 2 else list(reversed(arms))
            for arm in order:
                run_round_for_arm(arm, round_idx)

        # Per-rate added preemptions within a fresh server: each arm's server
        # restarts per round, so round-1 counters start from zero; "added"
        # is the delta of the post-round cumulative value across rates.
        preempt_per_rate = {}
        for arm in arms:
            seq = [r for r in summary["rounds"]
                   if r["arm"] == arm and r["round"] == 1]
            seq.sort(key=lambda r: r["rate"])
            prev_post = 0.0
            entries = []
            for r in seq:
                res = json.loads((out_dir / r["file"]).read_text())
                post = res["metrics_post"]["scalars"].get(
                    "vllm:num_preemptions_total")
                added = (post or 0) - prev_post if post is not None else None
                entries.append({"rate": r["rate"], "cumulative_post": post,
                                "added_vs_prev_rate": added})
                prev_post = post or 0
            preempt_per_rate[arm] = entries
        summary["preemptions_per_rate"] = preempt_per_rate

        post_check = gpu_check()
        summary["protocol"]["post_run_gpu_check"] = post_check
    finally:
        pass

    smoke_marker.write_text(json.dumps(summary, indent=2))
    required_fields = [
        "server_start_time", "round_started_at", "metrics_diff",
        "metrics_pre", "metrics_post", "manifest",
    ]
    for r in summary["rounds"]:
        res = json.loads((out_dir / r["file"]).read_text())
        missing = [f for f in required_fields if f not in res]
        if missing:
            raise SystemExit(f"{r['file']} missing fields: {missing}")
    print(json.dumps(summary, indent=2)[:4000])
    print(f"\nsummary written to {smoke_marker}; "
          f"{len(summary['rounds'])} round records, all fields present")


if __name__ == "__main__":
    main()
