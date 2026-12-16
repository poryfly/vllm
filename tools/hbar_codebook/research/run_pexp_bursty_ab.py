#!/usr/bin/env python
"""Task 3.4: repeated bursty A/B for persistent-expansion Pareto points.

Runs the bursty harness (run_bursty_ab.py) twice on the native model with
VLLM_HBAR_CODEBOOK_PERSISTENT_EXPANSIONS unset (base) then =ALL (expansion arm) on the
same GPU.  Each run uses its own out-dir, ports, and VLLM_CACHE_ROOT; the
result JSONs carry the same per-round SLO + queue-diff + preemption fields,
so the two runs are directly comparable at fixed total memory.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_PY = "/data2/workscpace/xiongchenhui/envs/vllm_debug/bin/python"


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=int, choices=(4, 5), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--rates", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    ap.add_argument("--prompts", type=int, default=120)
    args = ap.parse_args()

    base = Path(args.out_dir)
    base.mkdir(parents=True, exist_ok=True)
    runs = {}
    for tag, selector in (("base", ""), ("pexp", "ALL")):
        out = base / tag
        out.mkdir(exist_ok=True)
        env = dict(os.environ)
        if selector:
            env["NC_PEXP_ARM_SELECTOR"] = selector
        else:
            env.pop("NC_PEXP_ARM_SELECTOR", None)
        cmd = [ENV_PY, "-I", str(HERE / "run_bursty_ab.py"),
               "--out-dir", str(out), "--gpu", str(args.gpu),
               "--dense-model", args.model, "--native-model", args.model,
               "--source-dir", args.source_dir,
               "--rounds", str(args.rounds), "--rates",
               *[str(r) for r in args.rates], "--prompts", str(args.prompts)]
        log = (out / "harness.log").open("w")
        # The bursty harness starts both arms' servers; pass the same model for
        # both and let NC_PEXP_ARM_SELECTOR only affect the native one.
        ret = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                             env=env)
        runs[tag] = {"returncode": ret.returncode, "dir": str(out)}
        print(f"{tag}: rc={ret.returncode}")

    # Aggregate SLO comparison from the two summaries.
    def load(tag):
        p = base / tag / "summary.json"
        return json.loads(p.read_text()) if p.exists() else None

    comp = {}
    for tag in ("base", "pexp"):
        s = load(tag)
        if s:
            rounds = [r for r in s["rounds"]]
            import statistics
            comp[tag] = {
                "rounds": len(rounds),
                "ttft_p50_ms_median": statistics.median(
                    r["mean_ttft_ms"] for r in rounds if r["mean_ttft_ms"]),
                "ttft_p99_ms_median": statistics.median(
                    r["p99_ttft_ms"] for r in rounds if r["p99_ttft_ms"]),
                "tpot_mean_ms_median": statistics.median(
                    r["mean_tpot_ms"] for r in rounds if r["mean_tpot_ms"]),
                "output_tok_s_median": statistics.median(
                    r["output_throughput"] for r in rounds
                    if r["output_throughput"]),
            }
    (base / "comparison.json").write_text(json.dumps(
        {"runs": runs, "comparison": comp}, indent=2))
    print(json.dumps(comp, indent=2))


if __name__ == "__main__":
    main()
