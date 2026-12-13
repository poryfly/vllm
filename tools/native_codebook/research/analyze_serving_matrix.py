#!/usr/bin/env python
"""Summarize benchmark_native_codebook_serving.py matrix outputs.

Reads the per-arm JSONs produced by benchmark_native_codebook_serving.py and
prints the comparison tables with explicit units. No GPU needed.

Metric-name discipline (docs/native_codebook_perf_methodology.md, spec
`native-codebook-serving-optimization` "Baseline metrics preserve their
scope"):

  - **batch-level `T1` / `batch_TPOT`**: offline wall-clock over the whole
    `llm.generate(prompt_list, ...)` batch, amortized per generated token.
    `T1` ≈ the whole batch's first-token wall (all requests prefilled
    together), `batch_TPOT = (T_long - T1) / (output_len - 1)` is the batch
    step time averaged over requests, NOT a per-request latency.
  - **online per-request `TTFT` / `TPOT`**: server-side per-request
    statistics from `vllm bench serve` (e.g. nc_bursty results). These are
    different quantities and must never share a column name with the batch
    metrics above.
  - `phase_forward_trace`: CUDA-event ms per runner iteration
    (execute_model), i.e. ms/step for that phase — again not comparable to
    either of the two above without dividing by that iteration's row count.

The analyzer renames the old "TTFT (T1 median, s)" / "TPOT (ms/output token)"
labels to the batch-scoped names and asserts the per-iteration trace
invariants (phase classification, padding sanity, rows reconciliation).
"""

import json
import sys
from pathlib import Path


def load(out_dir, name):
    path = Path(out_dir) / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def fmt(x, nd=3):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "-"


def phase_summary(record, phase):
    trace = record.get("phase_forward_trace", {}).get(phase, {})
    if not trace.get("iterations"):
        return None
    return trace


def check_iteration_invariants(rec, tag, problems):
    """Assert phase / rows / padding invariants on the per-iteration trace.

    Spec: "Phase and batch attribution is explicit" — every iteration must be
    classifiable into exactly one phase (pure_prefill / pure_decode / mixed /
    idle scheduler no-op), prefill_rows+decode_rows must reconcile with
    actual rows, and padded rows must never undercut actual.  A zero-row
    iteration with a ~3 us forward is a scheduler no-op (idle step between
    batches), not a broken attribution.
    """
    iters = prefills = decodes = mixeds = idles = unclassified = 0
    padding_excess = []
    row_mismatch = []
    for i, it in enumerate(rec.get("iterations", [])):
        pre = it.get("prefill_rows", 0) or 0
        dec = it.get("decode_rows", 0) or 0
        act = it.get("actual_rows")
        pad = it.get("padded_rows")
        sched = it.get("scheduler_rows", 0) or 0
        if pre and dec:
            mixeds += 1
        elif pre:
            prefills += 1
        elif dec:
            decodes += 1
        elif sched == 0 and (act is None or act == 0) and \
                (pad is None or pad == 0):
            idles += 1
        else:
            unclassified += 1
        if act is not None and (pre or dec) and pre + dec != act:
            row_mismatch.append((i, pre, dec, act))
        if pad is not None and act is not None and pad < act:
            padding_excess.append((i, act, pad))
        iters += 1

    if unclassified:
        problems.append(
            f"{tag}: {unclassified}/{iters} iterations have rows but are "
            f"neither prefill, decode nor mixed — phase attribution is broken")
    if row_mismatch:
        i, pre, dec, act = row_mismatch[0]
        problems.append(
            f"{tag}: prefill_rows+decode_rows != actual_rows in "
            f"{len(row_mismatch)} iterations (first: #{i} "
            f"{pre}+{dec} != {act})")
    if padding_excess:
        i, act, pad = padding_excess[0]
        problems.append(
            f"{tag}: padded_rows < actual_rows in {len(padding_excess)} "
            f"iterations (first: #{i} pad={pad} < act={act})")

    # Phase summary block must agree with the raw iteration classification.
    trace = rec.get("phase_forward_trace", {})
    for phase, expected_count in (("pure_prefill", prefills),
                                  ("pure_decode", decodes),
                                  ("mixed", mixeds)):
        reported = trace.get(phase, {}).get("iterations", 0)
        if reported != expected_count:
            problems.append(
                f"{tag}: phase_forward_trace[{phase}].iterations={reported} "
                f"!= recomputed {expected_count} from raw iterations")
    classified = prefills + decodes + mixeds + idles + unclassified
    if classified != iters:
        problems.append(
            f"{tag}: phase classification counts {classified} != "
            f"{iters} total iterations")
    return prefills, decodes, mixeds


def main(out_dir):
    found = sorted({p.name.split("_")[0] for p in Path(out_dir).glob("mns*_*.json")},
                    key=lambda s: int(s[3:]))
    names = [m for m in found if m != "smoke"]
    rows = {}
    for mns in names:
        for arm in ("dense", "native"):
            rec = load(out_dir, f"{mns}_{arm}")
            if rec is None:
                print(f"MISSING: {mns}_{arm}.json")
                continue
            rows[(mns, arm)] = rec

    problems = []
    for (mns, arm), rec in sorted(rows.items()):
        check_iteration_invariants(rec, f"{mns}_{arm}", problems)

    print("== end-to-end (median of 3 runs, wall; BATCH-level metrics) ==")
    print("   T1 = wall of the whole batch's first-token generate() call")
    print("   batch_TPOT = (T_long - T1)/(output_len-1), amortized over the")
    print("   batch — NOT the online per-request TPOT of `vllm bench serve`.")
    print(f"{'cfg':>6} {'metric':>38} {'dense':>12} {'native':>12} {'n/d':>8}")
    for mns in names:
        d, n = rows.get((mns, "dense")), rows.get((mns, "native"))
        if not d or not n:
            continue
        for label, key in (
            ("batch T1 median (s)", "T1_median_s"),
            ("batch T64 median (s)", "Tlong_median_s"),
            ("batch_TPOT (ms/output token, amortized)",
             "TPOT_ms_per_output_token"),
            ("batch delta wall (ms/output token)",
             "delta_wall_ms_per_output_token"),
            ("aggregate output tok/s", "aggregate_output_tok_s"),
        ):
            dv, nv = d["timing"][key], n["timing"][key]
            ratio = nv / dv if dv else float("nan")
            print(f"{mns:>6} {label:>38} {fmt(dv):>12} {fmt(nv):>12} "
                  f"{fmt(ratio, 3):>8}")
        # raw samples for noise assessment
        print(f"{mns:>6}   dense T64 samples  : "
              f"{[round(x, 2) for x in d['timing']['Tlong_samples_s']]}")
        print(f"{mns:>6}   native T64 samples : "
              f"{[round(x, 2) for x in n['timing']['Tlong_samples_s']]}")

    print("\n== runner-iteration trace (CUDA-event ms/iteration, one replay) ==")
    for mns in names:
        d, n = rows.get((mns, "dense")), rows.get((mns, "native"))
        if not d or not n:
            continue
        print(f"-- {mns} --")
        for phase in ("pure_prefill", "pure_decode", "mixed"):
            sd, sn = phase_summary(d, phase), phase_summary(n, phase)
            if not sd and not sn:
                continue
            for tag, s in (("dense", sd), ("native", sn)):
                if not s:
                    print(f"  {phase:>13} {tag:>7}  none")
                    continue
                print(f"  {phase:>13} {tag:>7} iters={s['iterations']:>3} "
                      f"fwd_ms med={fmt(s['forward_ms_median'])} "
                      f"mean={fmt(s['forward_ms_mean'])} "
                      f"rows={fmt(s['actual_rows_mean'], 1)} "
                      f"pad={fmt(s['padded_rows_mean'], 1)} "
                      f"dec_rows={fmt(s['decode_rows_mean'], 1)} "
                      f"pf_rows={fmt(s['prefill_rows_mean'], 1)}")

    print("\n== decode batch histogram (native, pure_decode iterations) ==")
    for mns in names:
        n = rows.get((mns, "native"))
        if not n:
            continue
        hist = {}
        for it in n.get("iterations", []):
            if it.get("prefill_rows", 0) == 0 and it.get("decode_rows", 0) > 0:
                b = it["decode_rows"]
                hist[b] = hist.get(b, 0) + 1
        print(f"  {mns}: {dict(sorted(hist.items()))}")

    print("\n== workload fingerprint check ==")
    for (mns, arm), rec in sorted(rows.items()):
        w = rec["workload"]
        print(f"  {mns}_{arm}: prompts={w['prompts']} in={w['input_len']} "
              f"out={w['output_len']} mns={w['max_num_seqs']} gpu={rec['gpu']} "
              f"phys={rec['gpu_physical_id']}")

    if problems:
        print("\n== INVARIANT FAILURES ==")
        for p in problems:
            print(f"  FAIL {p}")
        sys.exit(1)
    print("\nall phase/padding invariants passed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         "/data2/workscpace/xiongchenhui/vllm_dev/.scratch/nc_serving_20261209")
