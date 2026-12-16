#!/usr/bin/env python
"""GEMV gather micro-tuning grid: cache modifier x tile shape (exp. 17).

Sweeps the VLLM_HBAR_CODEBOOK_GEMV_* parameterization added in task 1.1 over
  cache_mod   in {"", ".ca", ".cg"}   (codebook gather tl.load modifier)
  block_blocks in {16, 32, 64, 128}   (coded-block tile; default heuristic=64)
on the three real nc03 geometries, batch {1, 8, 64}, with CUDA-graph replay
timing, true alternating A/B rounds (each round times every combo once, so
thermal drift hits all arms equally), a per-combo noise floor, and
correctness vs the expand reference for EVERY combo.

BLOCK_W is not swept: it is the codebook entry width (8), fixed by the
checkpoint. GROUP_SIZE stays 1 on nc03 (per-row codes; >1 needs the plan-B
shared-codeword format). 12 combos, all expected correctness=True.

Usage (GPU 4/5 only, exclusive):

  CUDA_VISIBLE_DEVICES=4 python probe_gemv_microtune.py \
      --model .../qwen38-27b-nc03-hf \
      --source-dir .../vllm/model_executor/layers/quantization \
      --gpu 4 --json-out out.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--gpu", type=int, choices=(4, 5), required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 64])
    ap.add_argument("--cache-mods", nargs="+", default=["", ".ca", ".cg"])
    ap.add_argument("--block-blocks", type=int, nargs="+",
                    default=[16, 32, 64, 128])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--json-out", required=True)
    return ap.parse_args()


def load_native(source_dir: str):
    import importlib.util

    import vllm.model_executor.layers.quantization as quant_package

    loaded = {}
    for name in ("hbar_codebook_triton", "hbar_codebook"):
        path = Path(source_dir) / f"{name}.py"
        spec = importlib.util.spec_from_file_location(
            f"vllm.model_executor.layers.quantization.{name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        setattr(quant_package, name, module)
        loaded[name] = module
    return loaded


def load_projection(model_dir: str, prefix: str) -> dict:
    import os

    from safetensors import safe_open

    idx = json.load(open(os.path.join(model_dir,
                                      "model.safetensors.index.json")))
    wm = idx["weight_map"]
    out = {}
    for suffix in ("codebooks", "codes", "scales", "coded_block_indices"):
        name = f"{prefix}.{suffix}"
        with safe_open(os.path.join(model_dir, wm[name]),
                       framework="pt") as f:
            out[suffix] = f.get_tensor(name).cuda()
    return out


GEOMETRIES = (
    ("gate/up", "model.language_model.layers.0.mlp.gate_proj", 5120),
    ("down", "model.language_model.layers.0.mlp.down_proj", 17408),
    ("K128", "model.language_model.layers.3.self_attn.k_proj", 5120),
)


def expand_reference(t, x, module):
    codes, books, scales, cidx = (t["codes"], t["codebooks"],
                                  t["scales"], t["coded_block_indices"])
    rows, nc, _ = codes.shape
    bw = books.shape[3]
    w = torch.empty(rows, nc * bw, device=x.device, dtype=torch.bfloat16)
    module.hbar_codebook_expand_weight(
        codes, books, scales, cidx, None, None, w, contiguous=False)
    return torch.nn.functional.linear(x, w)


def capture_graph(fn):
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    return g


def time_replay(g, reps: int) -> float:
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(reps):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def _preflight_exclusive(gpu: int) -> dict:
    """nvidia-smi BEFORE this process creates its CUDA context, so the
    reading cannot mistake our own context memory for a contaminant (the
    end-of-run manifest snapshot necessarily includes ourselves)."""
    import subprocess
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
         "--format=csv,noheader,nounits", "-i", str(gpu)],
        capture_output=True, text=True, timeout=30, check=True)
    mem, util = (int(s.strip()) for s in out.stdout.strip().split(","))
    return {"memory_used_mib": mem, "utilization_pct": util,
            "exclusive": mem <= 1 and util == 0}


def main():
    args = parse_args()
    import os

    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    # The probe passes overrides explicitly per arm; env switches must not
    # leak into the grid.
    for var in ("VLLM_HBAR_CODEBOOK_GEMV_CACHE_MOD", "VLLM_HBAR_CODEBOOK_GEMV_BLOCK_BLOCKS",
                "VLLM_HBAR_CODEBOOK_GEMV_BLOCK_W", "VLLM_HBAR_CODEBOOK_GEMV_GROUP_SIZE"):
        os.environ.pop(var, None)
    preflight = _preflight_exclusive(args.gpu)
    print(f"pre-flight GPU {args.gpu}: {preflight}")
    if not preflight["exclusive"]:
        raise SystemExit(f"GPU {args.gpu} not exclusive pre-run; aborting "
                         f"rather than collecting suspect timing")
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    assert "H20" in props.name, props.name

    module = load_native(args.source_dir)["hbar_codebook_triton"]
    from experiment_manifest import build_manifest

    grid = [(cm, bb) for cm in args.cache_mods for bb in args.block_blocks]
    print(f"grid: {len(grid)} combos x batches {args.batches} x "
          f"{args.rounds} alternating rounds")

    results = []
    for tag, prefix, in_f in GEOMETRIES:
        t = load_projection(args.model, prefix)
        codes, books = t["codes"], t["codebooks"]
        rows, nc, _ = codes.shape
        K, bw = books.shape[2], books.shape[3]
        print(f"\n=== {tag}: rows={rows} nc={nc} K={K} in={in_f} ===")

        g = torch.Generator(device="cuda").manual_seed(0)
        for batch in args.batches:
            x = torch.randn(batch, in_f, device="cuda",
                            dtype=torch.bfloat16, generator=g) * 0.1
            ref = expand_reference(t, x, module)

            graphs = {}
            for cm, bb in grid:
                def run(cm=cm, bb=bb):
                    return module.hbar_codebook_gemv(
                        x, codes, books, t["scales"],
                        t["coded_block_indices"], None, None, None,
                        "identity", None, group_size=1,
                        cache_mod=cm, block_blocks=bb)

                out = run()  # correctness on the plain call, pre-graph
                ok = bool(torch.allclose(out.float(), ref.float(),
                                         atol=2e-2, rtol=2e-2))
                graphs[(cm, bb)] = (capture_graph(run), ok)

            samples = {(cm, bb): [] for cm, bb in grid}
            for _round in range(args.rounds):
                for cm, bb in grid:  # alternating: every combo once per round
                    samples[(cm, bb)].append(
                        time_replay(graphs[(cm, bb)][0], args.reps))

            base_key = ("", 64)
            base_med = statistics.median(samples[base_key])
            for cm, bb in grid:
                s = samples[(cm, bb)]
                med = statistics.median(s)
                noise = (max(s) - min(s)) / med if med else 0.0
                rec = {
                    "geometry": tag, "prefix": prefix, "batch": batch,
                    "rows": rows, "nc": nc, "K": K, "in_features": in_f,
                    "cache_mod": cm or "default", "block_blocks": bb,
                    "group_size": 1,
                    "correct_vs_expand_ref": graphs[(cm, bb)][1],
                    "graph_ms_median": med, "graph_ms_samples": s,
                    "noise_rel": noise,
                    "speedup_vs_default": base_med / med if med else 0.0,
                }
                results.append(rec)
            best = max((r for r in results
                        if r["geometry"] == tag and r["batch"] == batch),
                       key=lambda r: r["speedup_vs_default"])
            print(f"  batch={batch}: baseline {base_med:.3f} ms, best "
                  f"cache_mod={best['cache_mod']} BB={best['block_blocks']} "
                  f"{best['graph_ms_median']:.3f} ms "
                  f"({best['speedup_vs_default']:.3f}x)")

    manifest = build_manifest(
        arm="gemv-gather-microtune-grid", model=args.model,
        tokenizer=args.model, seed=0,
        workload={"num_prompts": 0, "input_len": 0, "output_len": 0,
                  "max_num_seqs": max(args.batches)},
        gpu=args.gpu, cache_root=os.environ.get("VLLM_CACHE_ROOT", "default"),
        cuda_graph=True, prefix_caching=False,
        source_dir=args.source_dir,
        native_modules={name: str(Path(args.source_dir) / f"{name}.py")
                        for name in ("hbar_codebook",
                                     "hbar_codebook_triton")},
        started_at="",
    )
    n_bad = sum(1 for r in results if not r["correct_vs_expand_ref"])
    Path(args.json_out).write_text(json.dumps(
        {"results": results, "grid": {"cache_mods": args.cache_mods,
                                      "block_blocks": args.block_blocks},
         "n_combos": len(grid), "n_incorrect": n_bad,
         "preflight_exclusive": preflight,
         "manifest": manifest}, indent=2))
    print(f"\n{len(results)} records, incorrect={n_bad} -> {args.json_out}")
    sys.exit(0 if n_bad == 0 else 1)


if __name__ == "__main__":
    main()
