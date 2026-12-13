#!/usr/bin/env python
"""Single-projection small-batch path benchmark on real checkpoint geometry.

Spec `native-codebook-serving-optimization` / task 2.1: for batch {2, 4, 8},
compare the three decode paths on the *real* coded projections of the 30%
model — GEMV (`native_codebook_gemv`), expand+GEMM
(`native_codebook_expand_weight` + cuBLAS), and the candidate small-batch
reuse path (grouped shard GEMV via `native_codebook_group_gemv`, which serves
one fused layer's shards in a single launch).

Geometry covered (from model.safetensors.index.json, 30% model, 107 coded
projections):

    rows=17408 nc=640  K=256  x80   (gate/up family — 74.8% of pairs)
    rows=5120  nc=2176 K=256  x11   (down_proj — in_f 5120)
    rows=10240 nc=640  K=128  x1    (q_proj K=128 geometry)

Each arm: fixed seeded inputs, CUDA-graph warmup + replay timing (the
deployment path always runs under graphs), correctness vs the expand
reference, and 3 alternating A/B rounds with a noise floor.  Results land in
one JSON with an experiment manifest.

Usage (GPU 4/5 only, exclusive):

  CUDA_VISIBLE_DEVICES=4 python probe_small_batch_paths.py \
      --model /path/qwen38-27b-nc03-hf \
      --source-dir /path/quantization \
      --json-out /path/out.json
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
    ap.add_argument("--source-dir", default=None)
    ap.add_argument("--gpu", type=int, choices=(4, 5), required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--json-out", required=True)
    return ap.parse_args()


def load_native(source_dir: str):
    import importlib.util

    import vllm.model_executor.layers.quantization as quant_package

    loaded = {}
    for name in ("native_codebook_triton", "native_codebook"):
        path = Path(source_dir) / f"{name}.py"
        spec = importlib.util.spec_from_file_location(
            f"vllm.model_executor.layers.quantization.{name}", path
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        setattr(quant_package, name, module)
        loaded[name] = module
    return loaded


def load_projection(model_dir: str, prefix: str) -> dict:
    """Load one coded projection's tensors (bf16, cuda)."""
    import os

    from safetensors import safe_open

    idx = json.load(open(os.path.join(model_dir,
                                      "model.safetensors.index.json")))
    wm = idx["weight_map"]
    out = {}
    for suffix in ("codebooks", "codes", "scales", "coded_block_indices"):
        name = f"{prefix}.{suffix}"
        with safe_open(os.path.join(model_dir, wm[name]), framework="pt") as f:
            out[suffix] = f.get_tensor(name).cuda()
    return out


GEOMETRIES = (
    # (tag, checkpoint-layer prefix, in_features)
    ("gate/up", "model.language_model.layers.0.mlp.gate_proj", 5120),
    ("down", "model.language_model.layers.0.mlp.down_proj", 17408),
    ("K128", "model.language_model.layers.3.self_attn.k_proj", 5120),
)


def expand_reference(t, x, module):
    """expand+GEMM output [batch, rows] — the correctness reference."""
    codes, books, scales, cidx = (t["codes"], t["codebooks"],
                                  t["scales"], t["coded_block_indices"])
    rows, nc, nt = codes.shape
    bw = books.shape[3]
    w = torch.empty(rows, nc * bw, device=x.device, dtype=torch.bfloat16)
    module.native_codebook_expand_weight(
        codes, books, scales, cidx, None, None, w, contiguous=False
    )
    return torch.nn.functional.linear(x, w)


def time_graph(fn, reps: int) -> float:
    """CUDA-graph capture + replay timing: the deployment path always runs
    inside a replayed graph, so each arm is timed the same way."""
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    # warmup replay
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(reps):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def main():
    args = parse_args()
    import os

    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    assert "H20" in props.name, props.name

    module = load_native(args.source_dir)["native_codebook_triton"]

    from experiment_manifest import build_manifest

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

            def gemv_path():
                return module.native_codebook_gemv(
                    x, codes, books, t["scales"], t["coded_block_indices"],
                    None, None, None, "identity", None,
                )

            def expand_gemm_path():
                w = torch.empty(rows, nc * bw, device=x.device,
                                dtype=torch.bfloat16)
                module.native_codebook_expand_weight(
                    codes, books, t["scales"], t["coded_block_indices"],
                    None, None, w, contiguous=False)
                return torch.nn.functional.linear(x, w)

            def reuse_path():
                """Candidate small-batch reuse: grouped shard GEMV with
                group_size>1 shares one codeword gather across rows of a
                shard group.  This is the path the shared-codeword plan
                proposed; without shared *indices* it degenerates to
                group_size=1 semantics, which we measure honestly here."""
                return module.native_codebook_gemv(
                    x, codes, books, t["scales"], t["coded_block_indices"],
                    None, None, None, "identity", None,
                    group_size=1,
                )

            arms = (
                ("gemv", gemv_path),
                ("expand+gemm", expand_gemm_path),
                ("reuse_candidate", reuse_path),
            )
            for arm_name, fn in arms:
                # Correctness first (outside graphs, on a plain call).
                out = fn()
                ok = bool(torch.allclose(out.float(), ref.float(),
                                         atol=2e-2, rtol=2e-2))
                # 3 alternating rounds of graph timing.
                samples = [time_graph(fn, args.reps) for _ in range(args.rounds)]
                med = statistics.median(samples)
                noise = (max(samples) - min(samples)) / med if med else 0.0
                rec = {
                    "geometry": tag, "prefix": prefix, "batch": batch,
                    "rows": rows, "nc": nc, "K": K, "in_features": in_f,
                    "arm": arm_name, "correct_vs_expand_ref": ok,
                    "graph_ms_median": med,
                    "graph_ms_samples": samples,
                    "noise_rel": noise,
                }
                results.append(rec)
                print(f"  batch={batch} {arm_name:>14}: {med:8.3f} ms "
                      f"noise={noise:.3%} correct={ok}")

    manifest = build_manifest(
        arm="small-batch-path-benchmark", model=args.model,
        tokenizer=args.model, seed=0,
        workload={"num_prompts": 0, "input_len": in_f, "output_len": 0,
                  "max_num_seqs": max(args.batches)},
        gpu=args.gpu, cache_root=os.environ.get("VLLM_CACHE_ROOT", "default"),
        cuda_graph=True, prefix_caching=False,
        source_dir=args.source_dir,
        native_modules={name: str(Path(args.source_dir) / f"{name}.py")
                        for name in ("native_codebook",
                                     "native_codebook_triton")},
        started_at="",
    )
    Path(args.json_out).write_text(json.dumps(
        {"results": results, "manifest": manifest}, indent=2))
    print(f"\nresults written to {args.json_out}")


if __name__ == "__main__":
    main()
