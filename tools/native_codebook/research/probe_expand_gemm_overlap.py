#!/usr/bin/env python3
"""Feasibility probe: can the codebook expand of projection i+1 overlap the
GEMM of projection i on H20?

Motivation (docs/native_codebook_decode_cost_model.md §3A): at decode batch
~100 the dense GEMM runs at ~60% of peak compute and ~26% of DRAM bandwidth,
so the ~21 ms/step serial expand phase has physical room to hide behind GEMM
compute. The mechanism tested here is exactly what a production change would
use: double-buffered expanded weights, a side stream for expand, event
fork/join (capturable by CUDA graphs).

Arms per (geometry, batch):
  serial      expand(i) -> GEMM(i) on one stream (production today)
  pipelined   expand(i+1) on a side stream concurrent with GEMM(i)
  gemm_only   back-to-back GEMM on pre-expanded weights (floor A)
  expand_only back-to-back expand (floor B)
The pipeline cannot beat max(gemm_only, expand_only); the table reports how
much of the gap it closes.

batch=8 is the built-in negative control: the GEMM is also memory-hungry
there, so overlap should buy little. If the probe shows a large batch=8 win,
the measurement is wrong, not the physics.

Correctness: pipelined outputs must be bitwise identical to serial outputs
(same kernels, same per-projection order), and both must match a plain
expand+F.linear reference.

Usage:
  CUDA_VISIBLE_DEVICES=4 python probe_expand_gemm_overlap.py
  CUDA_VISIBLE_DEVICES=4 python probe_expand_gemm_overlap.py --json-out o.json
"""

import argparse
import importlib.util
import json
import pathlib
import sys

import torch

# (label, rows, nc, in_features, n_shards) — shapes from the checkpoint
# headers. gate/up carries 81% of the model's codebook pairs, down 11%.
GEOMETRIES = [
    ("gate/up", 17408, 640, 5120, 12),
    ("down", 5120, 2176, 17408, 8),
]
BATCHES = [8, 32, 64, 100]


def _load():
    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm",
                 here.parents[2].parent):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_overlap", q)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("cannot locate native_codebook_triton.py")


def make_shard(rows, nc, K, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return {
        "codes": torch.randint(0, K, (rows, nc, 2), device="cuda",
                               dtype=torch.uint8, generator=g),
        "codebooks": torch.randn(nc, 2, K, 8, device="cuda",
                                 dtype=torch.bfloat16, generator=g) * 0.05,
        "scales": torch.rand(rows, device="cuda", dtype=torch.bfloat16,
                             generator=g) + 0.5,
        "coded_block_indices": torch.arange(nc, device="cuda",
                                            dtype=torch.int32),
    }


def expand(m, shard, w):
    m.native_codebook_expand_weight(
        shard["codes"], shard["codebooks"], shard["scales"],
        shard["coded_block_indices"], None, None, w, contiguous=True)


def bench(fn, warmup=1, reps=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times) // 2], times


def run_geometry(m, label, rows, nc, inf, n_shards, batch, K=256):
    shards = [make_shard(rows, nc, K, seed=i) for i in range(n_shards)]
    xs = [torch.randn(batch, inf, device="cuda", dtype=torch.bfloat16)
          for _ in range(n_shards)]
    outs = [torch.empty(batch, rows, device="cuda", dtype=torch.bfloat16)
            for _ in range(n_shards)]
    ws = [torch.empty(rows, inf, device="cuda", dtype=torch.bfloat16)
          for _ in range(2)]
    # Dedicated weights for the gemm_only floor and the reference check.
    wfull = [torch.empty(rows, inf, device="cuda", dtype=torch.bfloat16)
             for _ in range(n_shards)]
    for i in range(n_shards):
        expand(m, shards[i], wfull[i])
    torch.cuda.synchronize()

    n = n_shards

    def serial():
        for i in range(n):
            expand(m, shards[i], ws[i % 2])
            torch.mm(xs[i], ws[i % 2].t(), out=outs[i])

    side = torch.cuda.Stream()
    ev_e = [torch.cuda.Event() for _ in range(n)]
    ev_g = [torch.cuda.Event() for _ in range(n)]
    main = torch.cuda.current_stream()

    def pipelined():
        with torch.cuda.stream(side):
            expand(m, shards[0], ws[0])
            ev_e[0].record(side)
        for i in range(n):
            if i + 1 < n:
                if i >= 1:
                    # ws[(i+1)%2] was last read by GEMM(i-1).
                    side.wait_event(ev_g[i - 1])
                with torch.cuda.stream(side):
                    expand(m, shards[i + 1], ws[(i + 1) % 2])
                    ev_e[i + 1].record(side)
            main.wait_event(ev_e[i])
            torch.mm(xs[i], ws[i % 2].t(), out=outs[i])
            ev_g[i].record(main)

    def gemm_only():
        for i in range(n):
            torch.mm(xs[i], wfull[i].t(), out=outs[i])

    def expand_only():
        for i in range(n):
            expand(m, shards[i], ws[i % 2])

    # Correctness first: pipelined == serial == plain reference, bitwise.
    ref = [torch.mm(xs[i], wfull[i].t()) for i in range(n)]
    serial()
    torch.cuda.synchronize()
    out_serial = [o.clone() for o in outs]
    for o in outs:
        o.fill_(float("nan"))
    pipelined()
    torch.cuda.synchronize()
    ok_pipe = all(torch.equal(o, r) for o, r in zip(outs, ref))
    ok_serial = all(torch.equal(o, r) for o, r in zip(out_serial, ref))

    t_serial, _ = bench(serial)
    t_pipe, _ = bench(pipelined)
    t_gemm, _ = bench(gemm_only)
    t_expand, _ = bench(expand_only)

    floor = max(t_gemm, t_expand)
    flop = 2 * batch * rows * inf * n
    # expand logical bytes: 32 B gather + 16 B write per (row, block) pair
    exp_bytes = rows * nc * (32 + 16) * n
    res = {
        "geometry": label, "batch": batch, "n_shards": n,
        "ok_serial_bitwise": ok_serial, "ok_pipelined_bitwise": ok_pipe,
        "serial_ms": t_serial, "pipelined_ms": t_pipe,
        "gemm_only_ms": t_gemm, "expand_only_ms": t_expand,
        "floor_ms": floor,
        "ratio_pipe_serial": t_pipe / t_serial,
        "gap_closed": (t_serial - t_pipe) / max(t_serial - floor, 1e-9),
        "gemm_tflops": flop / (t_gemm * 1e-3) / 1e12,
        "expand_gbs": exp_bytes / (t_expand * 1e-3) / 1e9,
    }
    print(f"  {label:>8} b={batch:>3}  serial {t_serial:7.3f}  "
          f"pipe {t_pipe:7.3f}  floor {floor:7.3f} "
          f"(gemm {t_gemm:6.3f} / expand {t_expand:6.3f})  "
          f"pipe/serial {t_pipe/t_serial:5.2f}x  "
          f"gap closed {100*res['gap_closed']:5.1f}%  "
          f"bitwise s={int(ok_serial)} p={int(ok_pipe)}")
    print(f"           gemm {res['gemm_tflops']:6.1f} TFLOP/s   "
          f"expand {res['expand_gbs']:7.0f} GB/s logical")
    for t in (xs, outs, ws, wfull, shards):
        del t
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json-out", default=None)
    p.add_argument("--batches", default=",".join(map(str, BATCHES)))
    args = p.parse_args()
    batches = [int(x) for x in args.batches.split(",")]

    torch.cuda.init()
    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)}  "
          f"free {free/2**30:.1f} / {total/2**30:.1f} GiB")
    if total - free > 4 * 2**30:
        raise SystemExit("GPU is not idle; methodology A0 forbids measuring")
    m = _load()

    results = []
    for label, rows, nc, inf, n_shards in GEOMETRIES:
        print(f"### {label} rows={rows} nc={nc} in={inf} x{n_shards} shards")
        for batch in batches:
            results.append(run_geometry(m, label, rows, nc, inf, n_shards,
                                        batch))

    ok = all(r["ok_serial_bitwise"] and r["ok_pipelined_bitwise"]
             for r in results)
    print(f"\nbitwise correctness: {'PASS' if ok else 'FAIL'}")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"wrote {args.json_out}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
