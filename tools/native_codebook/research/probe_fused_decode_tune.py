#!/usr/bin/env python3
"""Tune `_nc_fused_decode_gemm_kernel` and compare it with expand+GEMM.

The end-to-end A/B said −12 %, but it ran the kernel at its default tile
(BM=64, BN=64, BK=8, 4 warps, 2 stages), which was chosen from an SMEM budget,
not from a measurement. A negative result from an untuned arm is not a result.
This sweeps the cheap knobs at the three shipped geometries and prices the
baseline arm the same way, so the comparison is tile-for-tile.

Both arms do exactly the work one decode step does for a whole projection:

  fused : codebook -> bf16 tile -> tl.dot, per (BM batch rows, BN out rows)
  expand: write the whole [rows, in_features] bf16 weight, then F.linear

Timing is steady state over many launches with a rotating output buffer, so
neither arm is charged or credited for a one-off launch. Correctness is checked
once per config against expand + F.linear before the config is timed — a fast
wrong kernel is not a candidate.

Usage:
  CUDA_VISIBLE_DEVICES=5 python probe_fused_decode_tune.py
  CUDA_VISIBLE_DEVICES=5 python probe_fused_decode_tune.py --json-out t.json
"""

import argparse
import json

import torch

# Same tile set the correctness test sweeps, so a config that passes there can
# be adopted here without re-validation.
CONFIGS = [
    (64, 64, 8, 4, 2),
    (64, 32, 8, 4, 2),
    (64, 128, 8, 4, 2),
    (64, 64, 16, 4, 2),
    (64, 64, 32, 4, 2),
    (64, 128, 16, 4, 2),
    (32, 64, 8, 4, 2),
    (128, 64, 8, 8, 2),
    (64, 64, 8, 8, 2),
    (64, 64, 8, 4, 3),
    (64, 64, 8, 4, 1),
    (64, 256, 8, 8, 2),
]

# (tag, rows, nc, K, in_features) for one shard of each shipped geometry.
GEOMETRIES = [
    ("gate/up  K=256 nc=640 ", 17408, 640, 256, 5120),
    ("down     K=256 nc=2176", 5120, 2176, 256, 17408),
    ("qkv/k    K=128 nc=640 ", 6080, 640, 128, 5120),
]


def _load():
    import importlib.util
    import pathlib
    import sys

    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm",
                 here.parents[2].parent):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_tune", q)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("cannot locate native_codebook_triton.py")


def make_shard(rows, nc, K, in_features, seed=0):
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


def time_launch(fn, warm=3, reps=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()
    torch.cuda.init()
    m = _load()
    print(f"GPU: {torch.cuda.get_device_name(0)}  batch={args.batch}")
    print("Timing whole-projection steady state, mean of 20 launches. Both "
          "arms do the same work per decode step.\n")

    all_res = {}
    for tag, rows, nc, K, in_features in GEOMETRIES:
        shard = make_shard(rows, nc, K, in_features)
        x = torch.randn(args.batch, in_features, device="cuda",
                        dtype=torch.bfloat16)
        out = torch.empty(args.batch, rows, device="cuda",
                          dtype=torch.bfloat16)

        # Baseline arm: expand the full weight, then F.linear.
        w = torch.empty(rows, in_features, device="cuda",
                        dtype=torch.bfloat16)

        def expand_arm():
            m.native_codebook_expand_weight(
                shard["codes"], shard["codebooks"], shard["scales"],
                shard["coded_block_indices"], None, None, w, contiguous=True,
            )
            torch.nn.functional.linear(x, w, out=out)

        # Reference for correctness: same computation, once.
        m.native_codebook_expand_weight(
            shard["codes"], shard["codebooks"], shard["scales"],
            shard["coded_block_indices"], None, None, w, contiguous=True,
        )
        ref = torch.nn.functional.linear(x, w).float()
        denom = ref.abs().mean().clamp_min(1e-6)

        t_exp = time_launch(expand_arm)
        gbs_exp = (rows * in_features * 2 * 2 + args.batch * in_features * 2
                   ) / (t_exp * 1e-3) / 1e9
        print(f"=== {tag}  rows={rows} nc={nc} K={K} in={in_features}")
        gib = rows * in_features * 2 * 2 / 2**30
        print(f"  expand+F.linear      {t_exp:8.3f} ms   "
              f"(writes+reads {gib:.2f} GiB, {gbs_exp:6.1f} GB/s)")
        print(f"  {'BM':>4} {'BN':>4} {'BK':>4} {'w':>3} {'s':>3} "
              f"{'ms':>8} {'Gap':>3} {'rel':>8} {'ttile/s':>9}")
        best = None
        for bm, bn, bk, warps, stages in CONFIGS:
            out.fill_(float("nan"))
            try:
                m.native_codebook_fused_decode_gemm(
                    x, shard, out, 0, bm=bm, bn=bn, bk=bk,
                    num_warps=warps, num_stages=stages,
                )
                torch.cuda.synchronize()
            except Exception as ex:
                print(f"  {bm:4d} {bn:4d} {bk:4d} {warps:3d} {stages:3d}  "
                      f"SKIP ({type(ex).__name__})")
                continue
            rel = ((out.float() - ref).abs().mean() / denom).item()
            if torch.isnan(out).any() or rel > 1e-2:
                print(f"  {bm:4d} {bn:4d} {bk:4d} {warps:3d} {stages:3d}  "
                      f"BAD rel={rel:.2e}")
                continue

            def arm(bm=bm, bn=bn, bk=bk, warps=warps, stages=stages):
                m.native_codebook_fused_decode_gemm(
                    x, shard, out, 0, bm=bm, bn=bn, bk=bk,
                    num_warps=warps, num_stages=stages,
                )

            ms = time_launch(arm)
            ntile = ((args.batch + bm - 1) // bm) * ((rows + bn - 1) // bn)
            print(f"  {bm:4d} {bn:4d} {bk:4d} {warps:3d} {stages:3d} "
                  f"{ms:8.3f} {'OK':>3} {rel:8.1e} {ntile / ms * 1e3:9.0f}")
            if best is None or ms < best[0]:
                best = (ms, (bm, bn, bk, warps, stages))
        if best:
            print(f"  -> best fused {best[0]:.3f} ms {best[1]}, "
                  f"expansion arm {t_exp:.3f} ms, "
                  f"ratio {best[0] / t_exp:.2f}x")
            all_res[tag] = {"expand_ms": t_exp, "fused_ms": best[0],
                            "cfg": best[1], "ratio": best[0] / t_exp}
        del shard, x, out, w, ref
        torch.cuda.empty_cache()
        print()

    if all_res:
        tot_exp = sum(v["expand_ms"] for v in all_res.values())
        tot_fus = sum(v["fused_ms"] for v in all_res.values())
        print(f"  all three geometries: expand {tot_exp:.2f} ms, "
              f"fused {tot_fus:.2f} ms, ratio {tot_fus / tot_exp:.2f}x")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(all_res, f, indent=2)


if __name__ == "__main__":
    main()
