#!/usr/bin/env python3
"""Screen a native-codebook format variant before spending time generating it.

A variant is described by (num_tables T, codebook size K, block width bw) for a
projection of shape (out, in). Three structural criteria decide feasibility:

1. Per-tile working set  BLOCK_BLOCKS * K * bw * 2 * T  <= L2 budget.
   The gather hot set is one tile of blocks, not the whole table: measured, a
   table of 84 MB (beyond a 60 MB L2) costs nothing because only ~8 MB of it is
   live at a time.
2. Table size  in * T * K * 2  <= the dense bytes it replaces (out * in * 2).
   Otherwise the "compression" is larger than the weights it stands in for.
3. Per-block decoded footprint  T * 2 * bw  <= 128 B (one cache line).
   Calibrated against measurement: bw64 (256 B/block) regresses 1.55x versus
   bw32 (128 B/block) at identical L2 traffic.

Usage:
  python format_feasibility.py --in 5120 --out 17408 --T 2 --K 4096 --bw 16
  python format_feasibility.py --self-check
"""

import argparse

L2_BUDGET_BYTES = 36 * 1024 * 1024   # leave headroom for streaming dense weights
BLOCK_BLOCKS = 64
LINE_BYTES = 128


def evaluate(in_dim, out_dim, T, K, bw, l2_budget=L2_BUDGET_BYTES):
    nc = in_dim // bw
    tile_ws = BLOCK_BLOCKS * K * bw * 2 * T
    table = in_dim * T * K * 2
    dense = out_dim * in_dim * 2
    block_fp = T * 2 * bw
    gather = nc * T * max(2 * bw, 32)
    bits_per_weight = T * (K.bit_length() - 1) / bw

    reasons = []
    if tile_ws > l2_budget:
        reasons.append(f"tile working set {tile_ws/2**20:.1f} MB > "
                       f"{l2_budget/2**20:.1f} MB L2 budget")
    if table > dense:
        reasons.append(f"codebook {table/2**20:.0f} MB > dense weights "
                       f"{dense/2**20:.0f} MB ({table/dense:.2f}x)")
    if block_fp > LINE_BYTES:
        reasons.append(f"per-block footprint {block_fp} B > {LINE_BYTES} B line")

    return {
        "T": T, "K": K, "bw": bw, "in": in_dim, "out": out_dim,
        "nc": nc,
        "tile_ws_mb": tile_ws / 2**20,
        "table_mb": table / 2**20,
        "dense_mb": dense / 2**20,
        "table_vs_dense": table / dense,
        "gather_traffic_x": gather / (in_dim * 2),
        "bits_per_weight": bits_per_weight,
        "feasible": not reasons,
        "reasons": reasons,
    }


def report(r):
    flag = "FEASIBLE" if r["feasible"] else "INFEASIBLE"
    print(f"\nT={r['T']} K={r['K']} bw={r['bw']}  in={r['in']} out={r['out']}  "
          f"-> {flag}")
    print(f"  nc={r['nc']}  bits/weight={r['bits_per_weight']:.2f}  "
          f"gather traffic={r['gather_traffic_x']:.2f}x dense")
    print(f"  tile working set {r['tile_ws_mb']:8.2f} MB")
    print(f"  codebook table   {r['table_mb']:8.1f} MB "
          f"({r['table_vs_dense']:.2f}x the dense weights)")
    for why in r["reasons"]:
        print(f"  x {why}")


KNOWN_BAD = [
    ("single table, equal expressivity", dict(T=1, K=65536, bw=8)),
    ("block width 64", dict(T=2, K=256, bw=64)),
    ("codebook K=65536", dict(T=2, K=65536, bw=8)),
]
KNOWN_GOOD = [
    ("current", dict(T=2, K=256, bw=8)),
    ("candidate", dict(T=2, K=4096, bw=16)),
]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="in_dim", type=int, default=5120)
    p.add_argument("--out", dest="out_dim", type=int, default=17408)
    p.add_argument("--T", type=int, default=2)
    p.add_argument("--K", type=int, default=256)
    p.add_argument("--bw", type=int, default=8)
    p.add_argument("--self-check", action="store_true")
    args = p.parse_args()

    if args.self_check:
        ok = True
        for name, cfg in KNOWN_BAD:
            r = evaluate(args.in_dim, args.out_dim, **cfg)
            report(r)
            print(f"  [expect INFEASIBLE] {'PASS' if not r['feasible'] else 'FAIL'}")
            print(f"  ({name})")
            ok &= not r["feasible"]
        for name, cfg in KNOWN_GOOD:
            r = evaluate(args.in_dim, args.out_dim, **cfg)
            report(r)
            print(f"  [expect FEASIBLE] {'PASS' if r['feasible'] else 'FAIL'}")
            print(f"  ({name})")
            ok &= r["feasible"]
        print(f"\nself-check: {'PASS' if ok else 'FAIL'}")
        raise SystemExit(0 if ok else 1)

    report(evaluate(args.in_dim, args.out_dim, args.T, args.K, args.bw))


if __name__ == "__main__":
    main()
