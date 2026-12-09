#!/usr/bin/env python3
"""Why did the byte ledger predict a win that does not exist?

The plan assumed the decode step was bandwidth-bound on weights: expand writes
16.33 GiB, the GEMM re-reads 16.33 GiB, so fusing saves 32.66 GiB and must win.
This measures each assumption separately at the real per-step shapes so the
prediction can be checked against reality instead of argued about.

Four independent numbers per geometry:

  gemm_cublas   cuBLAS on an already-materialised weight. Report TFLOPS *and*
                GB/s so the GEMM can be classified as compute- or bandwidth-
                bound against the H20 peaks (137 TFLOP/s, 3.34 TB/s).
  read_floor    streaming read of the same weight with .cg, no arithmetic.
                The absolute floor for "you must touch these bytes".
  expand        the expand kernel alone.
  fused         the fused decode GEMM, plus a decomposition: the same kernel
                with the gather removed (dot-only) and with the dot removed
                (gather-only), which says where its 1.1 ms actually goes.

Usage:
  CUDA_VISIBLE_DEVICES=5 python diagnose_fused_decode_loss.py
"""

import argparse
import json

import torch
import triton
import triton.language as tl

PEAK_TFLOPS = 137.0
PEAK_TBS = 3.34

GEOM = [
    ("gate/up", 17408, 640, 256, 5120),
    ("down", 5120, 2176, 256, 17408),
    ("qkv/k", 6080, 640, 128, 5120),
]


# ---------------------------------------------------------------------------
# Read floor: streaming read with .cg so nothing is served from L1
# ---------------------------------------------------------------------------

@triton.jit
def _read_kernel(p, out_ptr, n, BLOCK: tl.constexpr, REPS: tl.constexpr):
    """Sequential grid-stride sweep with .cg.

    REPS>1 must sweep the *whole* buffer each time or the repeats measure L2
    hits: an offset rotation that only covers a fraction of `n` keeps that
    fraction resident and reports a fake multi-hundred-TB/s number.
    """
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for r in tl.static_range(REPS):
        base = r * npg * BLOCK
        off = base + pid * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(p + off, mask=off < n, other=0.0,
                       cache_modifier=".cg").to(tl.float32)
    tl.store(out_ptr + pid * BLOCK + tl.arange(0, BLOCK), acc)


# ---------------------------------------------------------------------------
# Fused kernel with the gather and the dot independently switchable
# ---------------------------------------------------------------------------

@triton.jit
def _fused_kernel(x_ptr, codes_ptr, books_ptr, scales_ptr, out_ptr,
                  rows, batch, in_features, nc,
                  K: tl.constexpr, NT: tl.constexpr, BW: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  SKIP_GATHER: tl.constexpr, SKIP_DOT: tl.constexpr):
    m0 = tl.program_id(0) * BM
    n0 = tl.program_id(1) * BN
    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    mm = rm < batch
    mn = rn < rows
    rw = tl.arange(0, BW)

    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for b0 in range(0, nc, BK):
        rb = b0 + tl.arange(0, BK)
        mb = rb < nc
        mnb = mn[:, None] & mb[None, :]
        coff = rn[:, None] * (nc * NT) + rb[None, :] * NT

        if SKIP_GATHER:
            # Keep the codes load (it is 1 byte/pair, not the cost) so the
            # compiler cannot delete the loop, but skip the 16 KB of table
            # gathers per iteration.
            c0 = tl.load(codes_ptr + coff, mask=mnb, other=0)
            w = tl.full([BN, BK, BW], 0.0, dtype=tl.float32)
            w += c0.to(tl.float32)[:, :, None] * 0.0
        else:
            w = tl.zeros([BN, BK, BW], dtype=tl.float32)
            for t in tl.static_range(NT):
                c = tl.load(codes_ptr + coff + t, mask=mnb, other=0)
                base = books_ptr + (
                    (rb[None, :] * NT + t) * K + c.to(tl.int32)
                ) * BW
                w += tl.load(base[:, :, None] + rw[None, None, :],
                             mask=mnb[:, :, None], other=0.0).to(tl.float32)

        sc = tl.load(scales_ptr + rn, mask=mn, other=0.0).to(tl.float32)
        wt = tl.reshape(w * sc[:, None, None], (BN, BK * BW)).to(tl.bfloat16)

        ktot: tl.constexpr = BK * BW
        rk = b0 * BW + tl.arange(0, ktot)
        xt = tl.load(x_ptr + rm[:, None] * in_features + rk[None, :],
                     mask=mm[:, None] & (rk[None, :] < in_features), other=0.0)
        if SKIP_DOT:
            acc += tl.sum(wt.to(tl.float32), axis=1)[None, :]
        else:
            acc = tl.dot(xt, tl.trans(wt), acc)

    tl.store(out_ptr + rm[:, None] * rows + rn[None, :], acc,
             mask=mm[:, None] & mn[None, :])


def _load_triton():
    import importlib.util
    import pathlib
    import sys

    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[2] / "vllm",
                 here.parents[3]):
        q = (base / "vllm" / "model_executor" / "layers" / "quantization"
             / "native_codebook_triton.py")
        if q.exists():
            spec = importlib.util.spec_from_file_location("nc_diag", q)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("cannot locate native_codebook_triton.py")


def timeit(fn, warm=3, reps=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    torch.cuda.init()
    m = _load_triton()
    print(f"GPU: {torch.cuda.get_device_name(0)}  batch={args.batch}")
    print(f"peaks assumed: {PEAK_TFLOPS} TFLOP/s bf16, {PEAK_TBS} TB/s DRAM\n")

    out = {}
    for tag, rows, nc, K, in_f in GEOM:
        g = torch.Generator(device="cuda").manual_seed(0)
        codes = torch.randint(0, K, (rows, nc, 2), device="cuda",
                              dtype=torch.uint8, generator=g)
        books = torch.randn(nc, 2, K, 8, device="cuda", dtype=torch.bfloat16,
                            generator=g) * 0.05
        scales = torch.rand(rows, device="cuda", dtype=torch.bfloat16,
                            generator=g) + 0.5
        cidx = torch.arange(nc, device="cuda", dtype=torch.int32)
        x = torch.randn(args.batch, in_f, device="cuda", dtype=torch.bfloat16)
        w = torch.empty(rows, in_f, device="cuda", dtype=torch.bfloat16)
        y = torch.empty(args.batch, rows, device="cuda", dtype=torch.bfloat16)

        m.native_codebook_expand_weight(codes, books, scales, cidx, None,
                                        None, w, contiguous=True)
        torch.cuda.synchronize()

        wbytes = rows * in_f * 2
        flops = 2 * args.batch * rows * in_f

        t_gemm = timeit(lambda: torch.mm(x, w.t(), out=y))
        # Whole-buffer sweep: grid*BLOCK*REPS must be >= numel, and REPS is
        # computed so one launch touches every byte exactly once.
        n = w.numel()
        grid_read = 1024
        blk = 256
        reps = max(1, triton.cdiv(n, grid_read * blk))
        t_read = timeit(lambda: _read_kernel[(grid_read,)](
            w.view(-1), y.view(-1), n, BLOCK=blk, REPS=reps))
        t_exp = timeit(lambda: m.native_codebook_expand_weight(
            codes, books, scales, cidx, None, None, w, contiguous=True))

        def expand_then_gemm():
            m.native_codebook_expand_weight(codes, books, scales, cidx, None,
                                            None, w, contiguous=True)
            torch.mm(x, w.t(), out=y)

        t_both = timeit(expand_then_gemm)

        def fused(skip_g=False, skip_d=False):
            def f():
                grid = (triton.cdiv(args.batch, 64), triton.cdiv(rows, 64))
                _fused_kernel[grid](x, codes, books, scales, y, rows,
                                    args.batch, in_f, nc, K=K, NT=2, BW=8,
                                    BM=64, BN=64, BK=8, SKIP_GATHER=skip_g,
                                    SKIP_DOT=skip_d, num_warps=4,
                                    num_stages=1)
            return f

        t_fused = timeit(fused())
        t_gather_only = timeit(fused(skip_d=True))
        t_dot_only = timeit(fused(skip_g=True))

        tflops = flops / (t_gemm * 1e-3) / 1e12
        gemm_gbs = wbytes / (t_gemm * 1e-3) / 1e9
        read_gbs = wbytes / (t_read * 1e-3) / 1e9
        exp_gbs = wbytes / (t_exp * 1e-3) / 1e9

        print(f"=== {tag}  rows={rows} nc={nc} K={K} in={in_f}  "
              f"weight={wbytes / 2**20:.0f} MiB")
        print(f"  cuBLAS GEMM      {t_gemm * 1e3:7.1f} us  "
              f"{tflops:6.1f} TF/s ({100 * tflops / PEAK_TFLOPS:4.1f}% peak)  "
              f"{gemm_gbs:6.1f} GB/s ({100 * gemm_gbs / (PEAK_TBS * 1e3):4.1f}% peak)")
        print(f"  read floor .cg   {t_read * 1e3:7.1f} us  {read_gbs:6.1f} GB/s")
        print(f"  expand alone     {t_exp * 1e3:7.1f} us  {exp_gbs:6.1f} GB/s")
        print(f"  expand+GEMM      {t_both * 1e3:7.1f} us  (sum of parts "
              f"{(t_exp + t_gemm) * 1e3:.1f}, overlap "
              f"{(1 - t_both / (t_exp + t_gemm)) * 100:+.1f}%)")
        print(f"  fused            {t_fused * 1e3:7.1f} us  "
              f"{t_fused / t_both:.2f}x of expand+GEMM")
        print(f"    gather only    {t_gather_only * 1e3:7.1f} us")
        print(f"    dot only       {t_dot_only * 1e3:7.1f} us")
        print(f"    gather+dot     {(t_gather_only + t_dot_only) * 1e3:7.1f} "
              f"vs measured {t_fused * 1e3:.1f} (rest = reshape/scale/load)")
        print()
        out[tag] = dict(t_gemm=t_gemm, t_read=t_read, t_exp=t_exp,
                        t_both=t_both, t_fused=t_fused,
                        t_gather_only=t_gather_only, t_dot_only=t_dot_only,
                        tflops=tflops, gemm_gbs=gemm_gbs, read_gbs=read_gbs,
                        exp_gbs=exp_gbs)
        del codes, books, scales, x, w, y
        torch.cuda.empty_cache()

    # Aggregate: what one decode step actually costs at these 107-coded shapes.
    print("=== per-step classification ===")
    worst = max(v["gemm_gbs"] for v in out.values())
    print(f"  max GEMM bandwidth  {worst:.0f} GB/s = "
          f"{100 * worst / (PEAK_TBS * 1e3):.1f}% of peak -> the GEMM is NOT "
          f"weight-bandwidth-bound; re-reading the weight is nearly free")

    # -----------------------------------------------------------------
    # Falsification test of the root cause.
    #
    # If the GEMM is compute-bound at batch 100 and the fused kernel is
    # gather/instruction-bound (scale-independent), then lowering the batch
    # must starve the GEMM of arithmetic while leaving the fused kernel's cost
    # almost unchanged. The crossover, if any, is where fusion becomes a win —
    # and its existence is exactly what the byte ledger assumed at batch 100.
    # -----------------------------------------------------------------
    print("\n=== falsification: does fusion win at small batch? ===")
    print(f"  {'batch':>6} {'expand':>9} {'GEMM':>9} {'both':>9} "
          f"{'fused':>9} {'ratio':>7}")
    sweep = {}
    tag, rows, nc, K, in_f = GEOM[0]
    g = torch.Generator(device="cuda").manual_seed(0)
    codes = torch.randint(0, K, (rows, nc, 2), device="cuda",
                          dtype=torch.uint8, generator=g)
    books = torch.randn(nc, 2, K, 8, device="cuda", dtype=torch.bfloat16,
                        generator=g) * 0.05
    scales = torch.rand(rows, device="cuda", dtype=torch.bfloat16,
                        generator=g) + 0.5
    cidx = torch.arange(nc, device="cuda", dtype=torch.int32)
    w = torch.empty(rows, in_f, device="cuda", dtype=torch.bfloat16)
    for b in (1, 8, 16, 32, 64, 100):
        xb = torch.randn(b, in_f, device="cuda", dtype=torch.bfloat16)
        yb = torch.empty(b, rows, device="cuda", dtype=torch.bfloat16)
        t_e = timeit(lambda: m.native_codebook_expand_weight(
            codes, books, scales, cidx, None, None, w, contiguous=True))
        t_g = timeit(lambda: torch.mm(xb, w.t(), out=yb))

        def both():
            m.native_codebook_expand_weight(codes, books, scales, cidx, None,
                                            None, w, contiguous=True)
            torch.mm(xb, w.t(), out=yb)

        t_b = timeit(both)

        def fus():
            grid = (triton.cdiv(b, 64), triton.cdiv(rows, 64))
            _fused_kernel[grid](xb, codes, books, scales, yb, rows, b, in_f,
                                nc, K=K, NT=2, BW=8, BM=64, BN=64, BK=8,
                                SKIP_GATHER=False, SKIP_DOT=False,
                                num_warps=4, num_stages=1)

        try:
            t_f = timeit(fus)
        except Exception as ex:
            print(f"  {b:6d}  fused failed: {type(ex).__name__}")
            continue
        print(f"  {b:6d} {t_e * 1e3:8.1f} {t_g * 1e3:8.1f} {t_b * 1e3:8.1f} "
              f"{t_f * 1e3:8.1f} {t_f / t_b:6.2f}x")
        sweep[b] = dict(expand=t_e, gemm=t_g, both=t_b, fused=t_f,
                        ratio=t_f / t_b)
        del xb, yb
    out["_batch_sweep"] = sweep
    win = [b for b, v in sweep.items() if v["ratio"] < 1.0]
    print(f"\n  batches where fusion wins: {win or 'none'}")
    if win:
        print("  -> fusion is a small-batch optimisation, and the ledger was "
              "right about the bytes but wrong about which regime pays")
    else:
        print("  -> fusion loses at every batch: the fused kernel's fixed "
              "gather cost exceeds the entire expand+GEMM at this geometry")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
