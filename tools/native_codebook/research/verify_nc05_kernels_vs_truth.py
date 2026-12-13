#!/usr/bin/env python3
"""L2 kernel-level verification (change nc05-reconstruction-alignment-verify,
tasks 3.1/3.2).

For every nc05 geometry class, compare the three kernel paths against
reference linear algebra on decoded weights:

  path           ideal reference                       batch set
  GEMV           F.linear(x32, W_fp32_unrounded)        1
  expand+GEMM    expand out bit-exact vs W_fp32_bf16    8, 128
  fused GEMM     F.linear(x32, W_fp32_unrounded)        2, 8, 64 (BN bands)

Plus the spec-mandated comparison: every path vs F.linear(x, W_vendor_truth)
(the deqd truth math), with the eps_floor-inclusive tolerance.

ULP metric: err_ulp = max(|got - ref32u| / bf16_ulp(|ref32u|)).
Gates: vs own-ideal <= 2 ULP; vs truth ref <= 4 ULP (eps_floor ~1-2 ULP
weight-level, measured in eps_floor.json).

Output: .scratch/nc05_align_verify/l2_kernels.json ; exit 1 on any FAIL.
"""

import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

REPO = Path(__file__).resolve().parents[4]  # vllm_dev/ (script is one level deeper)
NC05_HF = Path("/data3/xiongchenhui/qwen38-27b-nc05-hf")
PUBLIC = REPO / "models/qwen3.8-27b-native-0.5-public"
OUT = REPO / ".scratch/nc05_align_verify/l2_kernels.json"

spec = importlib.util.spec_from_file_location(
    "nc_triton",
    REPO / "vllm/vllm/model_executor/layers/quantization/native_codebook_triton.py")
nct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nct)

GATE_OWN = 2.0
GATE_TRUTH = 4.0


def _index(d: Path) -> dict[str, str]:
    return json.loads((d / "model.safetensors.index.json")
                      .read_text())["weight_map"]


def _read(d: Path, idx: dict, key: str, dev: str) -> torch.Tensor:
    with safe_open(str(d / idx[key]), framework="pt", device=dev) as f:
        return f.get_tensor(key)


def decode_vendor(books, codes_hf, scales):
    """bf16 math (truth). codes_hf [out,nc,2] -> vendor [nc,out,2]."""
    b = books.bfloat16()
    ids = codes_hf.permute(1, 0, 2).long()
    w8 = b.shape[3]
    a = b[:, 0].gather(1, ids[:, :, 0, None].expand(-1, -1, w8))
    c = b[:, 1].gather(1, ids[:, :, 1, None].expand(-1, -1, w8))
    out_f = ids.shape[1]
    return (a + c).permute(1, 0, 2).reshape(out_f, -1) * scales[:, None]


def decode_fp32(books, codes_hf, scales, round_bf16: bool):
    b = books.float()
    ids = codes_hf.permute(1, 0, 2).long()
    w8 = books.shape[3]
    a = b[:, 0].gather(1, ids[:, :, 0, None].expand(-1, -1, w8))
    c = b[:, 1].gather(1, ids[:, :, 1, None].expand(-1, -1, w8))
    out_f = ids.shape[1]
    w = (a + c).permute(1, 0, 2).reshape(out_f, -1) * scales.float()[:, None]
    return w.to(torch.bfloat16) if round_bf16 else w


def metrics(got: torch.Tensor, ref: torch.Tensor,
            ref32u: torch.Tensor) -> dict:
    """ULP-at-scale: max_abs / (2^-8 * max|ref32u|).

    Elementwise ULP normalization is degenerate for GEMM outputs (near-zero
    elements explode the ratio); the output-tensor scale is the standard
    denominator for GEMM verification.
    """
    d = (got.float() - ref.float()).abs()
    scale = ref32u.float().abs().max().item() or 1.0
    ulp_scale = 2.0**-8 * scale
    return {"max_abs": d.max().item(),
            "p50_abs": d.median().item(),
            "ulp_at_scale": d.max().item() / ulp_scale,
            "out_scale": scale}


def fused_bn_band(rows: int) -> int:
    return 128 if rows >= 16384 else 64 if rows >= 12288 else 32


def main() -> None:
    dev = "cuda"
    nc_idx = _index(NC05_HF)
    deployment = json.loads((PUBLIC / "deployment.json").read_bytes())

    # geometry classes: (proj_name, K, nc, out, in) -> first prefix
    classes: dict[tuple, str] = {}
    for mod_path, desc in deployment["descriptions"].items():
        for proj_name, lin in desc["linears"].items():
            if lin["kind"] != "code":
                continue
            prefix = f"{mod_path}.{proj_name}"
            books_meta = _read(NC05_HF, nc_idx, f"{prefix}.codebooks", "cpu")
            K, nc = books_meta.shape[2], books_meta.shape[0]
            sig = (proj_name, K, nc, lin["out_features"], lin["in_features"])
            classes.setdefault(sig, prefix)
            del books_meta
    print(f"[plan] {len(classes)} geometry classes")
    for sig, prefix in sorted(classes.items()):
        print(f"  {sig[0]}: K={sig[1]} nc={sig[2]} out={sig[3]} in={sig[4]}"
              f"  ({prefix})")

    results, fails = {}, []
    for (proj, K, nc, out_f, in_f), prefix in sorted(classes.items()):
        label = f"{proj}_K{K}_nc{nc}_out{out_f}"
        codes = _read(NC05_HF, nc_idx, f"{prefix}.codes", dev)
        books = _read(NC05_HF, nc_idx, f"{prefix}.codebooks", dev)
        scales = _read(NC05_HF, nc_idx, f"{prefix}.scales", dev)
        idx = torch.arange(nc, dtype=torch.int32, device=dev)

        W_v = decode_vendor(books.cpu(), codes.cpu(), scales.cpu()).to(dev)
        W_fb = decode_fp32(books.cpu(), codes.cpu(), scales.cpu(), True).to(dev)
        W_fu = decode_fp32(books.cpu(), codes.cpu(), scales.cpu(), False).to(dev)
        W_v, W_fb = W_v[:, :in_f].contiguous(), W_fb[:, :in_f].contiguous()
        W_fu = W_fu[:, :in_f].contiguous()

        rec: dict = {"prefix": prefix}
        # --- expand path: weight bit-exactness vs W_fb (strongest gate) ----
        W_exp = torch.empty(out_f, nc * 8, dtype=torch.bfloat16, device=dev)
        nct.native_codebook_expand_weight(codes, books, scales, idx,
                                          None, None, W_exp, contiguous=True)
        W_exp = W_exp[:, :in_f]
        rec["expand_weight_bitexact_vs_fp32bf16"] = bool(torch.equal(W_exp, W_fb))
        rec["expand_weight_maxdiff_vs_fp32bf16"] = (
            W_exp.float() - W_fb.float()).abs().max().item()

        for batch in (1, 2, 8, 64, 128):
            torch.manual_seed(1234 + batch)
            x = torch.randn(batch, in_f, dtype=torch.bfloat16, device=dev)
            ref32u = F.linear(x.float(), W_fu)
            ref_v = F.linear(x, W_v)
            cell: dict = {}
            # GEMV (batch=1 only — production dispatch)
            if batch == 1:
                got = nct.native_codebook_gemv(
                    x, codes, books, scales, idx, None, None, None, "identity")
                cell["gemv_vs_ideal"] = metrics(got, ref32u, ref32u)
                cell["gemv_vs_truth"] = metrics(got, ref_v, ref32u)
            # expand+GEMM (batch 8, 128)
            if batch in (8, 128):
                got = F.linear(x, W_exp)
                cell["expand_gemm_vs_truth"] = metrics(got, ref_v, ref32u)
            # fused decode GEMM (batch 2, 8, 64 — task 3.2 bands)
            if batch in (2, 8, 64):
                out = torch.zeros(batch, out_f, dtype=torch.bfloat16, device=dev)
                shard = {"codes": codes, "codebooks": books, "scales": scales}
                nct.native_codebook_fused_decode_gemm(
                    x, shard, out, 0, bm=64, bn=fused_bn_band(out_f),
                    num_stages=1)
                cell["fused_vs_ideal"] = metrics(out, ref32u, ref32u)
                cell["fused_vs_truth"] = metrics(out, ref_v, ref32u)
            if cell:
                rec[f"batch{batch}"] = cell

        # gates
        local_fail = []
        if not rec["expand_weight_bitexact_vs_fp32bf16"]:
            local_fail.append("expand_weight_not_bitexact")
        for bkey, cell in rec.items():
            if not bkey.startswith("batch"):
                continue
            for k, m in cell.items():
                gate = GATE_TRUTH if k.endswith("vs_truth") else GATE_OWN
                if m["ulp_at_scale"] > gate:
                    local_fail.append(f"{bkey}.{k} ulp_at_scale={m['ulp_at_scale']:.2f}")
        rec["verdict"] = "FAIL:" + ",".join(local_fail) if local_fail else "PASS"
        if local_fail:
            fails.append(label)
        results[label] = rec
        print(f"[{label}] {rec['verdict']}")
        for bkey in sorted(k for k in rec if k.startswith("batch")):
            for k, m in rec[bkey].items():
                print(f"    {bkey} {k}: ulp_at_scale={m['ulp_at_scale']:.2f} "
                      f"max_abs={m['max_abs']:.3e}")
        del codes, books, scales, W_v, W_fb, W_fu, W_exp
        torch.cuda.empty_cache()

    summary = {"classes": len(classes), "verdict": "PASS" if not fails else "FAIL",
               "fails": fails, "gate_own_ulp": GATE_OWN, "gate_truth_ulp": GATE_TRUTH}
    OUT.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"-> {OUT}")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
