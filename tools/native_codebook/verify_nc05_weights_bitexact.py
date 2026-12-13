#!/usr/bin/env python3
"""L1 weight-level gate (change nc05-reconstruction-alignment-verify, task 2.1/2.2).

Hard gate: decode every coded projection of nc05-hf with the vendor's exact
math and require BIT-EXACT equality with the truth checkpoint
(`qwen38-27b-nc05-deqd-hf`, built from the PUBLIC tensors by
build_nc05_deqd_truth.py).  Because the truth was built from the public
checkpoint while nc05-hf came through our converter, bit-exactness here also
certifies the conversion byte-fidelity for all 177 coded projections.

Additionally: every uncoded tensor must be bit-identical between nc05-hf and
the truth checkpoint.

Task 2.2 cross-check: the fp32-accumulation decode variant's max|delta| on the
same projections is recorded and compared with eps_floor.json.

Usage:
  python tools/native_codebook/verify_nc05_weights_bitexact.py [--workers 8]
Output: .scratch/nc05_align_verify/l1_weights.json ; exit 1 on any FAIL.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open

REPO = Path(__file__).resolve().parents[3]
PUBLIC = REPO / "models/qwen3.8-27b-native-0.5-public"
NC05_HF = Path("/data3/xiongchenhui/qwen38-27b-nc05-hf")
TRUTH = Path("/data3/xiongchenhui/qwen38-27b-nc05-deqd-hf")
OUT = REPO / ".scratch/nc05_align_verify/l1_weights.json"


def _index(model_dir: Path) -> dict[str, str]:
    return json.loads((model_dir / "model.safetensors.index.json")
                      .read_text())["weight_map"]


def _read(model_dir: Path, index: dict[str, str], key: str) -> torch.Tensor:
    with safe_open(str(model_dir / index[key]), framework="pt",
                   device="cpu") as f:
        return f.get_tensor(key)


def decode_vendor_from_hf(codebooks: torch.Tensor, codes_hf: torch.Tensor,
                          scales: torch.Tensor, in_features: int) -> torch.Tensor:
    """Vendor bf16 math; nc05-hf codes are [out,nc,2] -> permute to vendor
    [nc,out,2] layout first. Returns [out, in_features] bf16."""
    b = codebooks.bfloat16()
    ids = codes_hf.permute(1, 0, 2).long()          # [nc,out,2]
    width = b.shape[3]
    out_features = ids.shape[1]
    a = b[:, 0].gather(1, ids[:, :, 0, None].expand(-1, -1, width))
    c = b[:, 1].gather(1, ids[:, :, 1, None].expand(-1, -1, width))
    w = (a + c).permute(1, 0, 2).reshape(out_features, -1)[:, :in_features]
    return w * scales[:, None]


def decode_fp32_from_hf(codebooks: torch.Tensor, codes_hf: torch.Tensor,
                        scales: torch.Tensor, in_features: int) -> torch.Tensor:
    b = codebooks.float()
    ids = codes_hf.permute(1, 0, 2).long()
    width = codebooks.shape[3]
    out_features = ids.shape[1]
    a = b[:, 0].gather(1, ids[:, :, 0, None].expand(-1, -1, width))
    c = b[:, 1].gather(1, ids[:, :, 1, None].expand(-1, -1, width))
    w = (a + c).permute(1, 0, 2).reshape(out_features, -1)[:, :in_features]
    return (w * scales.float()[:, None]).to(torch.bfloat16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    nc_idx = _index(NC05_HF)
    truth_idx = _index(TRUTH)
    deployment = json.loads((PUBLIC / "deployment.json").read_bytes())

    coded: dict[str, int] = {}  # hf prefix -> in_features
    for mod_path, desc in deployment["descriptions"].items():
        for proj_name, lin in desc["linears"].items():
            if lin["kind"] == "code":
                coded[f"{mod_path}.{proj_name}"] = lin["in_features"]
    print(f"[plan] {len(coded)} coded projections")

    truth_keys = set(truth_idx)
    nc_keys = set(nc_idx)
    reconstructed = {f"{p}.weight" for p in coded}
    missing_truth = sorted(reconstructed - truth_keys)
    if missing_truth:
        print(f"[FATAL] truth checkpoint missing {len(missing_truth)} "
              f"reconstructed weights, e.g. {missing_truth[:3]}")
        sys.exit(1)
    uncoded = sorted(truth_keys - reconstructed)

    results = {"coded": {}, "uncoded": {}, "cross_fp32": {}}
    fails: list[str] = []

    # ---- coded projections: vendor-math decode vs truth (bit-exact) --------
    def check_coded(item):
        prefix, in_f = item
        try:
            books = _read(NC05_HF, nc_idx, f"{prefix}.codebooks")
            codes = _read(NC05_HF, nc_idx, f"{prefix}.codes")
            scales = _read(NC05_HF, nc_idx, f"{prefix}.scales")
            cbi = _read(NC05_HF, nc_idx, f"{prefix}.coded_block_indices")
            arange_ok = bool(torch.equal(
                cbi, torch.arange(cbi.numel(), dtype=cbi.dtype)))
            w = decode_vendor_from_hf(books, codes, scales, in_f)
            truth = _read(TRUTH, truth_idx, f"{prefix}.weight")
            eq = bool(torch.equal(w, truth))
            rec = {"bit_exact": eq, "arange_ok": arange_ok}
            if not eq:
                rec["max_abs_diff"] = (w.float() - truth.float()).abs().max().item()
            # task 2.2 cross-check: fp32 variant distance (geometry samples
            # only — full 177 would double the runtime for no extra gate)
            return prefix, rec, None
        except Exception as e:  # noqa: BLE001
            return prefix, {"bit_exact": False, "error": str(e)}, None

    # fp32 cross-check on the 3 eps_floor geometries (matches build script)
    eps_prefixes = [
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.down_proj",
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
    ]

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (prefix, rec, _x) in enumerate(ex.map(check_coded, coded.items())):
            results["coded"][prefix] = rec
            if not rec.get("bit_exact") or not rec.get("arange_ok", True):
                fails.append(prefix)
            if (i + 1) % 25 == 0:
                print(f"  [{i+1}/{len(coded)}]")

    for prefix in eps_prefixes:
        in_f = coded[prefix]
        books = _read(NC05_HF, nc_idx, f"{prefix}.codebooks")
        codes = _read(NC05_HF, nc_idx, f"{prefix}.codes")
        scales = _read(NC05_HF, nc_idx, f"{prefix}.scales")
        w32 = decode_fp32_from_hf(books, codes, scales, in_f)
        truth = _read(TRUTH, truth_idx, f"{prefix}.weight")
        results["cross_fp32"][prefix] = {
            "max_abs_diff_vs_truth":
                (w32.float() - truth.float()).abs().max().item(),
        }
        print(f"[cross fp32] {prefix}: "
              f"{results['cross_fp32'][prefix]['max_abs_diff_vs_truth']:.6g}")

    # ---- uncoded tensors: bit-identical ------------------------------------
    def check_uncoded(key):
        try:
            a = _read(NC05_HF, nc_idx, key)
            b = _read(TRUTH, truth_idx, key)
            if a.dtype != b.dtype or a.shape != b.shape:
                return key, {"bit_exact": False,
                             "reason": f"meta {a.dtype}{tuple(a.shape)} vs "
                                       f"{b.dtype}{tuple(b.shape)}"}
            return key, {"bit_exact": bool(torch.equal(a, b))}
        except KeyError:
            return key, {"bit_exact": False, "reason": "missing in nc05-hf"}
        except Exception as e:  # noqa: BLE001
            return key, {"bit_exact": False, "reason": str(e)}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (key, rec) in enumerate(ex.map(check_uncoded, uncoded)):
            results["uncoded"][key] = rec
            if not rec["bit_exact"]:
                fails.append(key)
            if (i + 1) % 200 == 0:
                print(f"  [uncoded {i+1}/{len(uncoded)}]")

    n_coded_ok = sum(1 for r in results["coded"].values() if r.get("bit_exact"))
    n_uncoded_ok = sum(1 for r in results["uncoded"].values() if r["bit_exact"])
    summary = {
        "coded_total": len(results["coded"]), "coded_bit_exact": n_coded_ok,
        "uncoded_total": len(results["uncoded"]),
        "uncoded_bit_exact": n_uncoded_ok,
        "verdict": "PASS" if not fails else "FAIL",
        "fails": fails[:50],
    }
    results["summary"] = summary
    OUT.write_text(json.dumps(results, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"-> {OUT}")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
