#!/usr/bin/env python3
"""Build the nc05 dequantised *truth* checkpoint (change
nc05-reconstruction-alignment-verify, task 1.1/1.2).

Every coded projection of the PUBLIC checkpoint
(`qwen3.8-27b-native-0.5-public`, 177 coded linears) is reconstructed with the
vendor's exact decode math (`loader/representation.py::decoded_weight`):
bf16 gather, **bf16 addition** of the two tables, multiply by bf16 scales —
no fp32 accumulation anywhere.  Uncoded tensors are copied from the public
checkpoint byte-identically, so the result is a pure-dense HF checkpoint that
holds exactly the numbers the vendor format means.

Task 1.2 (eps_floor): for 3 representative geometries the fp32-accumulation
variant of the same decode is computed and max|delta| vs the vendor math is
archived to `.scratch/nc05_align_verify/eps_floor.json`.  This is the
physical lower bound for every later numeric tolerance.

Usage:
  python tools/native_codebook/build_nc05_deqd_truth.py
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[3]  # vllm_dev/
PUBLIC = REPO / "models/qwen3.8-27b-native-0.5-public"
NC05_HF = Path("/data3/xiongchenhui/qwen38-27b-nc05-hf")
DST = Path("/data3/xiongchenhui/qwen38-27b-nc05-deqd-hf")
OUT_SCRATCH = REPO / ".scratch/nc05_align_verify"
SHARD_BYTES = 4 * 1024**3
CODED_SUFFIXES = (".books", ".codes", ".scales")

# eps_floor representative geometries: (class label, mod_path, proj_name)
EPS_GEOMS = [
    ("gate_proj",  "model.language_model.layers.0.mlp",         "gate_proj"),
    ("down_proj",  "model.language_model.layers.0.mlp",         "down_proj"),
    ("in_proj_qkv", "model.language_model.layers.0.linear_attn", "in_proj_qkv"),
]


def load_named(manifest, src: Path, name: str) -> torch.Tensor:
    row = manifest[name]
    with safe_open(str(src / row["path"]), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def decode_vendor(books: torch.Tensor, codes: torch.Tensor,
                  scales: torch.Tensor, out_features: int,
                  in_features: int) -> torch.Tensor:
    """Vendor math, loader/representation.py::decoded_weight, all bf16.

    books [nc,2,K,8] bf16; codes [nc,out,2] u8; scales [out] bf16.
    """
    b = books.bfloat16()
    ids = codes.long()
    width = b.shape[3]
    a = b[:, 0].gather(1, ids[:, :, 0, None].expand(-1, -1, width))
    c = b[:, 1].gather(1, ids[:, :, 1, None].expand(-1, -1, width))
    w = (a + c).permute(1, 0, 2).reshape(out_features, -1)[:, :in_features]
    return w * scales[:, None]


def decode_fp32(books: torch.Tensor, codes: torch.Tensor,
                scales: torch.Tensor, out_features: int,
                in_features: int) -> torch.Tensor:
    """fp32-accumulation variant (runtime expand path formula), cast bf16."""
    b = books.float()
    ids = codes.long()
    width = books.shape[3]
    a = b[:, 0].gather(1, ids[:, :, 0, None].expand(-1, -1, width))
    c = b[:, 1].gather(1, ids[:, :, 1, None].expand(-1, -1, width))
    w = (a + c).permute(1, 0, 2).reshape(out_features, -1)[:, :in_features]
    return (w * scales.float()[:, None]).to(torch.bfloat16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=str(PUBLIC))
    ap.add_argument("--nc05-hf", default=str(NC05_HF))
    ap.add_argument("--dst", default=str(DST))
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    OUT_SCRATCH.mkdir(parents=True, exist_ok=True)

    deployment = json.loads((src / "deployment.json").read_bytes())
    if deployment.get("schema") != "qwen38-standalone-compressed-v1":
        raise SystemExit(f"unsupported schema: {deployment.get('schema')}")
    descriptions = deployment["descriptions"]
    manifest = deployment["tensors"]

    # ---- enumerate coded linears -------------------------------------------
    coded: dict[str, tuple[str, dict]] = {}  # hf weight key -> (tensor prefix, spec)
    for mod_path, desc in descriptions.items():
        for proj_name, lin in desc["linears"].items():
            if lin["kind"] != "code":
                continue
            prefix = f"{mod_path}.{proj_name}"
            coded[f"{prefix}.weight"] = (prefix, lin)
    print(f"[plan] {len(coded)} coded projections to reconstruct")

    # ---- eps_floor: vendor bf16 math vs fp32 variant (3 geometries) --------
    eps = {}
    for label, mod_path, proj in EPS_GEOMS:
        prefix = f"{mod_path}.{proj}"
        lin = descriptions[mod_path]["linears"][proj]
        books = load_named(manifest, src, f"{prefix}.books")
        codes = load_named(manifest, src, f"{prefix}.codes")
        scales = load_named(manifest, src, f"{prefix}.scales")
        out_f, in_f = lin["out_features"], lin["in_features"]
        w_v = decode_vendor(books, codes, scales, out_f, in_f)
        w_f = decode_fp32(books, codes, scales, out_f, in_f)
        diff = (w_v.float() - w_f.float()).abs()
        eps[label] = {
            "prefix": prefix,
            "shape": list(w_v.shape),
            "max_abs_diff": diff.max().item(),
            "mean_abs_diff": diff.mean().item(),
            "frac_nonzero": (diff > 0).float().mean().item(),
            "vendor_abs_max": w_v.float().abs().max().item(),
        }
        print(f"[eps_floor] {label}: max|d|={eps[label]['max_abs_diff']:.6g} "
              f"nonzero={eps[label]['frac_nonzero']:.4%}")
    eps["bf16_ulp_note"] = ("bf16 has 8 mantissa bits; 1 ULP at |w| is "
                            "|w|*2^-8 .. |w|*2^-7 depending on binade")
    (OUT_SCRATCH / "eps_floor.json").write_text(json.dumps(eps, indent=2))
    print(f"[eps_floor] -> {OUT_SCRATCH/'eps_floor.json'}")

    # ---- stream-build sharded truth checkpoint -----------------------------
    producers: dict[str, str] = {}  # out_key -> "copy:<name>" | "decode:<prefix>"
    for name in manifest:
        if name.endswith(CODED_SUFFIXES):
            continue
        producers[f"copy:{name}"] = name
    for wkey, (prefix, _lin) in coded.items():
        producers[f"decode:{prefix}"] = wkey

    dst.mkdir(parents=True, exist_ok=True)
    index: dict[str, str] = {}
    shard: dict[str, torch.Tensor] = {}
    shard_size = 0
    shard_no = 0
    n_shards_est = None
    t0 = time.time()
    total_bytes = 0

    def flush():
        nonlocal shard, shard_size, shard_no
        if not shard:
            return
        shard_no += 1
        fname = f"model-{shard_no:05d}-of-00000.safetensors"  # renamed later
        save_file(shard, str(dst / fname))
        for k in shard:
            index[k] = fname
        print(f"[write] shard {shard_no} ({len(shard)} tensors, "
              f"{shard_size/1024**3:.2f} GiB) [{time.time()-t0:.0f}s]")
        shard = {}
        shard_size = 0

    for key in sorted(producers):
        kind, name = key.split(":", 1)
        if kind == "copy":
            t = load_named(manifest, src, name)
            out_key = name
        else:
            lin = None
            for mod_path, desc in descriptions.items():
                for proj_name, cand in desc["linears"].items():
                    if f"{mod_path}.{proj_name}" == name:
                        lin = cand
                        break
                if lin is not None:
                    break
            assert lin is not None, f"spec not found for {name}"
            books = load_named(manifest, src, f"{name}.books")
            codes = load_named(manifest, src, f"{name}.codes")
            scales = load_named(manifest, src, f"{name}.scales")
            t = decode_vendor(books, codes, scales,
                              lin["out_features"], lin["in_features"])
            out_key = producers[key]
            del books, codes
        if shard and shard_size + t.nbytes > SHARD_BYTES:
            flush()
        shard[out_key] = t
        shard_size += t.nbytes
        total_bytes += t.nbytes
    flush()
    print(f"[write] {shard_no} shards, {total_bytes/1024**3:.2f} GiB total")

    # rename shard files to canonical N-of-M form
    for old in sorted(dst.glob("model-*-of-00000.safetensors")):
        no = int(old.name.split("-")[1])
        new = dst / f"model-{no:05d}-of-{shard_no:05d}.safetensors"
        old.rename(new)
    index = {k: v.replace("of-00000", f"of-{shard_no:05d}")
             for k, v in index.items()}
    json.dump({"metadata": {"total_size": total_bytes}, "weight_map": index},
              open(dst / "model.safetensors.index.json", "w"), indent=2)

    # ---- config: nc05-hf config minus quantization_config ------------------
    cfg = json.load(open(Path(args.nc05_hf) / "config.json"))
    cfg.pop("quantization_config", None)
    json.dump(cfg, open(dst / "config.json", "w"), indent=2)
    for fname in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model",
                  "generation_config.json", "chat_template.jinja",
                  "special_tokens_map.json", "vocab.json", "merges.txt",
                  "preprocessor_config.json", "video_preprocessor_config.json"):
        p = Path(args.nc05_hf) / fname
        if p.exists():
            shutil.copy2(p, dst / fname)

    # ---- in-script verification: independent slow-loop decode, 3 samples ---
    print("[verify] reloading 3 sample projections from written checkpoint")
    ok = True
    samples = [sorted(coded)[0], sorted(coded)[len(coded)//2], sorted(coded)[-1]]
    for wkey in samples:
        prefix, lin = coded[wkey]
        books = load_named(manifest, src, f"{prefix}.books").float()
        codes = load_named(manifest, src, f"{prefix}.codes").long()
        scales = load_named(manifest, src, f"{prefix}.scales")
        out_f, in_f = lin["out_features"], lin["in_features"]
        nc, bw = books.shape[0], books.shape[3]
        ref = torch.zeros(out_f, nc * bw, dtype=torch.bfloat16)
        for bblk in range(nc):  # slow independent bf16-math loop
            w_blk = (books[bblk, 0, codes[bblk, :, 0]].bfloat16()
                     + books[bblk, 1, codes[bblk, :, 1]].bfloat16())
            ref[:, bblk * bw:(bblk + 1) * bw] = (w_blk * scales[:, None]).bfloat16()
        ref = ref[:, :in_f]
        with safe_open(str(dst / index[wkey]), framework="pt", device="cpu") as f:
            got = f.get_tensor(wkey)
        diff = (got.float() - ref.float()).abs().max().item()
        shape_ok = tuple(got.shape) == (out_f, in_f)
        if diff != 0.0 or not shape_ok:
            ok = False
            print(f"  FAIL {wkey}: diff={diff} shape={tuple(got.shape)}")
        else:
            print(f"  PASS {wkey} {tuple(got.shape)}")
    print(f"[verify] samples: {'PASS' if ok else 'FAIL'}")

    n_uncoded = sum(1 for k in producers if k.startswith("copy:"))
    summary = {
        "dst": str(dst), "shards": shard_no,
        "total_gib": total_bytes / 1024**3,
        "coded_reconstructed": len(coded), "uncoded_copied": n_uncoded,
        "tensors_written": len(index),
        "sample_verify": "PASS" if ok else "FAIL",
        "elapsed_s": time.time() - t0,
    }
    (OUT_SCRATCH / "l0_build_truth.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
