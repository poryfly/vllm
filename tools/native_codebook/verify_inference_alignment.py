#!/usr/bin/env python3
"""Verify that the native_codebook inference path reproduces the dense model.

The reference is a *dequantised* dense checkpoint: every coded projection is
materialised as a plain bf16 ``.weight`` via ``decode(codebooks, codes,
scales)``.  Both checkpoints therefore hold the same numbers, so any
difference in output is an inference-path difference (loading, gather kernel,
accumulation order), not quantisation error.

Phases
  weights   CPU.  Decode every coded projection and compare with the dense
            checkpoint; compare every remaining tensor bit-exactly.
  kernel    GPU.  Run ``native_codebook_gemv`` on the real tensors and compare
            with ``F.linear`` against the decoded dense weight.
  logits    GPU.  ``prompt_logprobs`` for the same token ids from both engines
            (top-1 agreement, per-position delta, rank changes).
  generate  GPU.  Greedy continuation token ids from both engines.

Usage:
  python verify_inference_alignment.py \
      --coded models/qwen3.8-27b-native-codebook-hf \
      --dense models/qwen3.8-27b-dense-probe \
      --phases weights,kernel,logits,generate
"""

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

# Keep the engine in this process so lm_head hooks see the forward pass.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

# <repo>/vllm/tools/native_codebook/this.py -> <repo>/vllm/model_executor/...
REPO = Path(__file__).resolve().parents[2]


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coded", required=True, help="codebook checkpoint")
    p.add_argument("--dense", required=True, help="dequantised dense checkpoint")
    p.add_argument("--original", default="",
                   help="original packed base checkpoint (tensors/ layout); "
                        "used by the 'original' phase")
    p.add_argument("--phases", default="weights,kernel,logits,generate")
    p.add_argument("--gpu", default="0")
    p.add_argument("--num-prompts", type=int, default=3,
                   help="logits/generate: number of synthetic prompts")
    p.add_argument("--input-len", type=int, default=512)
    p.add_argument("--top-k", type=int, default=20,
                   help="prompt_logprobs depth")
    p.add_argument("--gen-tokens", type=int, default=64)
    p.add_argument("--mode", choices=["graph", "eager"], default="graph")
    p.add_argument("--gpu-mem-util", type=float, default=0.85)
    p.add_argument("--kernel-projs", default="0:in_proj_qkv,0:down_proj,40:gate_proj",
                   help="layer:projection samples for the kernel phase")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Weight phase
# ---------------------------------------------------------------------------

def _index(model_dir: Path) -> dict[str, str]:
    idx_path = model_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        raise SystemExit(f"{model_dir}: no model.safetensors.index.json")
    return json.loads(idx_path.read_text())["weight_map"]


def _read(model_dir: Path, index: dict, key: str) -> torch.Tensor:
    from safetensors import safe_open
    with safe_open(str(model_dir / index[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def decode(codebooks: torch.Tensor, codes: torch.Tensor,
           scales: torch.Tensor) -> torch.Tensor:
    """Same arithmetic as native_codebook._reconstruct_weight (identity basis)."""
    num_blocks, num_tables, _, bw = codebooks.shape
    out_features = codes.shape[0]
    block_idx = torch.arange(num_blocks)
    decoded = torch.zeros(out_features, num_blocks, bw, dtype=torch.float32)
    for t in range(num_tables):
        table_t = codebooks[block_idx, t]                       # [nb, K, bw]
        decoded += table_t[block_idx[None, :], codes[:, :, t].long()].float()
    return (decoded.reshape(out_features, -1) * scales.float()[:, None]).to(
        torch.bfloat16)


def phase_weights(coded: Path, dense: Path) -> bool:
    ci, di = _index(coded), _index(dense)
    coded_keys = [k for k in ci if k.endswith(".codes")]
    prefixes = [k[:-len(".codes")] for k in sorted(coded_keys)]

    print(f"[weights] {len(prefixes)} coded projections")
    worst = 0.0
    exact = 0
    for prefix in prefixes:
        codes = _read(coded, ci, f"{prefix}.codes")
        codebooks = _read(coded, ci, f"{prefix}.codebooks")
        scales = _read(coded, ci, f"{prefix}.scales")
        for extra in (".dense_values", ".dense_block_indices"):
            if f"{prefix}{extra}" in ci:
                raise SystemExit(f"{prefix}{extra}: mixed projections unsupported")
        got = decode(codebooks, codes, scales)
        ref_key = f"{prefix}.weight"
        if ref_key not in di:
            raise SystemExit(f"{ref_key} missing from dense checkpoint")
        ref = _read(dense, di, ref_key)
        if got.shape != ref.shape:
            raise SystemExit(f"{prefix}: shape {tuple(got.shape)} vs {tuple(ref.shape)}")
        err = (got.float() - ref.float()).abs().max().item()
        worst = max(worst, err)
        exact += int(err == 0.0)
        if err:
            print(f"  MISMATCH {prefix}: max|diff| = {err:.3e}")
    print(f"[weights] coded: {exact}/{len(prefixes)} bit-exact, "
          f"worst max|diff| = {worst:.3e}")

    shared = [k for k in ci
              if k in di and k.endswith(".weight")
              and not k.endswith(".scales")]
    print(f"[weights] {len(shared)} shared dense tensors")
    mismatched = []
    for key in shared:
        a = _read(coded, ci, key)
        b = _read(dense, di, key)
        if a.shape != b.shape or not torch.equal(a, b):
            d = (a.float() - b.float()).abs().max().item() if a.shape == b.shape else float("nan")
            mismatched.append((key, d))
    if mismatched:
        for key, d in mismatched[:10]:
            print(f"  MISMATCH {key}: max|diff| = {d:.3e}")
    print(f"[weights] dense: {len(shared) - len(mismatched)}/{len(shared)} identical")

    ok = exact == len(prefixes) and not mismatched
    print(f"[weights] {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# Kernel phase
# ---------------------------------------------------------------------------

def phase_kernel(args, coded: Path) -> bool:
    from safetensors import safe_open
    from vllm.model_executor.layers.quantization.native_codebook_triton import (
        native_codebook_gemv)

    ci = _index(coded)
    print(f"[kernel] device = {torch.cuda.get_device_name(0)}")
    ok = True
    for spec in args.kernel_projs.split(","):
        layer, proj = spec.split(":")
        prefix = f"model.language_model.layers.{layer}"
        # projections live either under linear_attn or mlp
        cand = [k[:-len(".codes")] for k in ci
                if k.endswith(".codes") and k.startswith(prefix)
                and k.split(".")[-2] == proj]
        if not cand:
            print(f"  SKIP layer{layer}.{proj}: no coded projection")
            continue
        p = cand[0]
        with safe_open(str(coded / ci[f"{p}.codes"]), framework="pt",
                       device="cuda") as f:
            codes = f.get_tensor(f"{p}.codes")
        with safe_open(str(coded / ci[f"{p}.codebooks"]), framework="pt",
                       device="cuda") as f:
            codebooks = f.get_tensor(f"{p}.codebooks")
        with safe_open(str(coded / ci[f"{p}.scales"]), framework="pt",
                       device="cuda") as f:
            scales = f.get_tensor(f"{p}.scales")

        w = decode(codebooks.cpu(), codes.cpu(), scales.cpu()).to("cuda")
        nb = codes.shape[1]
        idx = torch.arange(nb, dtype=torch.int32, device="cuda")
        in_features = nb * codebooks.shape[3]

        for batch in (1, 8):
            torch.manual_seed(0)
            x = torch.randn(batch, in_features, dtype=torch.bfloat16, device="cuda")
            ref = torch.nn.functional.linear(x, w)
            got = native_codebook_gemv(x, codes, codebooks, scales, idx,
                                       None, None, None, "identity")
            scale = ref.float().abs().max().item() or 1.0
            err = (got.float() - ref.float()).abs().max().item()
            rel = err / scale
            status = "PASS" if rel <= 1e-2 else "FAIL"
            ok &= rel <= 1e-2
            print(f"  {p} batch={batch}: max|diff|={err:.3e} "
                  f"({rel * 100:.3f}% of max|out|) {status}")
        del codes, codebooks, scales, w
        torch.cuda.empty_cache()
    print(f"[kernel] {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# Engine phases
# ---------------------------------------------------------------------------

def phase_original(original: Path, dense: Path) -> bool:
    """Prove the dense reference *is* the original base checkpoint.

    The original ships in its native packed form (``<proj>.books`` /
    ``.codes`` / ``.scales`` per tensor). Decoding it and comparing with the
    dense checkpoint shows whether the reference is the base model itself
    rather than some re-quantised or re-randomised variant.
    """
    from safetensors import safe_open
    tdir = original / "tensors"
    if not tdir.is_dir():
        raise SystemExit(f"{original}: no tensors/ directory")
    names = sorted(p.name[:-len(".safetensors")]
                   for p in tdir.glob("*.safetensors"))
    coded = [n[:-len(".codes")] for n in names if n.endswith(".codes")]
    di = _index(dense)
    print(f"[original] {original.name}: {len(names)} tensors, "
          f"{len(coded)} coded projections")

    def load(name: str) -> torch.Tensor:
        with safe_open(str(tdir / f"{name}.safetensors"), framework="pt") as f:
            return f.get_tensor(f.keys()[0])

    worst = 0.0
    exact = checked = 0
    for prefix in coded:
        books = load(f"{prefix}.books")                     # [blocks, T, K, bw]
        codes = load(f"{prefix}.codes").permute(1, 0, 2).contiguous()  # [out, blocks, T]
        scales = load(f"{prefix}.scales")
        got = decode(books, codes, scales)
        key = f"{prefix}.weight"
        if key not in di:
            print(f"  MISSING in dense reference: {key}")
            continue
        ref = _read(dense, di, key)
        err = (got.float() - ref.float()).abs().max().item()
        worst = max(worst, err)
        exact += int(err == 0.0)
        checked += 1
        if err:
            print(f"  MISMATCH {prefix}: max|diff| = {err:.3e}")
    print(f"[original] coded: {exact}/{checked} bit-exact, "
          f"worst max|diff| = {worst:.3e}")

    plain = [n for n in names
             if n.endswith(".weight") and not n.startswith("mtp.")
             and n in di]
    bad = []
    for name in plain:
        a = load(name)
        b = _read(dense, di, name)
        if a.shape != b.shape or not torch.equal(a, b):
            bad.append(name)
    print(f"[original] dense tensors: {len(plain) - len(bad)}/{len(plain)} identical")
    for name in bad[:10]:
        print(f"  MISMATCH {name}")

    ok = exact == checked and not bad
    print(f"[original] {'PASS' if ok else 'FAIL'} "
          f"(dense reference is the original base model bit-for-bit)")
    return ok


def make_prompts(count: int, length: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(1234)
    # Low ids avoid special tokens; only the length matters.
    return [torch.randint(0, 1000, (length,), generator=g).tolist()
            for _ in range(count)]


def run_engine(model: str, args, with_logprobs: bool):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        dtype="bfloat16",
        trust_remote_code=True,
        enforce_eager=(args.mode == "eager"),
        enable_prefix_caching=False,
        max_model_len=max(args.input_len + args.gen_tokens + 8, 512),
        max_num_seqs=8,
        gpu_memory_utilization=args.gpu_mem_util,
        max_logprobs=max(args.top_k, 20) if with_logprobs else 20,
    )
    prompts = [{"prompt_token_ids": ids}
               for ids in make_prompts(args.num_prompts, args.input_len)]
    sp_kwargs = dict(temperature=0.0, max_tokens=args.gen_tokens,
                     ignore_eos=True)
    if with_logprobs:
        sp_kwargs["prompt_logprobs"] = args.top_k
    sp = SamplingParams(**sp_kwargs)
    outs = llm.generate(prompts, sp, use_tqdm=False)

    result = []
    for out in outs:
        plp = None
        if with_logprobs:
            plp = [None if d is None else
                   {int(t): lp.logprob for t, lp in d.items()}
                   for d in out.prompt_logprobs]
        result.append({
            "tokens": list(out.outputs[0].token_ids),
            "prompt_logprobs": plp,
        })
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return result


def compare_logits(a, b) -> dict:
    positions = 0
    top1_same = 0
    top5_overlap = []
    deltas = []
    max_delta = 0.0
    worst = None
    for ra, rb in zip(a, b):
        for i, (pa, pb) in enumerate(zip(ra["prompt_logprobs"],
                                         rb["prompt_logprobs"])):
            if pa is None or pb is None:
                continue
            positions += 1
            ta = sorted(pa, key=pa.get, reverse=True)
            tb = sorted(pb, key=pb.get, reverse=True)
            if ta[0] == tb[0]:
                top1_same += 1
            top5_overlap.append(len(set(ta[:5]) & set(tb[:5])) / 5.0)
            for tok in set(ta[:5]) | set(tb[:5]):
                if tok in pa and tok in pb:
                    d = abs(pa[tok] - pb[tok])
                    deltas.append(d)
                    if d > max_delta:
                        max_delta = d
                        worst = (i, tok, pa[tok], pb[tok])
    deltas_t = torch.tensor(deltas) if deltas else torch.zeros(1)
    return {
        "positions": positions,
        "top1_agreement": top1_same / positions if positions else 0.0,
        "top5_overlap": sum(top5_overlap) / len(top5_overlap) if top5_overlap else 0.0,
        "max_delta": max_delta,
        "p99_delta": torch.quantile(deltas_t, 0.99).item(),
        "mean_delta": deltas_t.mean().item(),
        "worst": worst,
    }


def capture_raw_logits(model: str, args):
    """Full-vocabulary fp32 logits straight out of lm_head.

    Eager, compilation disabled, engine in-process: the forward hook then sees
    the real tensor instead of a graph replay.
    """
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        dtype="bfloat16",
        trust_remote_code=True,
        enforce_eager=True,
        compilation_config=0,
        enable_prefix_caching=False,
        max_model_len=max(args.input_len + 8, 512),
        max_num_seqs=1,
        gpu_memory_utilization=args.gpu_mem_util,
        max_logprobs=max(args.top_k, 20),
    )
    inner = llm.llm_engine.model_executor.driver_worker.model_runner.model
    del inner  # the module tree is only needed to confirm the model is built

    # logits_processor calls lm_head.quant_method.apply directly, so a module
    # forward hook never fires. Patch the projection itself.
    from vllm.model_executor.layers import logits_processor as lpmod
    store: list[torch.Tensor] = []
    orig_apply_head = lpmod.LogitsProcessor._apply_head

    def patched(self, lm_head, hidden_states, embedding_bias):
        out = orig_apply_head(self, lm_head, hidden_states, embedding_bias)
        store.append(out.detach().float().cpu())
        return out

    lpmod.LogitsProcessor._apply_head = patched
    try:
        ids = make_prompts(1, args.input_len)[0]
        sp = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True,
                            prompt_logprobs=args.top_k)
        llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)
    finally:
        lpmod.LogitsProcessor._apply_head = orig_apply_head

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    if not store:
        raise SystemExit(f"{model}: logits projection never ran")

    # Prefill computes logits for every prompt position; decode adds one row.
    prefill = max(store, key=lambda t: t.shape[0])
    print(f"  {Path(model).name}: captured {len(store)} lm_head call(s), "
          f"using {tuple(prefill.shape)}")
    return prefill


def compare_raw(a: torch.Tensor, b: torch.Tensor) -> dict:
    n = min(a.shape[0], b.shape[0])
    a, b = a[:n].float(), b[:n].float()
    diff = (a - b).abs()
    flat = diff.flatten()
    if flat.numel() > 8_000_000:
        g = torch.Generator().manual_seed(0)
        sample = flat[torch.randint(0, flat.numel(), (8_000_000,), generator=g)]
    else:
        sample = flat
    top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    scale = a.abs().max().item()
    return {
        "rows": n,
        "vocab": a.shape[1],
        "max_logit": scale,
        "max_delta": diff.max().item(),
        "mean_delta": diff.mean().item(),
        "p999_delta": torch.quantile(sample, 0.999).item(),
        "top1_agreement": top1,
        "min_cosine": cos.min().item(),
        "exact_rows": int((diff.max(-1).values == 0).sum().item()),
    }


def phase_logits_raw(args, coded, dense) -> bool:
    print("[logits_raw] codebook engine...", flush=True)
    a = capture_raw_logits(str(coded), args)
    print("[logits_raw] dense engine...", flush=True)
    b = capture_raw_logits(str(dense), args)
    s = compare_raw(a, b)
    print(f"  rows x vocab            : {s['rows']} x {s['vocab']}")
    print(f"  max |logit|             : {s['max_logit']:.3f}")
    print(f"  mean |dlogit|           : {s['mean_delta']:.3e}")
    print(f"  p99.9 |dlogit|          : {s['p999_delta']:.3e}")
    print(f"  max   |dlogit|          : {s['max_delta']:.3e}")
    print(f"  top-1 agreement         : {s['top1_agreement'] * 100:.3f}%")
    print(f"  min cosine similarity   : {s['min_cosine']:.8f}")
    print(f"  bit-identical rows      : {s['exact_rows']}/{s['rows']}")
    ok = s["top1_agreement"] >= 0.999 and s["min_cosine"] >= 0.9999
    print(f"[logits_raw] {'PASS' if ok else 'FAIL'}")
    return ok


def phase_logits(args, coded, dense):
    a = run_engine(str(coded), args, with_logprobs=True)
    print("[logits] building dense engine...", flush=True)
    b = run_engine(str(dense), args, with_logprobs=True)
    stats = compare_logits(a, b)
    print(f"  positions compared      : {stats['positions']}")
    print(f"  top-1 token agreement   : {stats['top1_agreement'] * 100:.3f}%")
    print(f"  mean top-5 overlap      : {stats['top5_overlap'] * 100:.1f}%")
    print(f"  mean |dlogprob|         : {stats['mean_delta']:.3e}")
    print(f"  p99    |dlogprob|       : {stats['p99_delta']:.3e}")
    print(f"  max    |dlogprob|       : {stats['max_delta']:.3e}")
    if stats["worst"]:
        pos, tok, va, vb = stats["worst"]
        print(f"    worst at position {pos}, token {tok}: "
              f"{va:.6f} vs {vb:.6f}")
    out_a = [r["tokens"] for r in a]
    out_b = [r["tokens"] for r in b]
    print(f"  prompt count            : {len(out_a)}")
    ok = stats["top1_agreement"] >= 0.99 and stats["max_delta"] <= 0.2
    print(f"[logits] {'PASS' if ok else 'FAIL'}")
    return ok, (out_a, out_b)


def phase_generate(out_a, out_b) -> bool:
    print("[generate] greedy continuations (from the logits phase)")
    ok = True
    for i, (ta, tb) in enumerate(zip(out_a, out_b)):
        if ta == tb:
            print(f"  prompt {i}: IDENTICAL ({len(ta)} tokens)")
            continue
        ok = False
        first = next(j for j, (x, y) in enumerate(zip(ta, tb)) if x != y)
        print(f"  prompt {i}: DIFFERENT at step {first} "
              f"({len(ta)} tokens), {ta[:8]} vs {tb[:8]}")
    print(f"[generate] {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------

def check_installed_matches_repo():
    """The engine imports the installed package; make sure it is the repo code."""
    import vllm.model_executor.layers.quantization.native_codebook as nc
    installed = Path(nc.__file__).resolve()
    repo = REPO / "vllm" / "model_executor" / "layers" / "quantization"
    for name in ("native_codebook.py", "native_codebook_triton.py"):
        a = hashlib.md5((repo / name).read_bytes()).hexdigest()
        b = hashlib.md5((installed.parent / name).read_bytes()).hexdigest()
        if a != b:
            raise SystemExit(f"{name}: installed package differs from the repo")
    print(f"[env] installed native_codebook matches {repo}")


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    coded, dense = Path(args.coded), Path(args.dense)
    phases = [p for p in args.phases.split(",") if p]

    if "original" in phases:
        if not phase_original(Path(args.original), dense):
            sys.exit(1)

    if "weights" in phases:
        ok = phase_weights(coded, dense)
        if not ok:
            sys.exit(1)

    if {"kernel", "logits", "logits_raw", "generate"} & set(phases):
        torch.cuda.init()
        check_installed_matches_repo()

    if "kernel" in phases:
        if not phase_kernel(args, coded):
            sys.exit(1)

    if "logits_raw" in phases:
        if not phase_logits_raw(args, coded, dense):
            sys.exit(1)

    if "logits" in phases or "generate" in phases:
        ok, outputs = phase_logits(args, coded, dense)
        if "generate" in phases:
            ok &= phase_generate(*outputs)
        if not ok:
            sys.exit(1)

    print("\nALL PASS")


if __name__ == "__main__":
    main()
