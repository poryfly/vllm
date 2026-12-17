# Hbar Codebook Quantization (`hbar_codebook`)

This document covers the `hbar_codebook` quantization method for Qwen3
additive codebook models (0.6B, 32B, and Qwen3.8-27B). It explains the
checkpoint structure, the conversion tool, and how to run and debug inference
in vLLM.

## Overview

Qwen3 hbar codebook models use 8-wide block additive quantization:
each input group of 8 columns is encoded as a sum of two codebook entries
(dual-table design). The 32B model additionally applies a DCT-II and a chain
of Householder reflections to the input activations before the GEMV; the
0.6B and Qwen3.8-27B models use the identity basis (no transform).

The workflow is:

1. **Convert** the native checkpoint to a standard HuggingFace safetensors
   directory with `convert_to_hf_safetensors.py`.
2. **Verify** the conversion with `verify_conversion.py`.
3. **Serve** the converted checkpoint with `vllm serve` or `vllm.LLM` —
   vLLM recognises `quant_method: "hbar_codebook"` in `config.json`
   automatically.

## Quantization config fields

The `quantization_config` block written by the converter into `config.json`:

```json
{
  "quant_method": "hbar_codebook",
  "block_width": 8,
  "num_tables": 2,
  "version": "1.0",
  "layers": {
    "0": {
      "q_proj":   { "mode": "coded",   "codebook_size": 256, "num_coded_blocks": 128,
                    "num_dense_blocks": 0, "basis_type": "identity", "basis_ref": null },
      "o_proj":   { "mode": "dense" },
      ...
    }
  }
}
```

| Field | Description |
|---|---|
| `mode` | `"coded"`, `"mixed"` (coded + dense blocks), or `"dense"` |
| `codebook_size` | Entries per table: 128 (K=128) or 256 (K=256) |
| `num_coded_blocks` | Number of 8-wide coded input blocks |
| `num_dense_blocks` | Number of retained dense input blocks (0 for most layers) |
| `basis_type` | `"identity"` (0.6B) or `"dct"` (32B) |
| `basis_ref` | HF tensor key for the Householder reflection vectors (32B only) |

## Tensor layout in safetensors

For each coded or mixed projection with prefix `model.layers.{i}.{scope}.{proj}`:

| Tensor key suffix | Shape | dtype | Description |
|---|---|---|---|
| `.codes` | `[out, num_coded_blocks, 2]` | uint8 | Table indices |
| `.codebooks` | `[num_coded_blocks, 2, K, 8]` | bf16 | Dual codebooks |
| `.scales` | `[out]` | bf16 | Per-output-row scale |
| `.coded_block_indices` | `[num_coded_blocks]` | int32 | Input block positions |
| `.dense_values` | `[out, num_dense*8]` | bf16 | Retained dense inputs (mixed only) |
| `.dense_block_indices` | `[num_dense]` | int32 | Dense block positions (mixed only) |

Householder basis vectors are stored at:
`model.layers.{i}.hbar_codebook_basis.{group}` where `{group}` is one of
`qkv`, `o`, `gate_up`, `down`.

Dense projections use the standard `model.layers.{i}.{scope}.{proj}.weight`
key.

### Qwen3.5 GDN fused projections

Qwen3.8-27B is a Qwen3.5 hybrid model, so the checkpoint uses both the standard
full-attention/MLP projections and the GDN linear-attention projections. The
coded projections map onto vLLM's fused layers as follows:

| Checkpoint scope | Sub-projection | vLLM fused layer |
|---|---|---|
| `self_attn` | `q_proj`, `k_proj`, `v_proj` | `qkv_proj` |
| `self_attn` | `o_proj` | `o_proj` (standalone) |
| `mlp` | `gate_proj`, `up_proj` | `gate_up_proj` |
| `mlp` | `down_proj` | `down_proj` (standalone) |
| `linear_attn` | `in_proj_qkv`, `in_proj_z` | `in_proj_qkvz` |
| `linear_attn` | `in_proj_b`, `in_proj_a` | `in_proj_ba` (dense) |

The checkpoint weight mapper rewrites `linear_attn.in_proj_qkv.*` into
`linear_attn.in_proj_qkvz.in_proj_qkv_*` (and likewise for `in_proj_z`,
`in_proj_b`, `in_proj_a`), and overrides the model's own GDN stacked-fusion
mapper so the per-sub-projection coded params load without re-sharding.

## Conversion tool

```bash
python tools/hbar_codebook/convert_to_hf_safetensors.py \
  --src models/qwen3-0.6b-50-native-public \
  --dst models/qwen3-0.6b-hbar-codebook-hf \
  --shard-gb 4 \
  --verbose
```

```bash
python tools/hbar_codebook/convert_to_hf_safetensors.py \
  --src models/qwen3-32b-50-native-public \
  --dst models/qwen3-32b-hbar-codebook-hf \
  --shard-gb 4 \
  --verbose
```

```bash
python tools/hbar_codebook/convert_to_hf_safetensors.py \
  --src models/qwen3.8-27b-native-public \
  --dst models/qwen3.8-27b-hbar-codebook-hf \
  --shard-gb 4 \
  --verbose
```

The converter auto-detects source format (`tree` for 0.6B, `layered` for 32B,
`qwen38` for the original Qwen3.8-27B public checkpoint, and the three hbar HF
profiles below). The 32B conversion streams one layer at a time to avoid OOM.

### Qwen3.8-27B source format

Qwen3.8-27B stores every tensor as a separate safetensors file and describes
them in a `deployment.json` with schema `qwen38-standalone-compressed-v1`:

- `descriptions` maps each module path (e.g.
  `model.language_model.layers.0.mlp`) to its `linears`, where each linear is
  either `kind: "code"` (stored as `.books` / `.codes` / `.scales`) or
  `kind: "linear"` (a dense `.weight`).
- Coded tensors use block-major layout: `books [blocks,2,K,8]`,
  `codes [blocks,out,2]`, `scales [out]`. The converter renames `.books` to
  `.codebooks`, transposes `codes` to row-major `[out,blocks,2]`, and
  synthesizes identity `coded_block_indices` (27B has no block reordering or
  mixed dense blocks). All projections use `basis_type: "identity"`.
- Language-model tensors preserve the `model.language_model.` prefix required
  by vLLM's Qwen3.5 VL weight mapper; vision, `lm_head`, and MTP tensors are
  copied unchanged.

### Qwen3.8 training and portable HF inputs

The same converter accepts the fixed-assignment hbar HF artifacts produced
before and after SFT. Training keeps its own block-major layout; only the
offline publication step changes it to the vLLM layout.

| Auto-detected profile | Required identity | Codebooks in source |
|---|---|---|
| `qwen38-hbar-standalone` | `HbarQwen35Codebook`, the standard hbar `auto_map`, `hbar_two_table` | BF16 `books` |
| `qwen38-hbar-portable` | Standalone identity plus `portable-export.json` schema `qwen38-codebook-sft-portable-v1` | BF16 `books`; the manifest and current shard hashes are rechecked |
| `qwen38-hbar-trainer` | `Qwen35CodebookForConditionalGeneration`, `hbar_two_table`, and either no `auto_map` or the exact inherited hbar release `auto_map` (removed on output) | FP32 master `books`; `--expected-model-sha256` is required |

A Trainer source must be the **final, complete directory written by
`model.save_pretrained` / `Trainer.save_model`**, with `config.json`,
`tokenizer.json`, and exactly one of `model.safetensors` or
`model.safetensors.index.json`. Both single-file and ordinary sharded
safetensors are accepted. The expected digest uses the same convention as
`hbar.hf.codebook_sft.export_codebook_sft_release`: the file SHA-256 for a
single-file model, or SHA-256 of canonical JSON containing each sorted shard
path, byte count, and SHA-256 for an indexed model.

The built-in Qwen3.5 training model does not save the initial `mtp.*` module
state. When MTP is enabled, Trainer and training-derived portable inputs must
therefore supply `--mtp-source` pointing to the **initial public or standalone
artifact**. The converter verifies configuration compatibility and restores the
frozen MTP tensors bitwise. Use the same MTP source for direct and indirect
publication; an initial standalone input uses its own MTP state. A missing or
incompatible MTP source fails the conversion rather than silently disabling
MTP.

Compute the Trainer digest (the command only prints it):

```bash
python -I - "$TRAINER" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
single = root / "model.safetensors"
if single.is_file():
    print(sha256(single))
else:
    index = json.loads((root / "model.safetensors.index.json").read_text())
    rows = []
    for relative in sorted(set(index["weight_map"].values())):
        path = root / relative
        rows.append({"path": relative, "bytes": path.stat().st_size,
                     "sha256": sha256(path)})
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    print(hashlib.sha256(canonical).hexdigest())
PY
```

Direct Trainer → vLLM conversion (the destination must not exist):

```bash
python "$VLLM_SOURCE/tools/hbar_codebook/convert_to_hf_safetensors.py" \
  --src "$TRAINER" \
  --dst "$NEW_MODEL" \
  --expected-model-sha256 "$MODEL_SHA256" \
  --mtp-source "$INITIAL_STANDALONE" \
  --shard-gb 4 --verbose
```

For the indirect path, first use the existing
`hbar.hf.codebook_sft.export_codebook_sft_release` to create a new portable
release from the same Trainer directory, then run the same converter with
`--src "$PORTABLE"`, a different new `--dst`, and the **same** `--mtp-source`.
The direct and indirect outputs must be compared tensor-by-tensor.

New hbar HF conversions are written to a sibling staging directory and
atomically renamed only after complete validation. They never overwrite an
existing destination. `hbar-codebook-conversion.json` records source/config
hashes, MTP provenance, books precision conversion, coded/dense/tensor counts,
output shard hashes, and converter source identity.

The converter does not import or execute Python from the source directory.
It rejects optimizer-only directories, missing or mixed weight indexes,
`checkpoint-*` intermediate directories, unconsolidated FSDP/DeepSpeed shards,
conflicting architectures or `auto_map`, and inputs that already declare a
vLLM `quantization_config`. Consolidate a distributed training checkpoint with
the training workflow first; the vLLM converter does not resume training or
merge optimizer/model shards.

Detection, source-digest, portable-manifest, and rejection coverage runs
without a GPU or vLLM import:

```bash
python "$VLLM_SOURCE/tools/hbar_codebook/test_convert_hbar_hf.py"
```

### Validated 27B SFT save and conversion example

On 2026-12-16 the full path was exercised with a real 27B
`SFTTrainer.save_model` directory created without calling `train()`:
`training_steps=0`. This validates serialization and inference only; its
benchmark score is not a training-quality result. `SFTTrainer` saves the
language-model weights and tokenizer but does not preserve the multimodal
processor assets, so release packaging must retain
`preprocessor_config.json`, `video_preprocessor_config.json`, and any missing
tokenizer assets from the initial standalone. Keep the original Trainer
directory unchanged and add these files to a separate release source.

The validated release source and direct/indirect outputs were:

```bash
TRAINER=/data2/workscpace/xiongchenhui/onboard/work/models/qwen38-27b-sft-zero-step-release-trainer
INITIAL=/data2/workscpace/xiongchenhui/onboard/work/models/qwen38-27b-nc05-hf
DIRECT=/data2/workscpace/xiongchenhui/onboard/work/models/qwen38-27b-sft-release-direct-hf
PORTABLE=/data2/workscpace/xiongchenhui/onboard/work/models/qwen38-27b-sft-release-portable
INDIRECT=/data2/workscpace/xiongchenhui/onboard/work/models/qwen38-27b-sft-release-indirect-hf
MODEL_SHA256=f8f70a0563032bbc74e9c5d12a437ef974c637e74b710bb5e8bd360450833fdf
```

```bash
python "$VLLM_SOURCE/tools/hbar_codebook/convert_to_hf_safetensors.py" \
  --src "$TRAINER" --dst "$DIRECT" \
  --expected-model-sha256 "$MODEL_SHA256" --mtp-source "$INITIAL" \
  --shard-gb 4
```

For the indirect run, `export_codebook_sft_release` produced `$PORTABLE` from
a staging copy that differed only by removing the inherited release
`auto_map`; the model SHA stayed identical. The second conversion was:

```bash
python "$VLLM_SOURCE/tools/hbar_codebook/convert_to_hf_safetensors.py" \
  --src "$PORTABLE" --dst "$INDIRECT" \
  --expected-model-sha256 0f4f1d80efada88ce34a0830c171d6ca55b9200d64072c4eb8c984eca2c3d173 \
  --mtp-source "$INITIAL" --shard-gb 4
```

These destinations now exist as retained evidence; use new destination names
for another run. Direct and indirect outputs matched for all 1,730 tensors,
configuration, tokenizer/processor files, weight map, and all eight shard
files byte-for-byte. Every output tensor also matched the Trainer/MTP source
relation: 177 FP32→BF16 books, 177 transposed codes, 177 index vectors, 1,199
retained states, and 15 restored MTP tensors.

| Stage | Wall time | Peak RSS |
|---|---:|---:|
| Zero-step `SFTTrainer.save_model` | 37.22 s | 30.97 GiB |
| Direct Trainer → vLLM | 79.09 s | 36.27 GiB |
| Trainer → portable | 75.58 s | 30.46 GiB |
| Portable → indirect vLLM | 79.61 s | 33.42 GiB |

On one H20, direct and indirect outputs each passed graph, eager, and MTP
runs. Graph and eager comparisons each had 4,096/4,096 full-position logits
rows bitwise equal; graph/eager/MTP each had 8×64 greedy tokens, top-5
logprobs, and dispatch statistics exactly equal. The two logged fused-decode
geometry/batch notices per run are the existing correct expand+GEMM paths;
no kernel failure or exceptional fallback occurred.

The direct model also completed the full MMLU-Pro protocol on six H20 GPUs
(0–5), with 5-shot, 12,032 samples, `max_model_len=16384`,
`max_num_seqs=256`, and `gpu_memory_utilization=0.90`:

```bash
OUT=/data2/workscpace/xiongchenhui/onboard/work/eval/hbar-sft-release-mmlu-pro-full-r4
GPUS=0,1,2,3,4,5 \
MODEL=/data2/workscpace/xiongchenhui/onboard/work/models/qwen38-27b-sft-release-direct-hf \
CACHE_TAG=hbar-sft-release-mmlu-r4 \
bash /data2/workscpace/xiongchenhui/onboard/work/tools/run_hbar_lmeval_vllm_dev.sh \
  "$OUT" 5 mmlu_pro
```

It completed all 12,032 samples in 2,317 seconds (38m37s), scoring 72.5316%.
Against the first retained run (72.7311%), 1,217 raw generations, 172 filtered
answers, and 114 exact-match flags differed; this is recorded as
`replay-mismatch`, not exact-replay and not a standalone quality regression.
Because the artifact was saved with `training_steps=0`, this result is only a
serialization/inference smoke result, not evidence of SFT quality.

### Synthetic acceptance from any working directory

Set `VLLM_SOURCE` to this checkout and run the dependency-light acceptance
command. It creates both source and output in a temporary directory, checks the
new quantization name, tensor layout, transpose and dense keys, and removes its
temporary artifacts on exit:

```bash
python "$VLLM_SOURCE/tools/hbar_codebook/test_convert_qwen38.py"
```

Run the same acceptance with the interpreter from the environment that will
execute the converter; no vLLM import or GPU is required.

## Numerical verification

```bash
# Full 0.6B verification (all 196 projections, zero error expected)
python tools/hbar_codebook/verify_conversion.py \
  --src models/qwen3-0.6b-50-native-public \
  --dst models/qwen3-0.6b-hbar-codebook-hf

# 32B spot-check layers 0, 10, 40, 63
python tools/hbar_codebook/verify_conversion.py \
  --src models/qwen3-32b-50-native-public \
  --dst models/qwen3-32b-hbar-codebook-hf \
  --layers 0,10,40,63
```

Expected output: `All checks passed ✓`.

## Serving with vLLM

```bash
# Single-GPU 0.6B
vllm serve models/qwen3-0.6b-hbar-codebook-hf \
  --quantization hbar_codebook \
  --dtype bfloat16

# Multi-GPU 32B (4× H20)
vllm serve models/qwen3-32b-hbar-codebook-hf \
  --quantization hbar_codebook \
  --tensor-parallel-size 4 \
  --dtype bfloat16
```

The `--quantization hbar_codebook` flag is optional when `config.json`
already declares `quant_method: "hbar_codebook"`.

Keep CUDA graphs on (the default). `--enforce-eager` costs 1.7–3× on decode:
the lookup kernel is launched once per projection group and every launch is
exposed.

Qwen3.8-27B is a hybrid GDN model, so `--max-num-seqs` is bounded by the Mamba
cache rather than the KV cache. The default 1024 exceeds the available blocks;
use `--max-num-seqs 500` or lower.

### Compile path and the custom-op boundary

Without the custom op, `torch.compile` would evaluate the batch-size dispatch
once, while tracing, and vLLM installs
`torch.compiler.skip_all_guards_unsafe`, which drops the guards that would
have forced a recompile. Left alone the warmup batch freezes the branch, and
decode replays the full weight-reconstruction path instead of the lookup
kernel. The linear layer is therefore wrapped in `torch.library.custom_op`
(`hbar_codebook_fused`, `hbar_codebook_standalone`) so the dispatch runs
at execution time. Inside the op, `VLLM_HBAR_CODEBOOK_OP_MAX_BATCH` (default 1) is the
lookup-kernel ceiling; the older `batch <= 16` threshold only applies to the
`VLLM_HBAR_CODEBOOK_CUSTOM_OP=0` fallback.

| Env var | Default | Effect |
|---|---|---|
| `VLLM_HBAR_CODEBOOK_CUSTOM_OP` | `1` | `0` restores the previous behaviour: decode rebuilds the weights (slower), but prefill reconstruction can be fused by Inductor |
| `VLLM_HBAR_CODEBOOK_OP_MAX_BATCH` | `1` | Batch ceiling for the lookup kernel inside the op. Do not raise it — at batch > 1 the kernel re-reads the codebook for every row, and expand-then-GEMM wins |
| `VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM` | `0` | `1` fuses the codebook decode into the batch > 1 GEMM so the expanded bf16 weight never reaches HBM. Measured slower end-to-end than expand-then-GEMM on the 30% model (0.63× throughput after the dispatch fix; earlier 0.88× was measured with a dispatch defect), so it stays off; the tuned per-batch sweep is in `docs/hbar_codebook_decode_cost_model.md` §4. Requires identity block indices and no retained dense blocks — those shards fall back and log a warning |

Turning the op off buys back first-token latency and gives up decode
throughput. Measured on Qwen3.8-27B, one H20, TP=1, 512 in / 64 out:

| | custom op on | custom op off |
|---|---|---|
| TPOT, 30% model | 29.40 ms | 39.71 ms |
| TTFT, 30% model | 237.32 ms | 230.03 ms |
| TPOT, 20% model | 25.31 ms | 33.06 ms |
| TTFT, 20% model | 229.53 ms | 222.93 ms |

The TTFT cost is fixed rather than proportional: the expand kernel runs once
per prefill, so it is +163% on a 5-token prompt and +3.2% on a 512-token one
(30% model). Enable the op when decode dominates, disable it for short-prompt
interactive use.

`VLLM_HBAR_CODEBOOK_CUSTOM_OP` is not part of the `torch.compile` cache key. When
comparing the two, point `VLLM_CACHE_ROOT` at a separate directory per
configuration — otherwise the second run silently reuses the first one's graph.

The same applies to `VLLM_HBAR_CODEBOOK_FUSED_DECODE_GEMM`: it is read once at import and
is not part of the cache key either, so an A/B of that switch needs its own
`VLLM_CACHE_ROOT` per arm.

### GPU memory

Weights shrink, but the process total does not: vLLM fills
`--gpu-memory-utilization` with KV cache, so the saving is realised as a larger
KV cache instead of a smaller footprint. Qwen3.8-27B, one H20, 2048 context,
`--gpu-memory-utilization 0.85`:

| | 30% codebook | dense BF16 |
|---|---|---|
| Model weights | 37.55 GiB | 51.10 GiB |
| KV cache | 38.30 GiB | 25.52 GiB |
| KV cache capacity | 182,044 tokens | 121,287 tokens |
| Max concurrency @ 2048 ctx | 88.9× | 59.2× |
| Process total, idle / under load | 80.6 / 82.9 GiB | 80.8 / 83.1 GiB |

A lower `--gpu-memory-utilization` (or an explicit `--kv-cache-memory`) is the
only way to see the 13.55 GiB weight saving as a lower total.

## Execution stages

### Stage 1 — PyTorch reference path (default)

`HbarCodebookLinearMethod.apply()` reconstructs the full weight matrix from
codes + codebooks + scales using `torch.gather`, applies optional basis
transforms, then calls `F.linear`. This path is correct but memory-intensive
at large batch sizes.

### Stage 2 — Triton fused kernel

With the default custom op, batch 1 dispatches to
`hbar_codebook_triton.hbar_codebook_group_gemv()` and larger batches take
the expand-then-GEMM path (see above). With `VLLM_HBAR_CODEBOOK_CUSTOM_OP=0`, the older
`batch <= 16` rule dispatches to `hbar_codebook_gemv()`. The kernel fuses:

1. Codebook lookup (table 0 + table 1 per block)
2. Element-wise add of two entries
3. Dot product with the input slice
4. Output scale multiply

The input-side basis transform (DCT + Householder) is applied once per
fused projection group before dispatching per-shard kernels.

Stage 2 falls back silently to Stage 1 on any exception.

To force Stage 1 for debugging, set `layer._force_pt_path = True` on the
linear layers.

## Tools

`tools/hbar_codebook/` holds the conversion, debug and evaluation scripts.
Format-exploration experiments that produced a published negative result live
in `tools/hbar_codebook/research/` and are not part of the normal workflow.

| Script | Purpose |
|---|---|
| `convert_to_hf_safetensors.py` | Native, standalone/portable hbar HF, or final Trainer checkpoint → HF safetensors |
| `verify_conversion.py` | Reconstruct and compare every projection, source vs converted |
| `test_convert_qwen38.py` | Unit test for the original public 27B converter branch (synthetic source) |
| `test_convert_hbar_hf.py` | Standalone/portable/Trainer conversion, digests, MTP sidecar, fail-closed and atomic publication tests |
| `run_hbar_codebook.py` | Generate through `vllm.LLM` (installed package) |
| `run_hbar_codebook_local.py` | Generate with the repo sources loaded in-process |
| `serve_hbar_codebook.sh` / `serve_hbar_codebook_local.py` | Same, for `vllm serve` |
| `verify_inference_alignment.py` | Weights / kernel / logits alignment against a decoded dense model |
| `verify_triton_kernel.py` | Stage 2 (Triton) vs Stage 1 (PyTorch) equivalence, incl. DCT basis |
| `verify_v3_grouping.py` | Grouped-launch plan and shard bookkeeping |
| `verify_v3_kernel.py` | Grouped launch + split-K numerics |
| `verify_v3_real_layer.py` | Same on real weights of one projection |
| `verify_v3_fallback.py` | Each fast path degrades to reconstruction on exception |
| `benchmark_hbar_codebook.py` | TTFT / TPOT (differential) and throughput |
| `bench_mode_concurrency.py` | CUDA-graph vs eager at 1 and N concurrent requests |
| `profile_kernel_breakdown.py` | Per-kernel decode breakdown via `torch.profiler` |
| `profile_decode_launch.py` | Single decode launch under `ncu` |

## Benchmarking

```bash
python tools/hbar_codebook/benchmark_hbar_codebook.py \
  --model models/qwen3-0.6b-hbar-codebook-hf \
  --prompt "Tell me about the history of AI." \
  --max-tokens 64 \
  --stage both \
  --runs 5
```

## Debugging tips

**Unknown quantization method error**: Ensure `hbar_codebook` is in
`QuantizationMethods` in `vllm/model_executor/layers/quantization/__init__.py`.

**Shape mismatch on load**: Check that `quantization_config.layers` in
`config.json` matches the actual tensors. Re-run the converter with `--verbose`.

**NaN in output**: Usually caused by an identity basis being applied where a
DCT basis is expected. Check `basis_type` in the layer's `quantization_config`.

**Slow decode**: Confirm Stage 2 (Triton) is active by checking that
`_force_pt_path` is not set and that the decode batch is within the
lookup-kernel ceiling (`VLLM_HBAR_CODEBOOK_OP_MAX_BATCH`, default 1; `batch <= 16` only
when the custom op is disabled).

**Launch grouping and split-K**: at load time, fused layers group coded
sub-projections by `(K, num_coded_blocks, has_dense, num_dense_blocks)` and
launch once per group, writing each shard into its own columns of a
`[batch, total_out]` buffer; `o_proj` / `down_proj` use the same kernel as a
single-shard group. Block-dim split-K is enabled at batch 1 with
`SPLIT = clamp(num_coded_blocks // 400, 1, 8)` (powers of two), writing float32
partials that are reduced in a fixed order. Each half can be turned off for
A/B runs:

```bash
VLLM_HBAR_CODEBOOK_MERGED_LAUNCH=0 vllm serve models/qwen3-32b-hbar-codebook-hf \
  --quantization hbar_codebook --dtype bfloat16 --enforce-eager
VLLM_HBAR_CODEBOOK_SPLIT_K=0 vllm serve models/qwen3-32b-hbar-codebook-hf \
  --quantization hbar_codebook --dtype bfloat16 --enforce-eager
```

Reproduce the grouping and kernel checks:

```bash
python tools/hbar_codebook/verify_v3_grouping.py models/qwen3-32b-hbar-codebook-hf
python tools/hbar_codebook/verify_v3_kernel.py
python tools/hbar_codebook/verify_v3_real_layer.py models/qwen3-32b-hbar-codebook-hf 40 up_proj
python tools/hbar_codebook/verify_v3_fallback.py
```

Compare greedy token ids against a baseline without touching the installed
package (the script loads the repo modules in-process):

```bash
python tools/hbar_codebook/run_hbar_codebook_local.py \
  --model models/qwen3-32b-hbar-codebook-hf --gpu 0 --max-tokens 16 \
  --baseline 12095,13,576,6722,315,9856,374,19846,13,576,6722,315,15344,374,21718,13
```

The same loader backs `serve_hbar_codebook_local.py` for serving the repo
sources directly.
