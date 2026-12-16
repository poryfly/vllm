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
`qwen38` for Qwen3.8-27B). The 32B conversion streams one layer at a time to
avoid OOM.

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
| `convert_to_hf_safetensors.py` | Native checkpoint → HF safetensors (0.6B / 32B / 27B) |
| `verify_conversion.py` | Reconstruct and compare every projection, source vs converted |
| `test_convert_qwen38.py` | Unit test for the 27B converter branch (synthetic source) |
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
