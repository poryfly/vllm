# Native codebook — version history

This file records what each version of the `native_codebook` integration does
and how it performs against the dense BF16 baseline. **Every optimization
version must add an entry here**, including negative results.

See [`native_codebook.md`](native_codebook.md) for the format specification,
tooling usage and serving instructions.

## Entry template

```text
## vN — <short title>  (<commit>)
- Scope: what was added/changed
- Implementation: how it works
- Performance: table against the immediately preceding version and the dense
  BF16 baseline, same node and load. Do not repeat older versions' columns.
- Known gaps / negative results
```

## Benchmark protocol

All numbers below come from the same setup so entries stay comparable:

| Item | Value |
|---|---|
| GPU | 1 x NVIDIA H20 96 GB, `tensor_parallel_size=1`, one instance per model |
| Server args | `--dtype bfloat16 --enforce-eager --no-enable-prefix-caching --max-model-len 4096 --gpu-memory-utilization 0.85` |
| Client | `vllm bench serve --backend openai --dataset-name random --ignore-eos --num-warmups 2` |
| 0.6B load | c1: 32 prompts, 512 in / 128 out; c32: 256 prompts, concurrency 32 |
| 32B load | c1: 16 prompts, 512 in / 64 out; c16: 64 prompts, concurrency 16 |

---

## v1 — initial integration (commit `7e2917c`)

### Scope

First working version: a `native_codebook` quantization method that loads
Qwen3 additive-codebook checkpoints directly, plus the offline tooling needed
to produce those checkpoints.

Added:

- `vllm/model_executor/layers/quantization/native_codebook.py`
- `vllm/model_executor/layers/quantization/native_codebook_triton.py`
- three registration lines in `quantization/__init__.py`
- `tools/native_codebook/` — converter, conversion verifier, kernel
  equivalence check, benchmark and serving entry points
- `docs/contributing/model/native_codebook.md`

### How the codebook works

Weights are stored as 8-wide input blocks, each encoded as the **sum of two
codebook entries** (dual-table additive codebook):

```text
block weight  w[o, b, :] = book[b, 0, code0[o, b], :] + book[b, 1, code1[o, b], :]
output row             y[o] = scale[o] * sum_b  dot(w[o, b, :], x[b*8 : b*8+8])
```

Stacked across blocks this gives the stored tensors for a projection:

| Tensor | Shape | dtype | Meaning |
|---|---|---|---|
| `codes` | `[out, num_coded_blocks, 2]` | uint8 | one table index per table per block |
| `codebooks` | `[num_coded_blocks, 2, K, 8]` | bf16 | K entries per table (`K=128` or `256`) |
| `scales` | `[out]` | bf16 | per-output-row scale |
| `coded_block_indices` | `[num_coded_blocks]` | int32 | block position in the input |
| `dense_values` | `[out, num_dense*8]` | bf16 | retained dense blocks (mixed projections only) |
| `dense_block_indices` | `[num_dense]` | int32 | positions of those dense blocks |

Two structural variants are supported:

- **0.6B** — identity basis, every projection fully coded (`K=128` or `256`).
- **32B** — DCT-II followed by 64 Householder reflections applied to the
  activation; per-group reflection vectors `[64, in_features]` are stored once
  and shared by the projections of the group (`qkv`, `o`, `gate_up`, `down`).
  Some layers mix coded and dense blocks; late layers are fully dense.

Loading and dispatch:

- `NativeCodebookConfig` reads the per-layer/per-projection metadata written
  by the converter into `config.json`.
- `NativeCodebookLinearMethod.create_weights` registers per-sub-projection
  parameters inside fused layers (`qkv_proj`, `gate_up_proj`) as well as
  standalone ones (`o_proj`, `down_proj`).
- `get_checkpoint_weight_mapper()` routes checkpoint keys such as
  `self_attn.q_proj.codes` into the fused layer's `q_codes`.
- Two forward paths: a fused Triton GEMV (lookup + add + dot + scale) for
  decode-sized batches, and a PyTorch path that reconstructs the dense weight
  for prefill.

### Performance vs dense BF16 baseline

Compression (on-disk):

| Model | Dense BF16 | native_codebook | Ratio |
|---|---|---|---|
| Qwen3-0.6B | 1.5 GB | 0.675 GB | 2.22x |
| Qwen3-32B | 62 GB | 35 GB | 1.77x |

Qwen3-0.6B:

| Metric | Dense c1 | v1 c1 | Dense c32 | v1 c32 |
|---|---|---|---|---|
| Output throughput (tok/s) | 83.55 | 48.76 | 2398.72 | 685.42 |
| Mean TTFT (ms) | 29.84 | 71.21 | 92.63 | 223.16 |
| Mean TPOT (ms) | 11.83 | 20.11 | 12.67 | 45.28 |

Qwen3-32B:

| Metric | Dense c1 | v1 c1 | Dense c16 | v1 c16 |
|---|---|---|---|---|
| Output throughput (tok/s) | 34.49 | 1.75 | 187.74 | 13.40 |
| Mean TTFT (ms) | 261.06 | 6217.23 | 3188.25 | 17016.06 |
| Mean TPOT (ms) | 25.30 | 482.28 | 35.90 | 942.81 |

**Headline:** v1 buys memory but costs latency. It is 1.7-3.5x slower than
dense at 0.6B and about 19-26x slower at 32B.

### Known gaps

- Only `TP=1` is validated. `o_proj` / `down_proj` are row-parallel but the
  32B basis vectors act on the full input dimension, so `TP>1` is not correct
  as written.
- `--enforce-eager` is required in practice; CUDA graph capture with the
  custom kernel is unverified.
- Prefill rebuilds a full dense weight per projection, which dominates 32B
  TTFT.
- Correctness: outputs match the native reference implementations to BF16
  rounding; they are not bit-identical, and near-tied tokens can flip.

---

## v2 — compact Householder factor (in progress)

### Scope

Optimizes the 32B basis transform only. No change to the on-disk format, the
converter, or the 0.6B path.

### What was optimized

The activation-side basis is `Q = H(v0) ... H(v63) @ DCT`. v1 applied the 64
reflections as a Python loop of rank-one updates on every forward call, for
every fused group, in every layer.

v2 factors the chain once at load time:

```text
H(v0)...H(vR-1) = I - V^T T V        (T upper triangular, precomputed)

Q x = DCT(x) - ((DCT(x) V^T) T) V     -> three matmuls
```

- `_compact_factor()` builds `T` via a triangular solve.
- `process_weights_after_loading()` computes it once and registers
  `_basis_factor` as a buffer.
- The factor is threaded through `_apply_basis_q`, `_apply_basis_qt` and
  `apply_basis_q_batched`, so no forward call rebuilds it.

Numerical equivalence with the sequential form: max error about `1e-6`
(float32 rounding) for both `Q` and `Q^T`, at batch 1 / 16 / 512.

### Negative result reverted in this version

Routing prefill through the fused Triton kernel (raising the dispatch limit
from 16 to 4096) was measured and reverted. It is 16-18x slower than weight
reconstruction at batch 512, because each fed row re-reads its codebook
entries while the reconstruction cost is amortised over the whole prompt.

Measured at batch 512 on realistic 32B shapes:

| Projection | Fused kernel | Reconstruct + GEMM |
|---|---|---|
| q_proj | 23.6 ms | 1.45 ms |
| gate_proj | 118.1 ms | 6.84 ms |
| down_proj | 123.8 ms | 6.92 ms |

End-to-end this made TTFT worse (32B c1: 6217 -> 18140 ms; 0.6B c1:
71 -> 410 ms), so `_MAX_TRITON_BATCH` stays at 16.

### Performance

Qwen3-0.6B (unchanged as expected — identity basis, no Householder step):

| Metric | Dense c1 | v1 c1 | v2 c1 | Dense c32 | v1 c32 | v2 c32 |
|---|---|---|---|---|---|---|
| Output throughput (tok/s) | 83.55 | 48.76 | 48.8 | 2398.72 | 685.42 | 704.2 |
| Mean TTFT (ms) | 29.84 | 71.21 | 70.2 | 92.63 | 223.16 | 220.8 |
| Mean TPOT (ms) | 11.83 | 20.11 | 20.09 | 12.67 | 45.28 | 44.04 |

Qwen3-32B:

| Metric | Dense c1 | v1 c1 | v2 c1 | Dense c16 | v1 c16 | v2 c16 |
|---|---|---|---|---|---|---|
| Output throughput (tok/s) | 34.49 | 1.75 | **8.05** | 187.74 | 13.40 | **23.82** |
| Mean TTFT (ms) | 261.06 | 6217.23 | **1626.79** | 3188.25 | 17016.06 | **6991.70** |
| Mean TPOT (ms) | 25.30 | 482.28 | **100.34** | 35.90 | 942.81 | **571.24** |
| Mean E2E (ms) | 1855.02 | 36600.73 | **7948.08** | 5450.14 | 76413.21 | **42979.71** |
| Total duration (s) | 29.69 | 585.62 | **127.17** | 21.82 | 305.66 | **171.92** |

v2 vs v1 at 32B: throughput 4.6x (c1) / 1.8x (c16), TPOT 4.8x / 1.65x faster,
TTFT 3.8x / 2.4x faster. TTFT improves as well because the prefill
reconstruction path also uses `Q^T`, which now shares the factored form.

Output tokens are unchanged from v1 and still match the native reference.

Remaining gap to dense: 32B decode is about 4x slower (100.3 vs 25.3 ms TPOT)
and throughput about 0.23x; 0.6B is unaffected by this version.

### Known gaps

Same as v1, plus:

- The fused Triton kernel remains decode-only; prefill still reconstructs the
  dense weight, which is the dominant 32B TTFT cost.
- Decode is still roughly 4x slower than dense at 32B; the remaining cost is
  about 200 kernel launches per token, which `--enforce-eager` prevents
  batching via CUDA graphs.

---

## v3 — grouped launch and block-dim split-K (uncommitted, follows v2)

### Scope

Two structural changes aimed at 32B decode, plus wiring the standalone
projections into the same kernel. On-disk format, the converter and the 0.6B
identity-basis path are unchanged.

- Fused layers (`qkv_proj`, `gate_up_proj`) launch once per signature group and
  write straight into one `[batch, total_out]` buffer; `torch.cat` is gone.
- Coded projections split the block dimension at batch 1 and reduce with a
  deterministic two-step scheme.
- `o_proj` / `down_proj` run through the same kernel as a single-shard group.

### Implementation

- `process_weights_after_loading` groups coded sub-projections by
  `(K, num_coded_blocks, has_dense, num_dense_blocks)`, concatenates
  `codes` / `codebooks` / `scales` per group, then rebinds each shard's
  parameters to views of the group tensors, so no second copy stays resident.
  Row offsets, block bases and output column starts are small int32 arrays.
- Column ranges come from the prefix sum of `output_partition_sizes`. Dense
  sub-projections write their own columns through cuBLAS (`torch.mm` at batch
  1), so the fused output needs no concatenation copy. Shards with equal
  signatures but non-adjacent columns (the `q`/`v` K=256 pattern) stay in one
  launch because each shard carries its own column start.
- Kernel grid is `(total_rows, batch, SPLIT)` with `NUM_SHARDS` and `SPLIT` as
  constexpr; shard lookup is a compile-time-unrolled offset scan. With
  `SPLIT = 1` the kernel applies `scales` and stores bf16 directly. With
  `SPLIT > 1` each segment writes unscaled float32 partials into a
  `[SPLIT, batch, total_rows]` scratch, and a reduction kernel sums them in a
  fixed segment order, then applies `scales`, adds bias and stores bf16.
- `SPLIT = clamp(num_coded_blocks // 400, 1, 8)`, rounded down to a power of
  two (`SPLIT ∈ {1, 2, 4, 8}`); forced to 1 when `batch > 1` so the grid does
  not grow by batch × SPLIT.
- Retained dense blocks are counted exactly once: in the store step when
  `SPLIT = 1`, otherwise only in the reduction kernel.
- Either optimization can be switched off for A/B runs with
  `VLLM_NC_MERGED_LAUNCH=0` / `VLLM_NC_SPLIT_K=0`.

### Correctness

- Kernel vs reconstruction: worst case 0.500 bf16 units across `K=128/256`,
  with and without retained dense blocks, `SPLIT` 1 and 8, merged groups and
  batch 1 / 16. `SPLIT=1` is bitwise identical to the previous
  per-projection kernel; `SPLIT=8` reproduces bitwise across repeated runs.
- 32B 16-step greedy generation matches v2 element by element: 16 of 16 token
  ids identical for `The capital of France is`.
- An injected failure on each new path emits one warning and falls back to
  the reconstruction path with bitwise-identical output.

### Performance

Qwen3-0.6B:

| Metric | Dense c1 | v2 c1 | v3 c1 | Dense c32 | v2 c32 | v3 c32 |
|---|---|---|---|---|---|---|
| Output throughput (tok/s) | 83.55 | 48.8 | **57.50** | 2398.72 | 704.2 | 703.51 |
| Mean TTFT (ms) | 29.84 | 70.2 | **66.93** | 92.63 | 220.8 | 221.16 |
| Mean TPOT (ms) | 11.83 | 20.09 | **17.00** | 12.67 | 44.04 | 44.09 |

Qwen3-32B:

| Metric | Dense c1 | v2 c1 | v3 c1 | Dense c16 | v2 c16 | v3 c16 |
|---|---|---|---|---|---|---|
| Output throughput (tok/s) | 34.49 | 8.05 | 7.95 | 187.74 | 23.82 | 23.25 |
| Mean TTFT (ms) | 261.06 | 1626.79 | 1629.27 | 3188.25 | 6991.70 | 7014.89 |
| Mean TPOT (ms) | 25.30 | 100.34 | 101.91 | 35.90 | 571.24 | 587.86 |

### Negative results

- The 32B decode target from the proposal (40–55 ms/token) was not reached.
  c1 TPOT is flat (100.34 → 101.91 ms) and c16 is about 3% worse
  (571.24 → 587.86 ms). Removing `torch.cat`, merging launches and adding
  split-K did not translate into 32B decode gains at these shapes; whichever
  cost dominates 32B decode was not launch-side.
- Split-K is batch-1 only, so the c16 / c32 columns exercise the grouped
  launch path alone. Their flat result isolates that path: grouping alone buys
  nothing at 32B either.
- The one clear gain is 0.6B c1: TPOT 20.09 → 17.00 ms (about 15%), throughput
  48.8 → 57.50 tok/s. 0.6B c32 is unchanged within noise.
- Kept rather than reverted because the group plan is the prerequisite for
  deferred items (row blocking, persistent grids) and the correctness gates
  hold. Reverting is one env var away for either half.

### Known gaps

Same as v2, plus:

- Grouped launches add one reduction launch per split group at batch 1; at
  these shapes that launch cost is not recovered.
- The scratch buffer is allocated per forward call (up to about 26 MB); it is
  not reused across tokens.
