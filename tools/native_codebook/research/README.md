# Format-exploration scripts (archived)

These scripts back the format experiments recorded in the evaluation reports
(`docs/native_codebook_27b_30pct_eval.md`, `docs/native_codebook_vs_vptq.md`,
`docs/native_codebook_27b_limit_probe.md`). They are kept so those conclusions
stay reproducible; they are **not** part of the day-to-day conversion / debug /
evaluation workflow, which lives one level up.

| Script | Purpose | Outcome it backs |
|---|---|---|
| `format_feasibility.py` | Analytic screen for a (T, K, bw) variant before generating it | L2 / table-size / cache-line limits |
| `microbench_block_width.py` | Standalone Triton kernel measuring codeword gather at bw 8 vs 16 | Block-width lever is real but only worth the byte term |
| `probe_memory_bw.py` | DRAM vs L2 read-bandwidth ceiling probe | Cost-law bandwidth figure (3.46 TB/s effective) |
| `requantize_block_width.py` | Offline bw8→bw16 requantization by concatenating tables + K-means | bw16 speed target met, accuracy does not (42–70 % error) |
| `shared_codeword.py` | Grouped shared-codebook requantization ("方案 A") | Reusing the existing codebooks cannot share codewords (~103 % error) |
| `gen_probe_model.py` | Probe model with `--K` and `--bw` knobs | Table-size and block-width sweeps |
| `gen_group_shared.py` | Group-broadcast probe model | Broadcast gather pattern, speed only |
| `probe_decode_ceiling.py` | Is the decode gather at a hard ceiling, and which one? | Cost law: 14.47 ps/pair real vs 13.83 emulated; knobs flat within 1.04× |
| `probe_expand_tuning.py` | 75-point knob sweep on `_nc_expand_kernel` | Expand is already at its closed-form floor (18.17 vs 18.0 ps/pair) |
| `probe_traffic_attribution.py` | Prefill/decode split, decode batch, per-kernel buckets | Decode batch = 100, so the lookup path never runs in the benchmark |
| `probe_fused_tile_gemm.py` | Tile-level `tl.dot` vs cuBLAS on whole-layer shapes | Triton reaches 0.69–0.82 of cuBLAS (the fused-decode gate) |
| `probe_fused_decode_tune.py` | Tile/warp/stage sweep of the fused decode GEMM vs expand | Fused is 1.42× slower than expand+F.linear; it is compute-bound |
| `run_fused_decode_ab.py` | Two-arm end-to-end A/B in separate processes and cache roots | Fused decode GEMM: 0.626× throughput (rejected) |
| `verify_fused_decode_gemm.py` | Fused kernel vs `expand + F.linear`, with a corruption sensitivity check | Correctness of the fused tile decode |
| `verify_fused_decode_shards.py` | Multi-shard column coverage with a NaN sentinel | No unwritten or overwritten output ranges |
| `verify_fused_decode_guard.py` | Non-identity indices must not take the fused path | The dispatch guard is necessary (shuffled rel 5.70) |
| `verify_fused_decode_dispatch.py` | Which path the switch picks, per case | Switch, per-shard identity, dense and fallback accounting |

## Warning

**`gen_probe_model.py` and `gen_group_shared.py` produce numerically wrong
weights on purpose** — they only preserve the decode access pattern. Never quote
their accuracy, never serve them for anything but a timing experiment.
