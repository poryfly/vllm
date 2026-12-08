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

## Warning

**`gen_probe_model.py` and `gen_group_shared.py` produce numerically wrong
weights on purpose** — they only preserve the decode access pattern. Never quote
their accuracy, never serve them for anything but a timing experiment.
