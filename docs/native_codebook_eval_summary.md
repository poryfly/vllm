# native_codebook（30%）评测数据与结论汇总（2026-12-09/10）

> 本文是本评测轮次的**单一汇总视图**：所有数字均为实测（GPU 4 独占、
> 3 轮中位数、轮间波动 ≤0.3%；**§4 突发实验例外——每档 1 轮，见该节声明**），
> 除非另行标注（推导/推断）。
> 方法与机制细节见 `native_codebook_perf_methodology.md`（测量纪律）与
> `native_codebook_decode_cost_model.md`（成本模型与证伪记录）。
> 原始数据：`.scratch/nc_serving_20261209/`（12 臂 JSON + 探针 JSON）。
>
> **口径声明（2026-12-10 补）**：本文两套延迟量不可互换——
> §3.2 的 T1/batch_TPOT 是**批级 wall**（整个 `llm.generate` 调用摊销到
> 每 token），§4 的 TTFT/TPOT 是**在线每请求统计**（server + bench serve）。
> 名称已按此区分；横向比较必须注明属于哪一套。每份结果 JSON 均带
> manifest（`experiment_manifest.py check` 可校验）。

## 0. 一句话结论

**高并发下 native 与 dense 吞吐基本对齐（TPS 0.93×）且在突发饱和时排队更短
（TTFT 低 1.8–3.5×、抢占 −24%）；代价是 decode 每步固定慢 ~24 ms
（batch 无关的 expand 成本），低并发（batch 1–8）TPS 只有 0.61–0.62×，
中间态（batch 16–64）从 0.72 回升到 0.87。所有不改格式的提速手段
（共享码字、系数域 LUT、stream 重叠、Triton 融合）已被调优对照逐一证伪。**

## 1. 评测范围与可信度

| 项 | 值 |
|---|---|
| 硬件 | NVIDIA H20 96GB ×1（GPU 4，计时全程独占，前后 0 MiB/0%） |
| 模型 | dense Qwen3.8-27B vs native_codebook 30%（qwen38-27b-nc03-hf） |
| 负载 | 100 prompts × 512 in / 64 out（同种子 RandomDataset） |
| 配置 | bf16、TP=1、CUDA graph 开、prefix caching 关、独立 cache root |
| 统计 | 3 轮中位数；逐迭代 CUDA event + 调度器实测 batch 直方图；**§4 突发实验为每档 1 轮单次观察** |
| 源码 | native 两模块 SHA-256 与仓库 HEAD 核对一致；每臂结果 JSON 带 manifest |

## 2. 显存与容量（实测）

| | dense | native |
|---|---:|---:|
| checkpoint 权重（磁盘 safetensors） | 51.769 GiB | **38.131 GiB（−13.638，−26.4%）** |
| KV cache（0.85 util，mns500 臂日志） | 24.53 GiB（483 块） | **37.58 GiB（740 块）** |
| KV 容量（同上） | 164,864 token | **252,586 token（+53.2%）** |
| 并发上限 @2048 ctx（同上） | 80.50x | **123.33x（+53.1%）** |

> 勘误（2026-12-10）：本表此前的 KV 数值（25.52 GiB / 121,287 / 59.2x 与
> 38.30 GiB / 182,044 / 88.9x）取自 **12-07 的旧 vLLM 构建**（
> `.scratch/serve_dense.log` / `.scratch/serve_nc30.log`，模型路径
> `/data3/...`），与本汇总声称的 12-09 数据源不符。12-09 当前构建的
> serving-matrix（mns500 臂）实测为上表数值；bursty server
> （`nc_bursty_20261209/server_*.log`）为 dense 173,738 tok / 84.83x、
> native 261,802 tok / 127.83x（同一构建，准入数差异来自 server 配置与
> 启动时的显存碎片）。口径均以 vLLM 日志 `kv_cache_utils` / `gpu_worker`
> 行为准（native mns500：`Available KV cache memory: 40.15 GiB`、
> `740 KV cache blocks (37.58 GiB)`、`252,586 tokens … 123.33x`）。

## 3. 全并发曲线（实测，无排队、无抢占）

### 3.1 逐迭代 decode forward（CUDA event ms/iteration）

| decode batch | dense | native | 比值 | native 超出 |
|---:|---:|---:|---:|---:|
| 1 | 16.15 | 28.37 | 1.76× | +12.2 ms |
| 8 | 18.18 | 42.87 | **2.36×（峰值）** | +24.7 ms |
| 16 | 19.34 | 43.33 | 2.24× | +24.0 ms |
| 32 | 22.99 | 46.80 | 2.04× | +23.8 ms |
| 64（两波 64+36） | 32.24 | 57.78 | 1.79× | +25.5 ms |
| ~100 | 59.50 | 83.66 | 1.41× | +24.2 ms |

机制：native 每步固定超出 ~24 ms（batch 无关的 expand ~21 ms + GEMM 差），
dense GEMM 随 batch 增长 → 惩罚占比在 batch=8 最大（2.36×），随后被摊薄。
decode batch 为调度器实测直方图：mns8 `{8:756,4:63}`、mns16 `{16:378,4:63}`、
mns32 `{32:189,4:63}`、mns64 `{64:61,36:62}`、mns500 `{100:60,68:1,37:1,5:1}`——
全程无排队、无 preempted 计数（尾波是 100÷档位 的整除余数）。

### 3.2 端到端（100 prompts，3 轮中位数；批级 wall 口径）

T1/wall/batch_TPOT 均为**批级 wall**：T1 是整批首 token `generate` 调用的
墙钟（所有请求一起 prefill），不是每请求在线 TTFT。

| 档位 | output tok/s dense | native | **TPS 比** | wall 比 | T1 比（批级） |
|---|---:|---:|---:|---:|---:|
| mns=1（8 prompts） | 50.3 | 30.8 | **0.61** | 1.63× | 1.16× |
| mns=8 | 185.4 | 115.5 | **0.62** | 1.61× | 1.01× |
| mns=16 | 232.4 | 166.2 | **0.72** | 1.40× | 1.00× |
| mns=32 | 264.4 | 208.9 | **0.79** | 1.27× | 1.00× |
| mns=64 | 285.1 | 248.2 | **0.87** | 1.15× | 1.01× |
| mns=500 | 287.2 | 266.4 | **0.93** | 1.08× | 1.01× |

**中间态（batch 16–64）即 TPS 比值从 0.72 回升到 0.87 的过渡带**；
prefill 两臂全程平价（1.00–1.01×），差距全部在 decode。

## 4. 突发接纳实验（实测，vllm serve + bench serve）

协议：1536 in / 512 out（≈2048 KV token/请求；bursty server 准入
dense 84.8x / native 127.8x，见 §2 勘误），泊松到达 R∈{1,2,3,4,6}，
N=240，同种子。数据 `.scratch/nc_bursty_20261209/`。
**每个到达率档位只有 1 轮运行**（r1–r6 是不同的 rate，不是重复轮次），
下列数值均为**单次观察值，未测轮间离散度**；方法学上只够做方向判断，
不足以支撑统计显著性结论（方法论文档 D1：未重复结果只标注观察值）。

| 到达率 | TTFT 中位 dense | TTFT 中位 native | 抢占累计 dense | 抢占累计 native | 每档新增 d/n | TPOT 均值 d→n |
|---|---:|---:|---:|---:|---:|---:|
| R=1（轻载） | **0.98 s** | 1.30 s | 0 | 0 | 0 / 0 | 68.7 → 159.8 ms |
| R=2 | 53.5 s | **15.1 s（3.5×优）** | 38 | 29 | 38 / 29 | 150.7 → 225.7 |
| R=3 | 71.4 s | **31.4 s（2.3×优）** | 72 | 55 | 34 / 26 | 147.3 → 223.5 |
| R=4 | 81.2 s | **41.1 s（2.0×优）** | 106 | 81 | 34 / 26 | 146.4 → 222.4 |
| R=6 | 90.6 s | **50.2 s（1.8×优）** | 140 | **107（−24%）** | 34 / 26 | 144.7 → 220.9 |

> 口径勘误（2026-12-10）：`vllm:num_preemptions_total` 是**累计计数器**，
> 表中"抢占"列此前直接抄了累计值、被读作每档新增。上表已拆为"累计"与
> "每档新增"两列：真实每档新增为 dense 0/38/34/34/34、native 0/29/26/26/26
> （新增来自相邻档位 metrics 快照差分，同一 server 内累计）。
> §4 结论（native 抢占累计少 24%、饱和区 TTFT 低 1.8–3.5×）数值不变。

- **饱和区（R≥2）：native 的 TTFT 中位低 1.8–3.5×、抢占累计少 24%**——
  +53% KV 兑现为更短排队、更迟抢占。这是突发接纳型场景的直接收益。
- **轻载（R=1）：dense 全胜**——KV 余量只在排队存在时兑现。
- **decode 速度不打折**：TPOT native 恒慢 ~1.52×，两臂吞吐都封顶 ~1 req/s
  （dense 高约 5%）。收益在准入与尾延迟维度，不在 decode 速度维度。
- **TTFT/TPOT 的 p99 均为客户端每请求分位数**（bench serve 按请求统计），
  与 §3.2 的批级 T1/batch_TPOT（整个 generate 调用摊销）不是同一个量，
  不得混用；mean/median/std/p99 的定义见各 bench JSON 字段。

## 5. 已证伪的方向（调优对照，实测）

| 方向 | 结果 | 证据 |
|---|---|---|
| 共享码字/共享码表 | **封档**：cluster 分组每组仅 2 行时 frob 误差仍 ~71%（gate/down 一致） | `sharedcw_gate/down.log` |
| 系数域 LUT（batch=1） | **证伪**：数值等价（≤0.3 ULP）但全面 1.39× 慢；8 B/pair 不兑现（sector/延迟结构与 group kernel 相同，其向量化 tile 读反而更优） | §3A.6 + `probe_lut_gemv.json` |
| expand-GEMM stream 重叠 | **证伪**：双缓冲双 stream 逐位正确但 1.06–1.24× 变慢（SM/L2 争用超过带宽空闲） | §3A.4 + `probe_expand_overlap.json` |
| Triton 融合 decode GEMM | **证伪**：tuned sweep 最好 0.91×（batch 8），64/100 分别 1.51×/1.81× 慢；逻辑 gather 随 `ceil(batch/BM)` 增长 | §4 + `fused_batch_sweep.json` |
| bw16 拼接重组 | **精度不达标**（42–70% 误差）；从头重量化未测 | 历史记录 |
| expand 调参 | 已在闭式地板（18–19 ps/pair，L2 延迟受限）。**2026-12-10 修正版 probe 复测**：shipped expand 20.5 ps/pair（同一合成几何、两轮一致 0.04%）；旧 probe 的 store-only 模式有 ~170 MiB 越界写、其"地板"分解数据作废，总时间口径不受影响 | `probe_expand_floor.py`（修正版）+ 历史记录 |

**P0（已落地，保留）**：`torch.mm(..., out=...)` 原地写回，mns=500 端到端
−2.9%（24.69 → 23.97 s），prefill 侧 copy 桶 649.8 → 10.7 ms。

## 6. 结论

1. **decode 惩罚是结构性的**：batch≥2 每步 +24 ms（batch 无关的 expand），
   batch=1 每步 +12 ms（GEMV 查表）；GEMV 已达 4.16 TB/s（L2 命中、超 DRAM
   峰值），expand 在闭式地板，两条 kernel 路径均无调参余量。
2. **TPS 曲线单调回升**：0.61（b1）→ 0.62（b8）→ 0.72（b16）→ 0.79（b32）
   → 0.87（b64）→ 0.93（b~100）。中间态是从"大幅落后"到"基本对齐"的过渡。
3. **KV 容量是这个格式当前最直接的收益**：+53% KV 在突发饱和时兑现为
   TTFT 低 1.8–3.5×、抢占 −24%；轻载无效、稳态吞吐略输 5%。
4. **剩余未决方向**（全部带闸门）：选择性常驻展开（ms/GiB 曲线未测，
   且与 KV 余量同预算竞争）、格式变化（bw16 从头重量化 / 块级剪枝，
   需过 PPL 闸门）。batch=1 的提速手段在当前格式下已无候选。

## 7. 复现

```bash
# 全曲线（GPU 4，每臂独立进程）
python tools/native_codebook/research/benchmark_native_codebook_serving.py \
  --arm native --gpu 4 --model MODELS/qwen38-27b-nc03-hf \
  --source-dir vllm/model_executor/layers/quantization \
  --prompts 100 --max-num-seqs {1,8,16,32,64,500} --runs 3 --json-out out.json
python tools/native_codebook/research/analyze_serving_matrix.py OUT_DIR

# 突发接纳（两臂同一 GPU 顺序，每档多轮交替）：run_bursty_ab.py 驱动
#   server 启动/停止、每轮交替 arm 顺序、metrics 前后差分（队列直方图
#   delta、每档新增抢占）、server start time 与 manifest 全部落盘。
python tools/native_codebook/research/run_bursty_ab.py \
  --gpu 4 --rounds 3 --rates 1.0 2.0 3.0 4.0 6.0 --prompts 240 \
  --input-len 1536 --output-len 512 \
  --dense-model .../Qwen3.8-27B --native-model .../qwen38-27b-nc03-hf \
  --source-dir vllm/model_executor/layers/quantization \
  --out-dir OUT_DIR
# §4 的 2026-12-09 数据是旧协议（每档 1 轮、无差分），由本 harness 取代。

# 结果 JSON 一律带 manifest；离线校验（缺字段即失败）：
python tools/native_codebook/research/experiment_manifest.py check OUT/*.json

# 探针（证伪记录）
probe_expand_gemm_overlap.py    # stream 重叠（§3A.4）
probe_lut_gemv.py               # 系数域 LUT（§3A.6）
probe_fused_batch_sweep.py      # Triton 融合 sweep（§4）
shared_codeword.py              # 共享码字误差扫描
probe_expand_floor.py           # expand 地板（2026-12-10 修正版：
                                 #   输出边界断言 + NaN sentinel 覆盖 +
                                 #   重复计时检查；旧版 store-only 模式有
                                 #   ~170 MiB 越界写，结果已作废重测）
```
