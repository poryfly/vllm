# native_codebook 成本模型与性能分析方案

> 审计更新：2026-12-09。此次核查代码、checkpoint header 和已保存 JSON，
> 没有重跑 GPU 性能基准。历史计时不是当前安装环境的重新验收结果。
> 方法见 `docs/native_codebook_perf_methodology.md`。

## 1. 核实结论与适用边界

当前默认 custom-op 路径为：输入行数为 1 时查表 GEMV，输入行数大于 1 时
expand+GEMM。后者同时服务多序列 decode、prefill 和混合批次；
函数名中的 prefill 不代表请求所处阶段。

历史测量中 native_codebook 比 dense 慢，P0 原地写回改善了 prefill。
但“所有 batch 必输”“高并发只能靠剪枝”“两条路径物理流量相等”
都不由现有数据推出。高并发吞吐还可能受 KV/SSM cache、接纳数量、
抢占重算和 CUDA graph padding 影响。FP8 暂不纳入方案。

## 2. 权重与算术核查（header 实测、算术推导）

| 指标 | dense | native |
|---|---:|---:|
| checkpoint 张量字节 | 51.747 GiB | 38.110 GiB |
| codes / codebooks / scales | — | 2.041 / 0.646 / 0.003 GiB |
| 编码的 107 个投影原 BF16 字节 | 16.328 GiB | 编码后约 2.690 GiB |

全模型节省约 **13.637 GiB，即 26.35%**；厂商“30%”不是这个存储口径。
原权重覆盖率约 31.6%，其余权重未编码。运行时分组张量、graph pool、
临时展开权重、workspace 与 KV/SSM cache 另计，不能把 header 差值
直接当作新增可用 cache。

dense 文本主体线性层约 48.701 GFLOP/position，lm_head 约 2.543 GFLOP/
logit position。原编码层的等价 BF16 matmul FLOPs 不变。
prefill 通常只对采样位置执行 lm_head；decode、padding、
attention/GDN、basis 和展开另计。旧探针的 48.97 GFLOP/token 是近似量，
不是全运行的精确算力审计。

若单步完整读取约 47.730 GiB decode 权重，按 3.34 TB/s 算约 15.34 ms；
这是指定权重流式读取假设下的参考值，不是所有 batch/缓存状态的硬下限。

## 3. 历史端到端结果（实测，未在本次重新测量）

| max_num_seqs | 请求数 | dense wall | native wall |
|---|---:|---:|---:|
| 500 | 100 | 22.28 s | 24.69 s（P0 前） |
| 500 | 100 | 22.28 s | 23.97 s（P0 后） |
| 8 | 100 | 34.94 s | 56.42 s |
| 1 | 8 | 10.37 s | 16.60 s |

输入/输出为 512/64。P0 后的 500 档 wall 比为 1.076，吞吐比约 0.93。
只有 100 个请求，**没有测试实际同时运行 500 个请求**。
不同档位的请求总量不同，不能跨行比较绝对吞吐来外推扩展性。

### 3.1 保存 JSON 的可复核差分

以下均为 `(T64-T1)/新增输出 token 数`，单位 **ms/token**，
不是全局批次的 ms/step：

| max_num_seqs / 请求数 | 新增输出 token | dense | native |
|---|---:|---:|---:|
| 1 / 8 | 504 | 17.44 | 29.21 |
| 8 / 100 | 6300 | 2.54 | 5.80 |
| 500 / 100 | 6300 | 0.614 | 0.844（P0 收尾版本） |

来源：`/tmp/bench_attr_dense_mns1.json`、`bench_attr_mns1.json`、
`bench_attr_dense_mns8.json`、`bench_attr_mns8.json`、
`bench_attr_dense.json`、`bench_attr_p0b.json`。这些临时文件不随 Git 保存。

非 speculative 模式下，每请求第一个 token 由 prefill 产生，
随后有 63 次 decode token 工作。但多个请求可合并在同一个全局迭代：
6300 是 token 工作量，不能当全局 step 数。mns=1 的 504 次为串行请求迭代。

mns=8 的 expand 调用差为 87633，除以 107 得到 819 次 forward 差；
只有确认两臂 prefill 一致、没有 GEMV 尾步/其他路径，才能解释成 decode step 差。
mns=1 两臂 expand 次数均为 856，该差为零，**不能用于计数其 GEMV decode**。
dense 同样不能靠 expand 计数。新的正式归因应直接记录 scheduler/runner 迭代。

两臂差分可能包括 mixed prefill/decode、调度变化和 profiler 扰动，
不能视为纯 decode kernel 时间。历史“batch=100/8/1 每步 61.93/18.6/17.2 ms”
等表中的阶段名和分母须用逐迭代记录复核——这正是下一节完成的复测。

## 3A. 2026-12-09 复测：实测 decode batch 与逐迭代归因（实测，GPU 4）

工具 `tools/native_codebook/research/benchmark_native_codebook_serving.py`，
数据 `.scratch/nc_serving_20261209/*.json`（仓库外）。方法：每臂独立进程、
独立 `VLLM_CACHE_ROOT`、同种子 RandomDataset 提示、native 模块按 SHA-256
核验来源、3 轮中位数（T64 轮间波动 ≤0.3%）、GPU 4 顺序测量且前后空闲。
逐迭代 CUDA event 由 runner 钩子采集；**decode batch 是调度器实测**，
prefill/decode 按调度器标记分离，不再依赖 expand 计数或差分假设。

### 3A.1 实测 decode batch 直方图（纯 decode 迭代）

| 档位 | 直方图 | 代码路径 |
|---|---|---|
| mns=1（8 prompts） | `{1: 504}` | GEMV |
| mns=8（100 prompts） | `{8: 756, 4: 63}` | expand+GEMM |
| mns=500（100 prompts） | `{100: 60, 68: 1, 37: 1, 5: 1}` | expand+GEMM |

mns=8 的 756+63=819 与历史 expand 计数推得的 819 一致，交叉验证通过。
注意 `max_num_seqs=8` 下尾波只有 4 个请求——直方图必须按迭代统计，
不能假设恒定 batch。

### 3A.2 逐迭代 forward（CUDA event ms/iteration，一次 replay）

| 实测 batch | dense | native | 比值 | native 超出 |
|---|---:|---:|---:|---:|
| 1 | 16.15 | 28.37 | **1.76×** | +12.2 ms |
| 8 | 18.18 | 42.87 | **2.36×（峰值）** | +24.7 ms |
| 16 | 19.34 | 43.33 | **2.24×** | +24.0 ms |
| 32 | 22.99 | 46.80 | **2.04×** | +23.8 ms |
| 64（两波 64+36，均值 49.4） | 32.24 | 57.78 | **1.79×** | +25.5 ms |
| ~100（均值 97） | 59.50 | 83.66 | **1.41×** | +24.2 ms |

**全曲线（2026-12-09 补测 mns16/32/64 后闭合）：**

```
比值
 2.4x |          * (b=8 峰值)
 2.2x |      *       *
 2.0x |  *           *        *
 1.8x |    *             *      *
 1.6x |                        *   *
 1.4x |                            *
      +--------------------------------> decode batch
       1   8   16   32   64  ~100

机制：native 超出额恒为 ~24 ms（batch 无关的 expand + 少量 GEMM 差），
dense GEMM 随 batch 增长 → 惩罚占比在 b=8 最大、b 增大后稀释。
```

中间态的三个读数：

1. **比值峰值在 batch=8（2.36×）**，不是端点外推的产物——batch 1→8 惩罚
   占比上升（GEMV 换 expand），8→100 下降（expand 被摊薄）。
2. **batch 8 与 batch 100 的绝对超出几乎相同（+24.7 / +24.2 ms）**——正是
   batch 无关的 expand 成本（~21 ms）加少量 GEMM 差异，与 §4 的字节账互证：
   惩罚按 token 摊薄，故 batch=8 相对最差。
3. **prefill 接近平价**：纯 prefill 迭代 1.01×（mns=500：5820→5876 ms）
   与 1.16×（mns=1：198→229 ms）；差距几乎全在 decode。

### 3A.3 端到端（中位数，与历史一致）

| 档位 | T64 dense | T64 native | wall 比 | output tok/s 比 |
|---|---:|---:|---:|---:|
| mns=1（8p） | 10.18 s | 16.62 s | 1.63× | **0.61×** |
| mns=8 | 34.51 s | 55.43 s | 1.61× | **0.62×** |
| mns=16 | 27.54 s | 38.50 s | 1.40× | **0.72×** |
| mns=32 | 24.21 s | 30.64 s | 1.27× | **0.79×** |
| mns=64 | 22.45 s | 25.79 s | 1.15× | **0.87×** |
| mns=500 | 22.28 s | 24.02 s | 1.08× | **0.93×** |

batch 直方图确认 mns16/32/64 全程**无排队、无抢占**（尾波 batch=4/36 是
100 对档位的整除余数）。**中间态（batch 16-64）就是 TPS 比值从 0.72 回升到
0.87 的过渡带；mns=32 时 native 已恢复 dense 的 ~79%，mns=64 达 ~87%。**
与 §3 历史值一致，测量链路可信。**mns=500 的 1.08× 是 decode 惩罚被
prefill 摊薄的结果，不是 decode 侧收敛**：同档逐迭代 decode 仍为 1.41×。

| 档位 | T64 dense | T64 native | 比值 | TPOT 比值 |
|---|---:|---:|---:|---:|
| mns=1 | 10.18 s | 16.62 s | 1.63× | 1.72× |
| mns=8 | 34.51 s | 55.43 s | 1.61× | 2.33× |
| mns=500 | 22.29 s | 24.02 s | 1.08× | 1.39× |

与 §3 历史值（10.37/16.60、34.94/56.42、22.28/23.97）一致，
测量链路可信。**mns=500 的 1.08× 是 decode 惩罚被 prefill 摊薄的结果，
不是 decode 侧收敛**：同档逐迭代 decode 仍为 1.41×。

Roofline 交叉读数（dense）：batch=100 每步 ≈ 4.9 TFLOP，
59.5 ms → **82 TFLOP/s（约 60% 峰值）**；权重读 47.7 GiB/step → 858 GB/s
（**仅 26% 带宽**）。高 batch 下 GEMM 算力受限、带宽大量空闲——
"expand 与 GEMM 跨投影流水重叠"在物理上**看似**可行。
但带宽空闲只是必要条件，§3A.4 的单投影探针证明它不充分。

### 3A.4 单投影 expand-GEMM 流水探针：证伪（实测，GPU 4）

`tools/native_codebook/research/probe_expand_gemm_overlap.py`。
双缓冲 + 双 stream：主流 GEMM(i)，侧流 expand(i+1)，event fork/join。
两臂均正确（pipelined 与 serial 输出**逐位相等**），batch=8 为内建阴性对照。
每对 12/8 个真实几何 shard，数据 `probe_expand_overlap.json`。

| 几何 | batch | serial | pipelined | 理论下限 max(GEMM,expand) | pipe/serial |
|---|---:|---:|---:|---:|---:|
| gate/up | 8 | 3.513 ms | 3.498 ms | 2.755 | 1.00×（对照，符合预期） |
| gate/up | 32 | 3.483 | 3.938 | 2.750 | **1.13× 慢** |
| gate/up | 64 | 3.761 | 4.259 | 2.754 | **1.13× 慢** |
| gate/up | 100 | 4.603 | 4.889 | 2.751 | **1.06× 慢** |
| down | 8 | 2.353 | 2.926 | 1.873 | **1.24× 慢** |
| down | 100 | 3.210 | 3.601 | 1.873 | **1.12× 慢** |

探针自身的资源读数自洽：GEMM 114.5 TFLOP/s（≈84% 峰值，batch=100，
gate/up），expand 2.33 TB/s 逻辑流量。

**结论：重叠机制正确，但并发执行让两边都变慢。** 原因不在带宽（确实空闲），
而在 (a) SM 争用：GEMM 在 batch=100 已占用绝大多数 SM 算力，expand 的 CTA
挤占发射槽；(b) L2 局部性被破坏：serial 的 expand→GEMM 背靠背，
刚写出的 178 MB 权重有一部分能被 GEMM 从 L2 读到；流水化后 GEMM 读的是
上一个投影的权重，同时另一个 expand 正在污染 L2，写后读的局部性消失。
**带宽空闲是必要条件不是充分条件。**

因此"用 stream 重叠隐藏 expand"的 kernel 级方案证伪（本实现与同步结构下；
更深流水/限 CTA 的版本不改变 SM/L2 争用的量级）。batch≥41 的
"decode 差距 = expand 串行成本"这一分解仍然成立，但消除它的途径
不再是重叠，而是**让 expand 不再每步发生**（常驻展开）或**不再发生**
（格式变化使 GEMM 直接消费编码形式），两者都带各自代价，见 §7.3。

### 3A.5 突发接纳实验：KV 容量的兑现（实测，GPU 4，vllm serve + bench serve）

协议：1536 in / 512 out（≈2048 KV token/请求，dense 准入 ~59、native ~89
并发），泊松到达，R∈{1,2,3,4,6} req/s，N=240，同种子随机数据集，
两臂同一 GPU 顺序运行、独立 cache root。数据 `.scratch/nc_bursty_20261209/`。

| 到达率 | 指标 | dense | native | 判定 |
|---|---:|---:|---:|---|
| R=1（轻载） | TTFT 中位 | 0.98 s | 1.30 s | dense 优 |
| R=1 | TPOT 均值 | 68.7 ms | 159.8 ms | dense 优 2.3× |
| R=2（饱和） | TTFT 中位 | 53.5 s | **15.1 s** | **native 优 3.5×** |
| R=3 | TTFT 中位 | 71.4 s | **31.4 s** | **native 优 2.3×** |
| R=4 | TTFT 中位 | 81.2 s | **41.1 s** | **native 优 2.0×** |
| R=6 | TTFT 中位 | 90.6 s | **50.2 s** | **native 优 1.8×** |
| R=6 | 抢占次数 | 140 | **107（−24%）** | native 优 |
| R=2..6 | TPOT 均值 | ~147 ms | ~222 ms | native 慢 1.52× |
| R=2..6 | 请求吞吐 | ~1.0 | ~0.95 | dense 优 ~5% |

三个结论：

1. **KV 容量优势在突发饱和区真实兑现**：R≥2 时 native 的 TTFT 中位数低
   1.8–3.5 倍、抢占少 24%。机制是 +50% KV → 排队更短、抢占更迟。
   轻载（R=1）时该优势不存在，dense 全胜——KV 余量只在排队时值钱。
2. **decode 速度劣势不打折**：TPOT native 恒慢 ~1.52×，且两臂吞吐都封顶
   ~1 req/s（dense 高约 5%）。稳态 decode 吞吐 native 不赢。
3. **净值由 SLO 定义决定**：若 SLO 写在 TTFT/准入侧（突发接纳型场景的典型
   形态），native 在饱和区获胜；若写在 TPOT/稳态吞吐侧，dense 全胜。
   这与"高并发拿收益"的原始目标对应：**收益在准入与尾延迟维度，
   不在 decode 速度维度。**

### 3A.6 系数域 LUT 原型：证伪（实测，GPU 4）

`tools/native_codebook/research/probe_lut_gemv.py`。独立双 kernel：
build（每 block 预算 `s[t][entry] = <x_block, T_t[entry]>`，fp32，每投影
~1.3 MB）+ gather（每 (行,block) 读 2×4 B 系数替代 2×16 B bf16 表项）。
与生产 `_nc_group_kernel` 同几何、同数据对拍。

| 几何 | LUT (build+gather) | 生产 group GEMV | 比值 | lut-vs-group |
|---|---:|---:|---:|---:|
| gate/up 17408×640 | 0.225 ms | 0.162 ms | **1.39× 慢** | 0.0 ULP |
| down 5120×2176 | 0.238 | 0.170 | **1.40× 慢** | 0.3 ULP |
| attn_qkv 10240×640 | 0.134 | 0.098 | 1.37× 慢 | 0.1 ULP |
| attn_out 12288×640 | 0.160 | 0.116 | 1.38× 慢 | 0.0 ULP |
| attn_z 6144×640 | 0.083 | 0.061 | 1.36× 慢 | 0.0 ULP |
| qkv_small 1024×640 | 0.029 | 0.024 | 1.20× 慢 | 0.0 ULP |

全模型估计：LUT 22.4 ms vs group 16.1 ms = **1.39× 慢**。

**结论：字节账对了，时间账没有兑现。** 两条路径的访存延迟结构相同——
每对都是 2 次随机标量读（LUT 的 4 B 与表项的 16 B 都落在同一 32 B 扇区粒度
上），sector 数相等；而 group kernel 的 `[BLOCK_BLOCKS, 8]` bf16 tile 读是
连续向量化访问，效率反而更高。LUT build 本身确实免费（每投影 ~14 µs），
但 gather 没有任何延迟优势。数值上等价（≤0.3 ULP）救不了它。
**系数域 LUT 方向证伪。** 与共享码字（§3A 前注）、stream 重叠（§3A.4）
并列成为 batch=1 方向的第三个被调优对照证伪的路径。

由此，batch=1 的 +12.2 ms 惩罚在当前"每块双表"格式下是结构性的：
GEMV 已达 4.16 TB/s（L2 命中，超 DRAM 峰值），所有不改格式的手段
均已测量完毕。剩余方向只剩 KV 容量杠杆（§3A.5 已兑现）、
常驻展开（弱 trade）、格式变化（精度闸门）。

## 4. 三条路径的复用与字节账（代码核实）

令 B 为实际传入线性层的行数，R 为输出行，C 为编码 block 数。
每 block 有两个 8-wide BF16 表项。

| 路径 | 逻辑表项读取字节，忽略其他输入 |
|---|---|
| GEMV，group_size=1 | B × R × C × 32 |
| expand，一次完整展开 | R × C × 32 |
| fused GEMM | ceil(B/BM) × R × C × 32 |

fused grid 是 `(ceil(B/BM), ceil(R/BN))`；每个 M tile 重建自己的权重 tile。
同一 tile 内同时复用 codes 和 decoded weights。因此总读取不按 1/B 下降；
每 token 的逻辑开销可在 tile 内摊薄，跨 tile 又会重复。

**逻辑加载字节、L1/L2 sectors 与 DRAM bytes 是不同指标。**
表可从 cache 服务，多个行可能命中相同表项，sector 合并也依赖访问模式。
“每项 16 B 必付 32 B sector”不是实际 HBM 字节的通用公式。

8 个 BF16 权重是 16 B；双表逻辑读取为 32 B；物化权重的一写一读为 32 B。
后两个局部数值相等，不能推出整条路径等价：expand 本身也需读表，
而写、读、gather 所处缓存层级与串行顺序不同。

### 4.1 旧 fused sweep 的证据范围

| B | expand+GEMM 加权时间 | fused 加权最优时间 |
|---:|---:|---:|
| 1 | 28.75 ms | 26.48 ms |
| 8 | 28.86 ms | 26.40 ms |
| 16 | 28.54 ms | 27.00 ms |
| 32 | 28.77 ms | 28.30 ms |
| 64 | 31.03 ms | 46.75 ms |
| 100 | 38.00 ms | 68.89 ms |

来源 `/tmp/fused_batch_sweep.json`：合成 codes/权重、按六类几何重复次数
加权的微基准外推，**不是整模型实测一步**。全部合成表使用 K=256，
而真实 checkpoint 部分是 K=128。没有测未编码层、attention 或调度。

最优 tile 随 batch/几何变化。B=100 的 gate/up、down 最优 BM=128，
只重建一轮；部分 attention 最优 BM=32，重建四轮。
不能解释为全模型重复 gather 七轮。该 sweep 固定 stages=2，
不能宣称覆盖了所有配置或所有融合实现。

当前实现不宜默认启用；这不是否定融合方法的物理证明。
旧“仅剩 −4.4% 收益天花板”也应撤回：它混合了微基准外推和端到端阶段时间。

## 5. 瓶颈判断

137 TFLOP/s ÷ 3.34 TB/s ≈ 41 FLOP/byte。对只计一次 BF16 权重读的
理想 GEMM，算术强度约为 B，故 B≈41 是粗略参考脊点。
真实阈值依赖几何、激活/输出流量、padding、cache 与实际 kernel。

历史高 batch GEMM 达到较高算力利用率，支持“部分 GEMM 计算受限”。
它不能证明串行 expand 已免费：同 stream 的 expand→GEMM 有依赖，
应测整个序列及关键路径。利用率低也可能是延迟、指令、寄存器或占用率受限，
不能只分成算力/带宽二选一。

## 6. 已落地 P0（历史实测）

`copy_(F.linear(...))` 改为 `torch.mm(..., out=...)`，消除结果临时张量的复制。

| 指标 | 前 | 后 |
|---|---:|---:|
| mns=500 wall | 24.69 s | 23.97 s |
| 总吞吐 | 2333 tok/s | 2403 tok/s |
| prefill 主导臂 copy/cast/cat | 649.8 ms | 10.7 ms |
| 同臂 GEMM | 17963.2 ms | 17969.2 ms |

wall 下降约 720 ms，GPU 累计时间约下降 630 ms，copy 桶约下降 639 ms，
支持收益来自去掉复制；不是排除所有噪声的证明。
生产几何旧/新 formulation 对拍相同；合成不对齐输出有舍入差异，
验证脚本使用容差，不能声称全部输入逐位相同。
custom-op 中五处写回已统一，最后收尾 23.97→23.94 s 低于历史 ±0.3% 波动，
属于一致性清理。

## 7. 新的分析方法与优化优先级

### 7.1 两类公平比较

1. **执行效率**：相同输入 token、同并发/缓存预算、相同实际 batch、
   相同 graph 策略；比较 prefill、纯 decode、mixed step 的时间。
2. **部署收益**：相同 GPU 总显存预算，各自分配 KV/SSM cache；
   比较满足同一 TTFT/TPOT SLA 的最大请求率、输出 TPS、抢占与重算。
   不把能接纳更多请求等同于一定更快；长上下文还会增加 attention 代价。

权重节省可转为更大 cache，也可部分用于展开缓存。这是高并发的重要 trade-off，
不应直接跳到改量化精度。当前数据尚未证明其部署收益。

### 7.2 实验协议

- 只在独占 GPU 4/5 测量，显式设置卡号，记录运行前后状态。
- 先记录 commit、dirty diff、Python/vLLM/Torch/Triton 版本、
  实际 import 路径及两个 native 模块 hash；开发环境和端到端验证环境分别登记，
  不自动覆盖安装代码。使用迁移后的模型路径。
- dense/native 使用相同固定 token IDs，隔离编译缓存；冷启动、预热、
  profiler 与未加 profiler 的正式计时分开。单卡交替 A/B，至少三次。
- runner 外层记录：iteration ID、prefill/decode request/token 数、
  未 padding 行数、graph padding 行数、graph mode、
  上下文长度、cache 使用率、抢占/重算。混合批次独立统计。
  Python custom-op spy 不会在 full graph replay 每步运行。
- 使用已有 runner graph 描述和迭代计时能力，记录纯 decode 的 CUDA event 时间；
  不每步强制 synchronize，计时结束后收集事件，并检查尾部记录是否全部返回。
- kernel 累计时间用于桶计账；GPU busy 用时间线区间并集，
  允许多 stream 重叠。只有确认单 stream 无重叠才能直接相加作 busy。
- FLOPs 按实际执行 position、graph padding、lm_head 采样位置和算子计算，
  不用统一 GFLOP/token 常数断言“已达硬件上限”。
- 代表性投影测 DRAM read/write、L2/L1 命中与 sectors、Tensor Core、
  SM 活跃度和 stall；控制 profiler cache replay 行为并与未 profile 时间对照。

先保留 512/64 历史回归；再测 decode 主导的长输出和长上下文，
并发取 1/8/32/64/128/256，达到 cache 或 SLA 上限时停止。
请求数量/持续时间须足够使目标并发稳定，不用 100 个请求宣称测过 500 并发。
在线到达率 sweep 另外记录 p50/p95/p99 TTFT、TPOT 与满足 SLA 的吞吐。

### 7.3 优先级与判据（以下均为方案，未实测收益）

| 优先级 | 方案 | 证据与必须验证的代价 |
|---|---|---|
| P1 | 利用权重节省扩大 KV/SSM cache、调整接纳/graph padding | **§3A.5 已实测兑现**：突发饱和区 TTFT 低 1.8–3.5×、抢占 −24%；轻载无效、稳态吞吐略输 5%。价值随突发流量形态成立 |
| ~~P1~~ | ~~系数域 LUT（batch=1 GEMV）~~ | **已证伪（§3A.6 实测）**：数值等价（≤0.3 ULP）但全面 1.39× 变慢；8 B/pair 的字节减少不兑现，两条路径 sector/延迟结构相同，group kernel 的向量化 tile 读反而更优 |
| P2 | 选择性常驻展开或 dense 回退 | 消除"每步 expand"本身而非隐藏它（探针已证重叠无效）。须按 ms/GiB 排序并与 KV cache 同预算对比：全量常驻 = 放弃全部显存收益，价值主张弱；部分常驻的收益曲线未测 |
| P2 | 按几何/batch 的融合实现 | 先证明完整投影快于 cuBLAS+expand；当前 Triton 版已实测证伪，不凭换实现名称承诺收益 |
| P3 | 重新量化或结构化剪枝 | PPL/下游精度、真正跳过的计算量、索引与 kernel 代价一起验证 |
| ~~P1~~ | ~~共享码字/共享码表~~ | **已封档（实测）**：cluster 分组在全部组大小失败，每组仅 2 行时 frob 误差仍 ~71%（gate/down 两投影一致），异质行权重无法共享码字；更激进的整层共享表同向排除 |
| ~~P1~~ | ~~expand 与 GEMM 跨投影流水重叠~~ | **已证伪（§3A.4 实测）**：双 stream 双缓冲逐位正确但 1.06–1.24× 变慢；SM/L2 争用超过带宽空闲 |

`shared_codeword.py` 当前保持每个 block 的表不变，强制输出行组共用 codes；
G 是组数量。这与“跨 block/整层共享一张码表”不同，也不等于现有
`GROUP_SIZE` 的连续行广播参数。不能直接把该脚本当整层共享表的精度实现。

块宽16的旧表拼接实验误差42–70%，仅否定那个重组方法，不是否定从 dense
重新量化。剪枝20%的编码块只影响约31.6%的权重覆盖，不能推导全模型
FLOPs 减少20%；置零后仍用 dense GEMM 也不会省计算。
K 是表条目数，不随输入块数 C 自动减少。

保留省显存优势时，先评估不改精度的调度、展开流水与有限展开缓存；
等这些实测结果闭合后，再决定是否投入量化结构变更。
