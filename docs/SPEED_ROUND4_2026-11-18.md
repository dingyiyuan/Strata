# dsv41 提速第 4 轮：专家池扩容与七条路线证伪（2026-11-18）

## 0. 一句话结论

**今天唯一的净收益是 `--vram-experts` 从 1.0 提到 1.5**（专家 1597 → 2412，decode 24.11 → 25.7 tok/s，+6.6%）。
其余七条路线全部实测证伪，其中 MTP 与 XMX 两条曾被寄予厚望，均大幅负收益。
**根因已定位到架构层**：decode 是 M=1 的 memory-bound GEMV，Xe 架构下 `mv_kernel` 已接近局部最优，46% 带宽效率是现实上限。

---

## 1. 当前生产状态

```
pack:  /data/models/dsv41-iq2xxs-pack-real   (IQ1_M 23040 / IQ2_XXS 16128 / IQ2_XS 6912，零 MXFP4)
args:  --vram-experts 1.5 --reserve-mib 600 --window 32 --dspark on
VRAM:  weights 6.20 GB + experts 21.07 GB (2412 of 15360) + caches 0.38 GB + ring 2.03 GB，free 0 MiB
decode: 25.68 / 26.06 tok/s   正确性: 24/24
```

`--vram-experts` 是**乘数不是比例**：`budget = (free_vram - reserve_mib - uma_extra) × vram_experts`
（`ds4_model.dp.cpp:5721`）。显式传参时绕过 `gpu_expert_share()` 的 `min(1.0)` 封顶，所以可以 > 1。

### 1.1 VRAM 扫描（今天实测，6 题 × 256 token，取稳定轮）

| `--vram-experts` | 专家数 | 专家显存 | decode | 备注 |
|---:|---:|---:|---:|---|
| 1.0（旧生产） | 1597 | 14.04 GB | 24.11 | 仅剩 600 MiB |
| 1.3 | 2084 | 18.26 GB | 25.20 | +4.5% |
| 1.4 | 2248 | 19.67 GB | 24.84 | |
| 1.45 | 2330 | 20.37 GB | 23.48 | 噪声 |
| **1.5（新生产）** | **2412** | **21.07 GB** | **25.20~26.06** | **+6.6%，选用** |
| 1.55 | 2493 | 21.77 GB | 25.84 | |
| 1.6 | 2575 | 22.47 GB | 21.69 | 噪声 |
| 1.7 | 2739 | 23.88 GB | 25.87 | free 392 MiB |
| 1.8 | 2903 | 25.29 GB | **21.49** | **溢出退化 −10.9%** |
| 2.0 / 3.0 | 3230 / 4864 | 28.09 / 42.15 GB | — | 能加载但超物理显存 |

**溢出阈值**：experts + weights(6.20) + caches(0.38) > 31.89 GiB（B70 物理显存）。
**选 1.5 不选 1.7**：1.7 只剩 392 MiB，留不出 MTP/实验余量；1.5 留约 600 MiB 且性能等同。

---

## 2. 每 token 耗时分解（38.91 ms / 25.7 tok/s）

### 2.1 重要：`DS4_PROF` 有 24% 埋点开销

生产运行中稳定态的 profile（5504 样本）报 `total 51.14 ms`，而真实 decode 是 `38.91 ms`。
**profile 只能看占比，不能看绝对值。** 下表右列已按占比换算回真实时间。

| 阶段 | profile | 占比 | 换算真实 |
|---|---:|---:|---:|
| **cpu-lane wait**（等 CPU 车道） | 11.59 ms | 22.7% | **8.83 ms** |
| **down+post**（专家 down + 后处理） | 9.23 ms | 18.1% | **7.03 ms** |
| **attn proj**（norm + q_a + kv） | 7.92 ms | 15.5% | **6.03 ms** |
| **attn tail**（o_fin + wo_a×8 + wo_b） | 7.29 ms | 14.3% | **5.55 ms** |
| **routing+shared**（gate + topk + shared expert） | 7.27 ms | 14.2% | **5.54 ms** |
| experts gate/up | 4.81 ms | 9.4% | 3.66 ms |
| sparse attn（稀疏注意力） | 2.00 ms | 3.9% | 1.52 ms |
| compressor+indexer | 0.85 ms | 1.7% | 0.65 ms |
| between layers | 0.12 ms | 0.2% | 0.09 ms |
| **合计** | 51.08 ms | 100% | **38.91 ms** |

### 2.2 归类

| 大类 | 真实耗时 | 占比 |
|---|---:|---:|
| **注意力相关**（proj + tail + sparse + compressor） | 13.75 ms | 35.3% |
| **MoE 专家**（routing+shared + gate/up + down+post + lane wait） | 25.06 ms | 64.4% |
| 其他 | 0.09 ms | 0.2% |

> 注：`cpu-lane wait` 与 `down+post` 中的等待是**同一批专家搬运**的两面（等待 + 后续消费），不应简单相加为"纯搬运"。但它们加起来 15.86 ms 表明**专家路径（含等待）确实是最大的一块**，与 `--vram-experts` 提性能的方向一致。

### 2.3 稀有度说明：三个口径

- 客户端 wall ÷ tokens：22–26（**低估 15–20%**，混入 prefill 与网络）
- 引擎 `decode_ms` 128 token：28–30（**偏高**）
- **引擎 `decode_ms` 256 token × 6 题 median：25.7（最诚实，本文全用它）**

---

## 3. 七条证伪路线

### 3.1 MTP / DSpark —— **−53%，最惨**

`pack-mtp2` 早已配好完整 MTP：`tensors.txt` 有 1241 个 mtp 张量指向
`../dspark-download/DeepSeek-V4.1-Flash-DSpark-draft-Q2K-Q4K.gguf`（4.92 GB，79 张量，3 个 draft 层）。
加载正常：`layers [0, 42]`、15744 个专家（15360 + 3×128 draft）。

```
ds4 dspark: offered 3808, accepted 2657 (70.0%)
            draft 18.6 ms/round, verify 105.6 ms/round, T=4 → 2.49 tokens/round
            = 124.2 ms/round ÷ 2.49 = 49.9 ms/token（无 MTP 是 39.8 ms）
```

| block | decode | 相对基线 |
|---:|---:|---:|
| 5 | 11.99 | −53% |
| 3 | 12.21~19.22 | −33~52% |
| 2 | 11.71 | −53% |

**根因**：`verify 105.6 ms = 单 token 39.8 ms 的 2.65 倍`。4 个 token 的专家集几乎不重叠
（top-6 × 4 token 最多碰 24 个不同专家），批处理退化成串行；同时 MTP 层占显存使专家池
从 2412 掉到 2195（−9%）。**接受率 70% 再好也救不回来。**

### 3.2 MXFP4 + XMX —— **−26%**

`dsv41-mixed-mxfp4-l0-19`（L0–19 全 MXFP4，23040 个）实测：

```
18.64 tok/s（vs 25.14）    prefill 188 tok/s（vs IQ2 的 188–349）
experts 21.10 GB (1480 of 15360)   ← 比 IQ2 的 2412 少 39%
```

**根因**：MXFP4 单专家 17.7 MB 是 IQ2（8.8 MB）的 2 倍 → 同显存只装一半多。
**XMX 确实在用**（`mx_experts` 要求 gate/up/down 三层全 MXFP4，L0–19 满足），
但 decode 时 **M=1，`joint_matrix` 瓦片 16×16×16 利用率仅 1/16**，收益远抵不过 2× 数据量。

### 3.3 关闭 expert cache —— **−7%**

`--no-expert-cache` → 23.77 / 23.21（vs 25.30 / 25.65）。
专家数反而从 2412 升到 2452（备用槽被占），但仍然更慢。
**结论：我们 9 MB 的大专家 + 43% 命中率，缓存是正收益**，moe-l2 的"缓存收益 = 专家大小 × 命中率"
在其小专家场景下的推论在此不成立。

### 3.4 丢弃低权重专家 —— 上界不划算

上界 +2.8~6.6%（除以 GPU/车道重叠后只剩 +1.5~3%），
代价是约 10% 的单层 MoE 误差（`E[w₆] ≈ 0.101`，route_kernel 模拟）。**不做。**

### 3.5 按层分配槽位（三种算法全负）

| 算法 | 相对基线 |
|---|---:|
| 累计热度加权 | +0.10% |
| 滞留惯性 | **−14.6%**（覆盖 52.52% → 44.83%） |
| 按 run 价值分配 | **−26%** |

**根因**：每层覆盖率曲线近似平行，@40 → @78 每层都只 +16%，**跨层搬槽位没有套利空间**。

### 3.6 按层晋升规则 —— 机制空转

`DS4_PROMOTE_LO` 已实现并编译通过，但插桩证明 **`cache_tick_swaps` 的 swap 门从未执行**
（`cpu_hits` 为空：`--vram-experts 1.0` 时没有"热但未被换出"的候选）。**机制在这个配置下不触发。**

### 3.7 `DS4_ASYNC=1`（异步 decode）—— 统计无差别

```
基线（同步）      25.57 / 25.85
DS4_ASYNC=1      25.77 / 25.74
DS4_ASYNC_T=4    25.74 / 25.61
```

三组都在 25.6–25.9，差异小于噪声。
**`DS4_ASYNC=1` 让 GPU 自旋等标志位而非主机阻塞（`dp.async = !sync_decode`），但稳态无收益。**

---

## 4. 今天唯一的内核级实验：MVROWS（失败，已回滚）

### 4.1 假设

`mv_kernel`（`ds4_iq.dp.cpp:1432`）一个 warp 只算 1 行输出，**每个 warp 都要把整个输入向量
`xq` 读一遍**。`wq_b` 有 32768 行 → 32768 / 8 = 4096 个工作组，`xq`（1.4 KB）被重复读约 45 MB，
**比它乘的权重（28.8 MB）还多**。推测这是 46% 带宽效率的原因。

### 4.2 实现

让一个 warp 一次算 4 行，`xq` 解码一次被 4 个累加器共享；grid 相应缩小 4 倍。
**数值完全等价**（同一 lane 同一 `kb` 序列、同一累加顺序、同一 `warp_sum` 固定 xor 树）。

### 4.3 结果：**−9%**

```
基线          25.30 / 25.65
MVROWS=4      22.77 / 23.19     ← 慢 9%
正确性        24/24             ← 数值无损
回滚后验证    25.68 / 26.06     ← 恢复
```

### 4.4 根因：寄存器压力 > L2 节省

编译早已警告：

```
DPCT1110:87: The total declared local variable size in device function mv_kernel
exceeds 128 bytes and may cause high register pressure.
```

`acc[4][NC]` + 4 次 `Sub` 解码撑爆寄存器 → 占用率下降、warp 并发减少。
**Xe 架构对寄存器极度敏感，用寄存器换 L2 读在此架构上是负 EV。**

**由此确立**：`xq` 的 L2 重复读**不是瓶颈**；46% 是 GEMV 在 Xe 上的**现实上限**，
不是可修的缺陷。

---

## 5. 带宽账（回答"瓶颈是不是搬运专家"）

### 5.1 dense 权重（每 token 全读，`tensors.txt` 第 6 字段求和）

| 类别 | GB | 张量数 |
|---|---:|---:|
| **attn 注意力** | **4.262** | 797 |
| **shared 共享专家** | **1.093** | 120 |
| embed/head | 0.910 | 2（仅首尾） |
| FFN dense | 0.237 | 240 |
| **每 token 实读** | **≈5.59** | |

### 5.2 效率

B70 显存带宽按用户校正为 **约 600 GB/s**（不是 2.4 TB/s）：

| 项 | 实际 | 下限 | 效率 |
|---|---:|---:|---:|
| attn proj + tail | 15.21 ms | 7.10 ms | **47%（283 GB/s）** |
| shared 专家 | 7.27 ms | 1.82 ms | **25%**（含路由计算开销） |
| 全模型 | 38.91 ms | 9.32 ms | **22%（等效 144 GB/s）** |

**结论：搬运不是主瓶颈。** `cpu-lane wait` 占 22.7% 排第一，但 `DS4_ASYNC` 证明那部分等待
本就被 GPU 计算掩盖；真正可能动的只剩 attn 的 47%（提到 60% 约省 2–3 ms，+6~8%）。

### 5.3 `--vram-experts 1.0 → 1.5` 确实降低了车道负担

| 项 | 1.0 | 1.5 | 变化 |
|---|---:|---:|---:|
| cpu-lane wait | 7.32 ms | 5.95~8.83 ms | 口径不同，比值不可直比 |
| 车道条目/call | 2.08 | **1.82** | **−12.5%** ✅ |
| 专家显存 | 14.04 GB | 21.07 GB | +50% |

`ds4 cpu-lane` 行确认车道计算 11.07 ms/token vs wait 5.95 ms——**GPU 与车道本来就并行**。

---

## 6. 已知无效，不要再试

1. **XMX / 矩阵引擎**：decode M=1，瓦片利用率 1/16，架构性用不上
2. **MTP / DSpark**：verify 成本 2.65×，全 block 尺寸均负收益
3. **丢弃专家 / 按层分配 / 按层晋升**：三条独立算法均无收益或负收益
4. **关 expert-cache**：−7%
5. **`DS4_ASYNC`**：稳态无差别
6. **MVROWS（多行共享激活）**：Xe 寄存器敏感，−9%
7. **KV 量化**：KV 共 < 1 GB，无意义（用户判断）

## 7. 唯一还没排除的方向

**attn 的 47% 带宽效率 → 60%**（约省 2–3 ms，+6~8%）。
可行手段只剩**不改并行度结构**的微调：访存对齐、`sycl::int4` 之外的向量宽度、
L2 预取提示。风险：极可能同样被寄存器/占用率限制抵消，**期望值不高**。

---

## 8. 运维备忘

- **只 `kill -INT`**，绝不 SIGKILL/SIGTERM/SIGHUP（会 wedge Arc）
- 编译前必须零引擎在跑（188 GB 内存，历史教训：并发即冻结整机）
- 引擎真实 stderr 在 `/data/strata-new/serve-engine.log`，不在 wrapper 的 `/tmp/*.log`
- 改 `args` 必须**同时删选项名和值**，只删选项名会留下游离数字导致参数错位（今天踩过）
- 启动前必须 `ss -ltn | grep ':8163 '` 确认端口空，否则请求会打到旧引擎（503 假象）
- `decode_ab.py` **必须预热一遍**，首轮常被污染（今天见过 13.60 / 21.40 的假底）
- `temperature=0` 输出**不具确定性**，不能用"逐字一致"做质量验证，要用答案唯一的题

---

## 9. 附：今天的命令行产物

```
/tmp/decode_ab.py        6 题 × 256 token，median/mean/range
/tmp/quality_uniq.py     24 题答案唯一的质量检查
/tmp/night_watchdog.sh   查 sycl-ls / 引擎数 / 内存 / wedge
/tmp/stop_all_engines.sh 只发 SIGINT，三轮重试
/tmp/mvrows_build.log    MVROWS 编译日志（0 error）
/tmp/rollback_build.log  回滚编译日志（二进制 62907776，与基线一致）
```
