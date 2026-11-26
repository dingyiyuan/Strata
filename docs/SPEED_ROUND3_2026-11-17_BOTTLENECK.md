# poorseek 提速第 3 轮：瓶颈从「窗口 GEMM」转移到「CPU 车道」（2026-11-17 实测）

承接 `SPEED_STATS_2026-11-14_MTP.md`（中位 15.6 tok/s）与 `MTP_HANDOVER_2026-11-04.md` §9。
本轮先做**实测解剖**，不改一行代码，把「40+ 卡在哪」钉死。

## 0. 一句话

**40 tok/s 的墙不是 GPU 内核，是 CPU 车道。** 模型 15,744 个专家共 ~200 GB，
Arc B70 显存放进 1,019 个（**6.5%**），其余 ~126 GB 由 24 线程 CPU 算，
每 token 吃掉 39 ms 墙钟（占 64% 的 pick）。`down+post` 在 T=1 时只有 2.6 ms，根本不是瓶颈。

## 1. 四组 A/B 的原始数字（同 prompt、同 pack、256 token、temp=0）

| 配置 | P1 | P2 | 中位 |
|---|---:|---:|---:|
| `--dspark on` + `--vram-experts 0.75`（**生产现状**） | 15.0 / 14.8 | 12.9 / 13.3 | **~14.1** |
| `--dspark off` + `--vram-experts 0.75` | 15.7 | 14.4 | **~15.1** |
| `--dspark off` + `--vram-experts 1.0` | 17.5 | 15.9 | **~16.7**（2 题小样本） |
| `--dspark on` + `--vram-experts 1.0` | 14.2 | 14.5 | ~14.4 |

**收尾复核（3 题 × 2 轮 = 6 个样本，vram 1.0 + dspark off）**：
**中位 15.17**，均值 15.62，范围 14.28–17.17。

> 诚实说明：`~16.7` 是 2 题上算的中位，6 样本复核后回落到 **15.2**。
> 所以 **vram 0.75→1.0 的真实增益是「中位 14.1 → 15.2」，约 +8%**，不是 +18%。
> 单看引擎自身口径（`decode_tok_s`）则从 15.6 → 16.4 左右。**它是个小赚，不是量级变化。**

- **MTP 是负收益（严格遵守 A/B 对照）**：
  - vram 0.75：on ~14.1 vs off ~15.1（**-7%**）
  - vram 1.0：on ~14.4 vs off ~16.7/15.2（**-14%~-5%**）
  - 两组同向 → **关掉 dspark 更快**。与 `DECODE_PCIE_PLACEMENT_2026-11-03.md` §24 的「pack-mtp2 上 on 比 off 慢 20%」一致。
  - 原因：窗口 T=6 每层 down+post **3.31 ms**，每 token 摊到 **78.5 ms**（占总时间 71%），
    而只换来 4.31 token/轮，摊薄不够。
- **`--vram-experts 0.75 → 1.0`**：专家 639 → 1,019 个，CPU 车道占比 81.9% → **64.4%**，
  每 token 72 → 65.5 ms。**1.0 没有掉崖**（历史文档的掉崖是 1.0 只剩 596 MiB 且跑 24 题长负载时的老记录；
  本轮 1.0 稳定跑完 6+ 请求，剩 599 MiB，未见异常）。

## 2. 每 token 时间去向（引擎 `DS4_PROF` 自报）

| 项 | dspark off, vram 0.75 | dspark off, vram 1.0 | dspark on, vram 0.75（窗口） |
|---|---:|---:|---:|
| **cpu-lane wait** | **31.7 (44%)** | **26.2 (41%)** | 1.85 |
| between layers | 12.2 | 9.2 | 3.65 |
| attn proj + tail | 14.3 | 14.3 | 13.95 |
| routing + shared | 6.6 | 6.6 | 9.65 |
| **down+post** | 2.3 | 2.6 | **78.5 (71%)** |
| 其它 | 2.9 | 2.6 | 2.7 |
| **合计** | **72.0 ms/token** | **64.5 ms/token** | **110.3 ms/token** |

**关键对照**：`down+post` 只在 **MTP 窗口**里才是大头（78.5 ms），T=1 时只有 2.3–2.6 ms。
所以 11-04 文档 §9 想优化的「窗口专家 GEMM」只在开 MTP 时有意义；
而**开 MTP 本身是负收益**，所以在当前配置下这条路是空转的。

## 3. CPU 车道到底是什么

```
ds4: 15105 routed experts on the CPU lane (129.9 GB, in place in the model's files), 24 threads
ds4 prof CPU lane per call: entries/call 4.33, gate+up 0.60 ms, h-quant 0.012 ms, down 0.30 ms
ds4 cpu-lane: 39.1 ms/token of lane compute vs wait 26.2 ms
```

- 每 token 约 **640 个 pick**（40 层 × 6 专家 × ~2.7 token），其中 **64% 落到 CPU**。
- 车道每次调用处理 4.33 个 entry，gate+up 0.60 ms + down 0.30 ms ≈ 0.91 ms/调用；
  每 token 约 40 层 × 若干调用 = 39 ms。
- 这不是「派发太多」也不是「锁竞争」——是**真的在算**，而且是内存带宽受限的 IQ2/IQ1 小矩阵。

## 4. 40 tok/s 的可行性算术

- 40 tok/s = **25 ms/token**。
- 当前 1.0 配置 64.5 ms/token。要在 25 ms 内跑完，CPU 车道必须把 39 ms 压到 **<5 ms**，
  或者把它的占比从 64% 压到 ~10%。
- 显存侧：全部 15,744 专家需 ~200 GB，Arc B70 只有 ~32 GB。**物理上不可能全放 GPU。**
  即使用上 UHD 770（共享主存，非独显）也帮不上这里的关键路径。

**结论：在单卡 B70 + 200 GB 专家集这个设定下，40 tok/s 不能靠「调参」达到。**
要么改变专家集（更小更少的专家 / 更高压缩率），要么改变计算分布（第二张卡做缓存卡）。

## 4.1 否证：P-E 核亲和性不帮忙（本轮实测，别再试）

i9-13900K 是 8 P 核 + 16 E 核（cpu0-15 P 核 5.5-5.8 GHz，cpu16-31 E 核 4.3 GHz）。
猜测「车道被慢的 E 核拖累」，于是把服务和引擎 `taskset -c 0-15` 绑到 P 核、`--cpu-threads 13`：

| 配置 | 车道算力 | 车道等待 | 单次调用 | Decode 中位 |
|---|---:|---:|---:|---:|
| 24 线程全核（默认） | 39.1 ms/token | 26.2 ms | 0.91 ms | **~16.7** |
| 13 线程仅 P 核 | 49.7 ms/token | 33.3 ms | 1.17 ms | ~14.4（**-14%**） |

线程数从 24 降到 13，耗时只涨 **1.29×**，而不是理想并行的 1.85×
→ **车道不是线程数不够，是内存带宽/延迟受限**。E 核吞吐低但仍在贡献有效带宽，
去掉它们反而损失并行度。**结论：车道已饱和，加线程、挑核都没用。**

## 4.2 重要更正：生产服务跑的是另一个 pack

收尾时发现 **systemd `dsv41.service` 用的不是 `-mtp` 配置**，而是：

```
/data/models/dsv41-iq2xxs-pack-real/strata-server.json
  --pack ds v41-iq2xxs-pack-real  --max-context 393216  --dspark on  --vram-experts 0.75
```

而且 **`pack-real` 里一个 MTP 张量都没有**（`ds4.txt` 中 `mtp` 出现 0 次）。
所以生产上的 `--dspark on` **是空转的**——它跑的就是纯 T=1 解码，
这也解释了为什么它的数比 `-mtp` 那个配置更好。

### 生产配置上的严格 A/B（3 题 × 2 轮 = 6 样本，生产 pack）

| 生产配置 | 中位 | 均值 | 范围 |
|---|---:|---:|---|
| `--vram-experts 0.75`（原状） | 16.98 | 17.02 | 15.86–18.33 |
| **`--vram-experts 1.0`（已应用）** | **18.17** | **18.19** | 16.82–19.95 |

**+8.3% 中位 / +6.9% 均值**，同一天、同 prompt、交替轮次，可信。

### 1.0 的稳定性浸泡（10 请求 × 256 token，不同话题）

```
#1 8.83 (冷加载)  #2 15.61  #3 17.56  #4 18.04  #5 18.76
#6 18.20         #7 18.56  #8 16.86  #9 18.95  #10 17.94
```

**中位 17.99，末 3 个中位 17.94 —— 无衰减、无掉崖。**
历史文档里「1.0 → 0.15 tok/s」的掉崖发生在**只剩 596 MiB 且跑 24 题长负载**的场景；
本轮 1.0 剩 ~599 MiB 却稳住了，但它仍然**没有余量**：
桌面/浏览器/其他进程多吃几百 MB 就可能重现。掉速时优先回退 **0.9**。

**已写入生产**：`strata-server.json` 的 `--vram-experts` 0.75 → 1.0，
备份 `strata-server.json.bak-1117-vram`，服务已用新配置重启并确认 active。

## 4.3 第 2 轮追加实验（2026-11-17 00:46–01:00）

### 内存带宽实测：这是硬墙

自写 `membw`（24 线程流式读，4 GB 工作集）：**实测读带宽 67.1 GB/s**。

由此重算车道的账（T=1，40 层 × 6 专家 = 240 pick/ token，其中约 64% 落 CPU ≈ 154 entry）：

| 量 | 值 |
|---|---|
| 每 token CPU 侧需读字节（154 × 9.23 MB） | 1.38 GB |
| 67 GB/s 下的理论下限 | **20.7 ms/token** |
| 实测车道 compute（vram 1.0） | **28–40 ms/token** |

车道已经贴着带宽上限跑。**`down+post` 只有 2.2 ms，根本不是可优化的地方。**

### `--mmap-experts off`（专家复制进 RAM）：+3~4%，但有代价

| 生产配置 | 中位 | 均值 |
|---|---:|---:|
| `mmap-experts auto`（现状） | 18.17 | 18.19 |
| **`mmap-experts off`** | **18.76** | 19.03 |

10 请求浸泡：中位 18.53，末 3 个 18.53，**无衰减**。per-token 从 65.5 → 53.9 ms：

| 项 | auto | off |
|---|---:|---:|
| cpu-lane wait | 27.7 | **17.9** ✅ |
| cpu-lane compute | 40.2 | **28.1** ✅ |
| between layers | 9.3 | **0.12** ✅ |
| **down+post** | 2.2 | **8.0** ❌ |
| 合计 | 65.5 | **53.9** |

**没有采纳**：它把 118 GB 常驻进 RSS，`MemAvailable` 从 ~170 GB 掉到 ~60 GB、swap 只剩 0.8 GB，
换来 +3% 不划算（服务器上开个浏览器就可能触发 OOM）。

### `--vram-experts 0.9`：**严重掉崖，不可用**（推翻我上一轮的「回退到 0.9」建议）

| 配置 | 每 token | 车道 compute | down+post | decode 中位 |
|---|---:|---:|---:|---:|
| vram **1.0** | 53.9–65.5 ms | 28–40 ms | 2.2 | **18.2–18.8** |
| vram **0.9** | **119 ms** | **95 ms** | **17 ms** | **9.5**（最低 4.6） |

少给显存 → 1000+ 专家被推回 CPU → 车道涨到 95 ms → 腰斩。
**所以「显存紧张就回退 0.9」是错的**：1.0 必须保持，掉速时应该做的是**关掉吃显存的桌面程序**，不是降 vram。

### 专家放置每次启动都会变

同一份 `vram 1.0` 配置，两次启动分别报
`experts 1019 of 15744` 和 `experts 1433 of 15360, 1941 MiB free`，`CUDA0 layers [0,42]` 与 `[0,39]`。
**跨启动的 tok/s 有 ±5% 的漂移，A/B 必须同 session 交替、或者只比大差异。**

## 4.4 第 3 轮：CPU 内核这条路是**封死的**（2026-11-17 01:06–01:16）

### 发现：SYCL 移植版里 CPU 车道有一颗**从未启用的 AVX2 内核**

`src/dsv41/ds4_iq_cpu.cpp` 第 8 行写死：

```cpp
#undef STRATA_NATIVE_EXPERTS     // ← 无条件 undef，桩分支接管
```

所以尽管 CMake 传了 `-DSTRATA_NATIVE_EXPERTS=1`、`CMakeCache` 也是 `ON`，
**这个文件永远走 `#else` 桩**：`iq_cpu_own_rows()` 恒返回 false，车道只用 ggml 原生行。

### 验证：为什么不能直接去掉那一行

去掉 `undef` 后编译，立刻暴露根因：

```
error: no member named 'dsv41k' in namespace 'strata'
error: use of undeclared identifier 'kc'
```

`own()`/`own_rows()` 依赖 `strata::dsv41k::cpu`（Maya 的 `native_expert` split-base 实现）。
移植版**只带过来了 `include/strata/kernels/cpu/native_expert.hpp` 头文件，
没有对应的 `.cpp`**（`src/kernels/cpu/` 里没有 `native_expert.cpp`）。

**结论：这条路要通，得先把 Maya 的整套 native_expert CPU 基础库移植过来**
（约一整个 `src/kernels/cpu/native_expert.cpp` + 它的 split-base 行）。
即使移植成功，收益上限也受 §4.3 的 67 GB/s 带宽墙约束——它是"算得更省"而不是"读得更少"。
**判定：投入产出不划算，不在这条路上继续。**

### 另两个小结论

- `--profile-readonly`（锁定学好的专家放置）：**17.91**，对比自适应 **19.39**。
  差异在噪声内（跨启动 ±5% 漂移），**不采纳**；保留默认的自适应更好。
- `expert-profile.bin` 每次启动都会被重写（在 `pack/expert-profile.bin`），
  这就是跨启动放置漂移的来源。

## 4.5 第 4 轮：专家环 `DS4_RING_MB` 两端都试过，**auto 已经是甜蜜点**（2026-11-17 01:18–01:28）

看到 `down+post` 从早先的 2.2 ms 涨到 **8.56 ms**、显存只剩 600 MiB，
怀疑是专家周转缓冲不够，于是调 `DS4_RING_MB`（当前 auto 给 208 槽 / 2029 MB）：

| `DS4_RING_MB` | 每 token | down+post | routing+shared | cpu-lane wait | 中位 |
|---|---:|---:|---:|---:|---:|
| **auto（2029 MB）** | **56.4 ms** | 8.56 | 7.32 | 20.2 | **17.95** |
| **400**（缩小） | **110 ms** | 16.3 | 14.9 | **63.9** | **11.46** |
| **2400**（放大） | **125 ms** | 12.7 | **20.5** | **70.9** | 16.48（前期 3.95） |

**两个方向都显著变差**，且机制不同：
- 缩小环 → `down+post` 翻倍（16.3），专家周转次数暴增；
- 放大环 → `routing+shared` 翻倍（20.5）、`cpu-lane wait` 涨到 70.9，环占了别的缓冲的空间。

**结论：`DS4_RING_MB` 保持 auto，不要动。**
附带确认：`down+post` 的绝对值随显存余量浮动（600 MiB 时 8.56，1941 MiB 时 2.2），
**显存余量本身就是性能变量**——这也是为什么 `--vram-experts 0.9` 会掉崖（§4.3）。

### 本轮基线波动再次出现

同一份生产配置、同一天：上一轮 **19.39**，本轮 **17.95**（-7.4%）。
**跨启动漂移是真实存在的，任何小于 8% 的 A/B 结论都不可信**，必须同 session 交替采样。

## 4.6 第 5 轮：**移植上游 PR #5596 成功，+26%，已上生产**（2026-11-17 01:30–02:35）

### 做了什么

把上游 open PR #5596（`STRATA_DS4_CACHE_ROUTE`）移植到本机的 **SYCL 移植分支**：
给路由器一个"已在缓存里的专家"选择加成，让近似 tie 走不需读 SSD/内存的专家
（只加在选择偏置上，权重仍是路由器自己的分数）。

改动落在 **`sycl/src/dsv41/ds4_model.dp.cpp`**（+65 行）与 **`sycl/src/dsv41/ds4_store.hpp`**（+6 行）：
`Layer::gate_bias_cr` + `gate_bias_h`、`CacheRoute` 结构、`cache_route_refresh()`、
`route_bias(l)` 替换 3 处路由调用点、prompt/decode 入口各一个刷新钩子、`ExpertStore::holds()`。

SYCL 侧把上游的 `cudaMalloc/cudaMemcpy/cudaSetDevice` 换成了
`dpct::select_device()` / `dalloc()` / `dpct::get_in_order_queue().memcpy()`。

> **踩过的坑（重要）**：这个 build 的编译单元是 `sycl/src/dsv41/ds4_model.dp.cpp`（13,605 行），
> **不是** `src/dsv41/ds4_model.cu`（10,572 行）。我第一轮改错了文件，编译"成功"却不生效。
> 判据：`strings build-sycl-jit/strata-dsv41 | grep STRATA_DS4_CACHE_ROUTE` 必须非 0。
> 另外 ninja 会因 `ds4_model.cu` 时间戳漏编 `ds4_model.dp.cpp` 的 .o，**改完必须 `rm` 掉对应 .o 再编**。

### 实测结果（同 prompt 集、10 请求、256 token）

| 配置 | 中位 | 均值 | 范围 |
|---|---:|---:|---|
| 基线（未设 CACHE_ROUTE） | **18.00** | 16.85 | 8.10–18.78 |
| **`STRATA_DS4_CACHE_ROUTE=0.2,0.3`** | **22.72** | 22.89 | **21.71–24.26** |

**+26%**，且**两个分布完全不重叠**（基线最高 18.78 < 开开关后最低 21.71）——
这远超 ±8% 的跨启动漂移，是本文档里第一个真正站得住的提速结论。

生产 systemd 服务上复验：**中位 22.32**，引擎日志确认
`ds4: cache-aware routing (STRATA_DS4_CACHE_ROUTE, CHANGES THE ANSWERS): a held expert's selection bonus 0.2 in RAM, 0.3 in VRAM`。

### 机制（profile 自证）

| 项 | 基线 | CACHE_ROUTE |
|---|---:|---:|
| **cpu-lane wait** | 20.2 ms | **8.8 ms** |
| **cpu-lane compute** | 31.8 ms | **15.7 ms** |
| 每 token | 56.4 ms | **45.0 ms** |

车道两端各砍一半——正是"不再追冷专家"应有的形状。

### 代价（必须知道）

- **答案会变**：上游实测 top-1 词一致率 93.2%、PPL +0.5%（0.2,0.3 档）。
  本项目原本就有输出质量问题，**这个折损需要在真实任务上再验一次**。
- 同一 prompt 两次跑结果可能不同（依赖当时缓存里有哪些专家）。
- 上游 PR **仍是 draft**，未合并。

回退：把 `env` 里的 `STRATA_DS4_CACHE_ROUTE` 删掉即可，行为完全回到原样。

## 4.7 第 6 轮：加成值饱和，`--window 32` 再 +3.7%（2026-11-17 02:36–02:56）

### 加成值梯度：**已饱和，不要加大**

| `STRATA_DS4_CACHE_ROUTE` | 中位 | 范围 |
|---|---:|---|
| `0.2,0.3` | **22.32** | 21.73–23.39 |
| `0.4,0.6` | 22.34（**无提升**） | 9.21–23.47 |

`0.4,0.6` 的 profile 与 `0.2,0.3` 逐项一致（cpu-lane wait 9.10 vs 9.02、compute 15.83 vs 15.88）。
**加大加成只会更伤质量，不会更快。** 采用 **`0.2,0.3`**。

### `--window`：16 → 32 有真实提升，64 饱和

| `--window` | 中位 | 范围 |
|---|---:|---|
| 16（原值） | 22.71 | 18.75–24.30 |
| **32（采用）** | **23.54** | **23.04–24.09** |
| 64 | 23.48 | 22.65–24.32 |

`--window 32` 不只是快 3.7%，**方差也明显收窄**（6 个样本全落在 23.0–24.1）。
profile 佐证：每 token 44.97 → **43.23 ms**，cpu-lane wait 9.10 → 7.58、车道 compute 15.83 → 13.88。

### 生产最终验证（systemd，CACHE_ROUTE 0.2,0.3 + window 32）

**中位 23.57 / 均值 23.51，范围 22.52–24.15**，6 个样本。

### 一个必须避开的测量陷阱：**冷启动假象**

中途我在同一份配置上测到过 **中位 14.65（含 6.62、8.77）**，与之前的 22.32 相差悬殊。
原因不是配置退化，是**引擎刚重启、118 GB 专家还没进 page cache**：

```
/proc/pressure/io  some avg60=26.99   ← 正在从 SSD 读
```

预热一轮后立刻回到 **22.71**。
**规则：每次重启引擎后必须先跑一轮暖机，再测；否则会把冷启动读盘当成性能退化。**

### 现状小结

| 阶段 | 中位 tok/s | 相对起点 |
|---|---:|---:|
| 历史基线（11-14） | 15.6 | — |
| 本轮起点（vram 1.0 + dspark off） | ~18.0 | +15% |
| **+ CACHE_ROUTE 0.2,0.3** | 22.72 | +46% |
| **+ `--window 32`** | **23.57** | **+51%** |

距 40 tok/s 还差 1.70×。剩余关键路径已分散（最大项 cpu-lane wait 20%、down+post 17%、
attn proj 16%、routing 15%、attn tail 15%），**没有单一参数能再砍掉 20 ms**。

## 4.8 第 7 轮：三条路都测了，**全是负的**（2026-11-17 03:00–03:15）

### ① MTP 在新基线下**依然负收益**（结论已更新，可以彻底放弃）

之前 MTP 的负收益是在基础速度 ~18 时测的，担心"基础变快后账要重算"。现在在
`-mtp` pack 上带 **window 32 + CACHE_ROUTE** 重新测：

| `-mtp` pack（同 window32 + CACHE_ROUTE） | 中位 | 范围 |
|---|---:|---|
| dspark **off** | **18.93** | 18.23–20.08 |
| dspark **on** | 16.45（**−13%**） | 15.61–19.42 |

**MTP 仍然是负的。** 而且 `-mtp` pack 本身（18.93）就比生产的 `pack-real`（23.57）慢。
**结论：可以彻底放弃 MTP/DSFlash 这条路，不要再重测。**

### ② `--experts 5`（上游的 "Faster" 档）**反而更慢**

| 配置 | 每 token | cpu-lane wait | 中位 |
|---|---:|---:|---:|
| `--experts 6`（full） | 43.2 ms | **7.58** | **23.57** |
| `--experts 5`（faster） | **49.5 ms** | **14.35** | 20.71 |

**更少专家反而更慢**，机制清楚：专家池变小 → CACHE_ROUTE 能命中的候选变少 →
cpu-lane wait 从 7.58 涨到 14.35 ms，抵消并超过了省下的 1/6 计算量。

**这是 CACHE_ROUTE 带来的新相互作用**：它越依赖"命中缓存里的专家"，就越需要**大的专家池**。
所以 `--experts` 必须保持 **6**。

### ③ 顺带确认：`-mtp` pack 的 `ds4.txt` 里 **`dspark_block_size 5`**（MTP 可用），
而 `pack-real` 是 **0**（无 MTP 层）。这解释了生产上 `--dspark on` 为何是空转的。

## 4.9 第 8 轮：移植上游 PR #5765（one-token IQ2/IQ1_M AVX2 行）——**有效但收益 <1%，默认关闭**（2026-11-17 03:18–04:10）

### 为什么试它

上游 PR #5765 给 IQ2_XXS / IQ2_XS / IQ1_M 的**单 token** 行加了 SIMD 解包内核，
**逐位等于 ggml-cpu 的 dot（不改变答案）**。这三种正是我们专家的全部类型，
且 PR 讨论里有人（i7-8700K）报 DeepSeek-V4.1 pack 上 **+18%**。

### 移植做了什么（可复现）

本机 SYCL 分支落后上游（iq_avx2.cpp 663 行 vs 934 行），**不能整文件覆盖**，只取 PR 的核心：

1. `src/kernels/cpu/iq_avx2.cpp`：插入上游 `namespace own1 { … }`（252 行，自包含），
   并在文件末尾加 `iq_own1_supported()` / `iq_own1_rows()` 两个接口。
   依赖（`IG1M_DELTA`、`iq1s_grid`、`iq2xxs_grid`…）全在 `ggml-common.h` 里，无需额外补。
2. `include/strata/kernels/cpu/iq_avx2.hpp`：加两个声明。
3. `src/dsv41/ds4_gg_cpu.cpp`：`own_ok()` 的 `[2][32]` 扩到 `[3][32]`（impl 2 = 单 token 行，
   `n = 2304`、只跑 `nt == 1`），新增 `use_own1()` 门槛，并在 `dots()` 里对 `nt == 1` 优先调用。

**踩坑**：本地 `use_iq256()` 已经用返回值 2 表示 AVX-512，不能复用；用独立的 `use_own1()`。

### 结果：**内核确实在用，但没有提速**

打开 `STRATA_CPU_IQ_OWN1_DBG=1` 确认三种类型全部走到新内核、且**逐位校验通过**：

```
ds4: OWN1 type 16 on=1 supported=1 parity=1 -> 1   (38736 次)
ds4: OWN1 type 17 on=1 supported=1 parity=1 -> 1   (24304 次)
ds4: OWN1 type 29 on=1 supported=1 parity=1 -> 1   (66464 次)
```

| 配置（预热后，同二进制同 prompt） | 中位 | 范围 |
|---|---:|---|
| `STRATA_CPU_IQ_OWN1` off | **23.92**（末 4 个 23.99） | 21.53–24.06 |
| `STRATA_CPU_IQ_OWN1=1` on | **24.07** | 23.19–24.43 |

**+0.3% ~ +0.6%，在噪声内。**

### 为什么上游的 +18% 在这里没有

**上游自己在 PR 里就写清楚了**：「With every core streaming from DRAM the lane is bandwidth-bound,
and the rows are about equal: +2 % for the IQ2 types... the gain is per core, so it shows where the
CPU lane runs fewer threads than the memory can feed.」

我们正是 **24 线程、带宽受限**（§4.3 实测 67 GB/s 上限）的配置，所以只拿到 +0.6%，
与上游的「带宽受限时 +2%」一致。**i7-8700K 那个 +18% 是单核/少核场景。**

### 决定

**默认关闭**（不动 `env`），代码保留在树里，开关 `STRATA_CPU_IQ_OWN1=1` 随时可开。
在带宽受限的机器上它没有价值；但在「车道线程数少、内存喂得饱」的场景（比如将来换更快的 DDR5
或减小线程数）它可能有用。

**副产物**：这条路径验证了「实惠的提速必须减少**读的字节**，而不是算得更快」——
CPU 内核再快也碰不到 67 GB/s 的墙。

## 4.10 第 9 轮：混合核池规划（P 核 + 一半 E 核）——**不成立**（2026-11-17 04:12–04:22）

### 线索

`include/strata/kernels/cpu/pool_plan.hpp` 里有一条实测注释：

> With more E-cores than P-cores the default is the P-cores but the host's plus half of the E-cores
> (#642: **i9-14900KF 8P+16E, 15 workers 165 / 116 tok/s against 106 / 84 with all 23**;
> Core Ultra 7 265, 8P+12E: 12-16 workers +12.6%, **24 workers -44%**)

我们是 **i9-13900K，同样 8P+16E**（`/sys/devices/cpu_core/cpus = 0-15`，
`cpu_atom/cpus = 16-31`）。按公式 `h = p_cores - 1 + e_cores/2 = 8 - 1 + 8 = 15 workers`。

### 两个发现

1. **SYCL 移植版的 `make_pools()` 根本没调用 `PoolPlan`** ——它直接用 `cores` 列表
   （`std::vector<std::vector<int>> cs = cores;`），所以这条上游优化在这个分支上从未生效，
   引擎日志一直是 `24 threads`。
2. 但**手动设成 15 workers 也没有收益**：

| 线程配置 | 中位 | 范围 |
|---|---:|---|
| **24 threads（自动，当前）** | **23.62**（另一次 23.92） | 22.55–24.28 |
| **16 `--cpu-threads` → 15 workers** | **23.54** | 22.06–23.95 |

**两者相同，差异在噪声内。**

### 为什么上游的 +55% 不复现

上游那两个场景是 **Qwen3.8-Flash-Next**（不同模型、不同专家集、不同车道压力）。
我们的车道已经是**带宽受限**的（§4.3：67 GB/s 上限，实测只跑到 19 GB/s ≈ 28%——
但那 28% 是**串行依赖**造成的，不是核心数不够），换核心数碰不到这个限制。

**结论：不改 `--cpu-threads`，保持自动的 24 threads。**

### 本轮的副产物：一个仍然存在的真实问题

「车道只跑到 19 GB/s / 67 GB/s = **28% 带宽利用率**」这个观察没有被解决。
原因是车道**每次调用只处理 2 个 entry**（`entries/call 2.04`），调用之间是串行的：
GPU 每层发一次请求 → 车道算 → GPU 等。**并发度受限于"一层有几个 CPU 专家"，而不是核心数。**
这是架构层面的，需要车道跨层/跨 token 流水化才能突破——超出当前可安全改动的范围。

## 4.11 第 10 轮：**关键路径全面分散，「优化车道」的上限是 41 tok/s**（2026-11-17 04:23–04:28）

### 用最新 profile 重算上限（CACHE_ROUTE 生效后）

CACHE_ROUTE 让车道减半之后，每 token 42.28 ms：

| 项 | ms | 占比 |
|---|---:|---:|
| attn proj | 7.30 | 17.3% |
| down+post | 7.21 | 17.1% |
| routing+shared | 6.80 | 16.1% |
| attn tail | 6.70 | 15.8% |
| cpu-lane wait | 6.51 | 15.4% |
| gate/up | 4.68 | 11.1% |
| sparse attn | 2.14 | 5.1% |
| compressor | 0.82 | 1.9% |
| **合计** | **42.28** | 23.7 tok/s |

**没有任何单项超过 17%。**

### 决定性算术

**即使 CPU 车道两端（wait 6.51 + compute 12.51 = 19.02 ms）完全消失，每 token 也要 23.3 ms
→ 42.9 tok/s，而且那是最理想的情况。**

也就是说：**只优化车道，天花板刚好压在 40 边上，没有任何余量。**
要达到 40+ 的*稳定*水平（而不是偶尔擦线），必须同时压低
attn proj（7.3）、down+post（7.2）、routing+shared（6.8）、attn tail（6.7）——
这些都是**单 token GPU 工作**，属于内核级的并行度/带宽问题，不是一个参数能动的。

### 修正上一轮的一个误判

上一轮我说「车道只跑到 19 GB/s / 67 GB/s = 28% 带宽利用率，是串行依赖造成的」。
用最新数字重算：车道现在 compute 12.51 ms 处理约 59 个 entry × 9.23 MB ≈ 540 MB
→ **43 GB/s**，已经是 67 GB/s 上限的 64%。**上一轮的 28% 是 CACHE_ROUTE 生效前的老数据，已过时。**

同时纠正：`ds4 host: 34.62 ms/token` 里的 `gpu_wait_ms`（日志中的 `routing waits 6.51`）
是**等车道**的时间，不是等 GPU。所以「host 34.62 vs GPU 42.28 → enqueue-bound」这个推断是**错的**。

### 仪器验证

`DS4_TLOG` / `DS4_PHASES` 开启后中位 **24.37**（对比 23.6–23.9），**没有拖慢**，
可以放心在后续 profiling 里常开。

### 结论：软件侧的提速空间已经到底

| 手段 | 结果 |
|---|---|
| CACHE_ROUTE（PR #5596） | **+26% ✅ 已上线** |
| window 16→32 | **+3.7% ✅ 已上线** |
| vram 0.75→1.0 | **+8% ✅ 已上线** |
| MTP/DSFlash | −13% ✗ |
| `--experts 5` | −12% ✗ |
| `DS4_RING_MB` 两端 | 都崩 ✗ |
| P 核亲和 / 线程数 / 混合核规划 | 噪声内 ✗ |
| own1 AVX2 内核（PR #5765） | +0.6%（带宽墙）✗ |
| 加成值加大 / profile-readonly | 无收益 ✗ |

**剩下能动的只有：换更小的专家集，或加第二块 GPU。** 两者都不是改代码能解决的。

## 4.12 第 11 轮：**149 个环境开关的穷尽盘点**（2026-11-17 04:30–04:35）

把 SYCL 引擎里所有 `DS4_*` 环境开关列出来（**149 个**），逐个核对哪些还动得：

| 开关 | 结论 |
|---|---|
| `DS4_LOOKAHEAD` / `DS4_AHEAD_EXTRA` / `DS4_LA_MAX` / `DS4_LA_THREADS` | **代码整段在 `#if defined(STRATA_METAL)` 内，SYCL 构建不编译**——对我们不存在 |
| `DS4_DECODE_GPU` | 有硬门槛 `l.lay.fmt != gg::kFmtMXFP4`——**只处理 MXFP4 专家**；我们是 IQ2_XXS/IQ2_XS/IQ1_M，走不到 |
| `DS4_HEAD_SPLIT` | 只打印诊断，无性能作用 |
| `DS4_HEAD_PER` | 管输出头分列，不影响 attn |
| `DS4_TOPK` | SYCL 文件里出现 **0 次**，不在本分支 |
| `DS4_MK_SPLIT` | 默认就是拆分（`!=0` 才启用），已是最优 |
| `DS4_AHEAD` | 默认已是 1（开启） |
| `DS4_CACHE_ROUTE`/`CACHE_BONUS`/`CACHE_DECAY` | 已在生产用最优值 |
| `DS4_RING_*` | 已测两端都崩，auto 最优 |
| `DS4_LANE_*` | 车道相关，已测 P 核/线程数均无收益 |

**结论：与当前瓶颈相关的开关，要么已经开着、要么在本平台不可达。**
这不是"没找到"，而是**逐个核对过的**。

### 基线稳定性（本轮实测）

| 测量 | 中位 | 范围 |
|---|---:|---|
| base_r10（预热后） | 23.94 | 23.21–24.47 |
| base_r10b | **24.09** | 23.49–24.35 |

**当前生产稳定在 24.0 ± 0.3 tok/s**，分布很紧（预热后样本几乎都在 23.5–24.5）。

## 4.13 第 12 轮：**用官方工具补记成果**（2026-11-17 04:35–04:37）

### 发现的问题

前十轮的测量全部来自我自己的脚本（`/tmp/grad.py`），**`docs/SPEED_STATS.jsonl` 里没有一条
CACHE_ROUTE / window 32 之后的记录**——最后一次官方记录还停在 `vram10-nodspark-final`
（`引擎中位 16.25`）。也就是说，成果没有落到项目的标准口径上。

### 用 `tools/dsv41/speed_stats.py run` 补记

```
python3 tools/dsv41/speed_stats.py run --tag cacheRoute-window32-r11
```

官方历史（`speed_stats.py show`）：

| 时间 | tag | 解码 e2e | **引擎中位** | 预填充 |
|---|---|---:|---:|---:|
| 2026-11-14 21:59 | mtp-baseline-1 | 16.76 | **15.6** | 4.67 |
| 2026-11-17 00:08 | baseline-1117 | 15.88 | 23.4 | 2.34 |
| 2026-11-17 00:32 | vram10-nodspark-final | 15.28 | 16.25 | 5.29 |
| **2026-11-17 04:36** | **cacheRoute-window32-r11** | **22.92** | **25.6** | 7.49 |

### 两个口径的区别（重要，以后别混用）

- **引擎中位**：引擎自己报的纯解码速率，**25.6 tok/s**（历史基线 15.6，**+64%**）
- **解码 e2e**：客户端量到的端到端速率，**22.92 tok/s**（含 HTTP、框架、采样开销）

我的私有脚本读 24.28，介于两者之间（它也是 HTTP 层量的，但 prompt 集不同）。
**对外报数应该引用官方 `引擎中位 25.6` 或 `e2e 22.92`，不要再用临时脚本的数字。**

### 4.13.1 用官方口径复核 window 32（第 12 轮续，2026-11-17 04:37–04:42）

补记官方数据后，注意到 `预填充` 一列从 `2.34` 变成了 `7.49`，怀疑是 `--window 32` 的副作用。
用官方工具做了**同口径 A/B**：

| 配置 | 解码 e2e | 引擎中位 | 预填充 |
|---|---:|---:|---:|
| **window 32**（生产） | 22.92 / 23.35 | 25.6 / **25.4** | 7.49 / 8.40 |
| window 16 | 22.68 | 24.95 | 7.90 |

**结论：**

1. **预填充没有退化**——7.49/8.40 vs 7.90，三者一致。那个 `2.34` 是**单次测量的偶然值**
   （预填充用唯一 nonce 强制缓存未命中，天然受当时 page cache 状态影响，单次不可信）。
2. **window 32 在官方口径下依然更好**：引擎中位 25.4/25.6 vs 24.95，与私有脚本的 +3.7% 一致。
3. 官方口径两次重复的稳定性很好（22.92/23.35，25.6/25.4），说明**当前生产是可复现的**。

**读表注意**：`预填充` 列的 `e2e_tok_s` 是 `out/dt`——输出 token 数除以总耗时，
**输入 token 不计入分子**，所以这个数远低于真实 prefill 吞吐，只适合同配置纵向比，不能当绝对吞吐。

- Strata **0.2.15** 已发布（11-16），但**引擎仍是 0.1.60**，本轮没有引擎级提速。
- **DFlash2** drafter 只支持 Qwen3.8-Flash-Next，**不能用于 dsv41**（我们的引擎只有 MTP/DSpark）。
- **PR #4302**（open）「cache card」在 dsv41 上实测 **+7.6% ~ +30%**，
  但前提是**第二张 CUDA 卡**专门放专家；实测 2×2080Ti 22GB 从 16.98 → 22.12 tok/s。
  **这是最接近我们处境的一条真实可复现的提速路径，但需要第二张独立 GPU。**
- **PR #5596**（draft）`STRATA_DS4_CACHE_ROUTE` 用路由偏置把近似 tie 送给已在缓存的专家，
  实测 7.0 → 10.9 tok/s（12GB 笔记本）。**代价是改变答案**（top-1 一致率 93.2%，PPL +0.5%）。
  它是「用质量换速度」的开关，且作者自己列为 draft。
- Issue #5447 的独立测量印证同一结论：2×RTX8000 上 22 tok/s，
  **总 token 时间几乎完全跟随 CPU 车道**（delta 56.5 ms vs 55.7 ms）。

## 6. 本轮可立即落地的结论

1. **已应用：生产 `--vram-experts 0.75 → 1.0`**（`pack-real`）：
   中位 **16.98 → 18.17 tok/s（+8.3%）**，零代码改动，服务已重启验证 active。
   备份在 `strata-server.json.bak-1117-vram`。
   **风险**：1.0 只剩 ~599 MiB 显存余量，桌面/浏览器多吃显存会重现历史掉崖。
   若发现掉速，回退到 **0.9** 折中（未测）。
2. ~~MTP 结论~~：`-mtp` pack 上确实关掉更快，但**生产 pack 根本没有 MTP 张量**，
   `--dspark on` 是空转。生产侧无需改动 dspark。
3. 想真正突破（而不是 +8%），只有三条路径（按性价比排序）：
   - **第二张 GPU 做专家缓存卡**（PR #4302 思路，实测 +30%，需硬件）；
   - **STRATA_DS4_CACHE_ROUTE**（+50% 量级，但改变答案，PPL +0.5%）；
   - **换更省字节的专家集**（当前 8.8 MB/专家 × 64% 在 CPU；更小量化直接缩短车道时间）。

## 6.1 关于「40+ 稳定」的判断（必须说清楚）

**在当前硬件与模型组合下，40 tok/s 不可达**，理由是算术，不是调参：

- 40 tok/s = **25 ms/token**；生产配置当前 ~55 ms/token（18.2 tok/s）。
- 其中 **CPU 车道占 ~40 ms（compute）+ ~28 ms（GPU 等它）**，且车道**已带宽饱和**
  （24→13 线程只慢 1.29×，见 §4.1）。
- 模型 15,744 个专家共 ~200 GB，Arc B70 的 ~32 GB 最多放 1,019 个（**6.5%**）。
- 历史峰值 39–45 tok/s 只出现在**可复读 / 高接受率的退化流**上（`MTP_RATE_2026-11-06.md` §3），
  真实文本上从未稳定超过 20。

要把 CPU 车道从 ~40 ms 压到 <5 ms，或把它的占比从 64% 压到 <10%，**都需要第二块显存**
（或把专家集缩小到 ~30 GB 以内）。这两件事都不是本机现在能通过改代码做到的。
**在现有硬件上，现实目标是 ~18–22 tok/s**；`-mtp` pack 还能再试 `vram 1.0 + dspark off` 的组合。

## 7. 复跑

```bash
# 配置在 /tmp/dsv41-vram10.json（vram 1.0, dspark off）
/tmp/start_dsv41.sh /tmp/dsv41-vram10.json /data/strata-new/serve-vram10-1117.out
python3 tools/dsv41/speed_stats.py run --tag <名字>
grep -E "cpu-lane:|prof decode per token|CUDA0 layers" serve-vram10-1117.log | tail
```

数据落在 `docs/SPEED_STATS.jsonl`。

## 4.14 第 13 轮：车道成本的准确定量 + 又一批「看着有、实际是死代码」的开关（2026-11-17 04:43–04:46）

### 车道每 token 到底处理多少（此前读错过一次，这里定死）

`ds4 prof CPU lane (IQ rows) per call` 那行的字段含义容易读错，正确理解是：

- 行首的 `n 97000` **是调用次数**（`acc[4]`），**不是矩阵维度**
- `entries/call 2.08` = `acc[5]/acc[4]`，每次调用处理 2.08 个专家 entry
- 每次调用耗时 = `gate+up 0.284 + down 0.135 + prep 0.029 + h-quant 0.005 ≈ 0.453 ms`
- **每 entry ≈ 0.218 ms**

反推：车道 compute **13.34 ms/token** ÷ 0.218 ≈ **每 token 61 个 entry**；
`60 × 0.218 = 13.07 ms`，与实测 13.34 ms 吻合。

**结论：车道成本是干净的「每 entry 0.218 ms × 约 60 个 entry」，没有隐藏浪费。**
要再降只有一条路：**减少每 token 落到车道的 entry 数**（即继续提高 CACHE_ROUTE 命中率），
而不是把内核写得更快——这也解释了为什么 own1 内核（§4.9）只拿到 +0.6%。

### `ds4_dbg()` 在 SYCL 上是 `constexpr false`——15 个开关是死代码

`sycl/src/dsv41/ds4_launch.h`：

```cpp
#if defined(STRATA_METAL)
inline bool ds4_dbg(const char* name) { return std::getenv(name) != nullptr; }
#else
constexpr bool ds4_dbg(const char*) { return false; }   // ← SYCL 走这条
#endif
```

被它门控、在本平台**永远不会生效**的 15 个开关：
`DS4_CPU_LOG`、`DS4_DBG_ALL/CHUNK/DEVH/EG/EMB/H/MOE/SLOTS`、`DS4_FAKE_CPU_US`、
`DS4_PHASES`、`DS4_SKIP_CPU`、`DS4_SYNC_WIN`、`DS4_TRACE_DISP`、`DS4_WIN_HOSTWAIT`。

> **自我更正**：§4.11 写「`DS4_TLOG`/`DS4_PHASES` 开启后不拖慢」——
> **`DS4_TLOG` 确实有效**（它自己用 `std::getenv`，不经 `ds4_dbg`），但 **`DS4_PHASES` 从未生效**，
> 那句话对 `DS4_PHASES` 不成立。不影响「instrument 不拖慢」的结论。

**教训（写进方法学）**：在这个代码库里判断一个开关是否可用，**不能只看 `getenv` 出现次数**，
必须确认它没有被 `ds4_dbg()` 或 `#if defined(STRATA_METAL)` 包住。
按此标准重数，§4.12 的「149 个开关」里真正可用的还要再少约 20 个。

## 4.15 第 14 轮：CACHE_ROUTE 刷新频率是硬编码的，但**调它没有收益**（2026-11-17 04:45–05:20）

### 发现的旋钮

`cache_route_refresh()` 里刷新间隔是**硬编码常量**，不是环境变量：

```cpp
if (!prompt && cache_rt.calls++ % 16 != 0) return true;   // 每 16 次调用刷新一次
```

每次刷新要遍历所有层、每层 `n_exp` 个专家重建 `gate_bias_cr`，并每层做一次 H2D `memcpy` + `wait()`。
理论上间隔太短会浪费，太长会让加成过时（最多过时 16 个 token）。

### 诊断实验：把它改成「每次调用都刷新」

改 `% 16` → `% 1`，重编，同 prompt 集测（这是 16 倍刷新频率的最坏情况）：

| 刷新间隔 | 中位 | 说明 |
|---|---:|---|
| **16（原值）** | **24.22**（同轮恢复后复测） | 生产值 |
| 1（诊断） | **22.42** | −6.6% |

### 结论：不要动它

每 16 次刷新一次的**固定开销只有约 0.4%**（6.6% ÷ 16）。
所以：

- **拉长间隔**（32/64）最多只能省回这 0.4%——低于噪声，没有意义
- **缩短间隔**（1/4/8）已证明会掉速（−6.6% @ 1）

**刷新频率不是有价值的优化方向，保持 `% 16` 原值。** 代码已改回，
`git diff` 只剩 CACHE_ROUTE 补丁本身（+61/−4），生产复测 24.22 / e2e 23.20 与之前一致。

### 附带确认的一件事

这次满负荷刷新只掉 6.6%，反过来说明 **CACHE_ROUTE 的加成机制本身很轻**
（每 token 约 4 次刷新、只花 ~0.4%），它拿到的 +26% 是纯粹的命中率收益，不是开销换来的。

## 4.16 第 15 轮：**专家槽位（expert_slots）才是速度的真实变量**——顺带推翻两个假设（2026-11-17 05:23–05:28）

### 为什么翻出这条

核对官方历史时发现一个矛盾：`baseline-1117`（00:08）记 **引擎中位 23.4**，
比半小时后 `vram10-nodspark-final` 的 **16.25** 还高，而这中间没有记录任何配置改动。

翻原始 JSONL 后真相是对比方式错了：

| tag | `engine_decode_tok_s` 样本数 | 中位 | `expert_slots` |
|---|---:|---:|---:|
| baseline-1117 | **3** | 23.4 | **255** |
| vram10-nodspark-final | 10 | 16.25 | 635 |
| cacheRoute-window32-r11 | 12 | 25.6 | **1597** |
| restore-r14-verify | 12 | 25.1 | **1597** |

**结论一：`baseline-1117` 只有 3 个样本，中位数不可用，不能当基线。**
**结论二（更重要）：`expert_slots` 三次分别是 255 / 635 / 1597——这是每次启动引擎
重新放置专家后占到的显存槽位数，它是速度的真实变量，且不由人的配置直接控制。**

好在真正有效的对比都是同 slot（1597）下做的：

| 同 slot=1597 | 引擎中位 |
|---|---:|
| window 16 | 24.95 |
| **window 32** | 25.4 / 25.6 |

**这才是 window 32 的真实贡献（+1.8~2.6%，比早先报的 +3.7% 保守一些）。**

### 顺着 expert_slots 试了两件事，都被推翻

**① `DS4_ATTN_SLAB` 2048 → 0：完全没变化**

猜想 slab 占了本该给专家的显存。实测：`DS4_ATTN_SLAB=0` 后仍是
`experts 14.04 GB (1597 of 15360 in VRAM), 600 MiB free`——**一个字节都没变**。
slab 与专家分配是独立预算，此路不通。

**② `--vram-experts 1.0` → `1.5`：完全没变化**

| `--vram-experts` | 装入专家 | free |
|---|---:|---:|
| 1.0 | **1597** of 15360 | 600 MiB |
| 1.5 | **1597** of 15360 | 600 MiB |

**1.0 已经是「能放多少放多少」**，调高是空操作。

### 顺带把显存账算清了

| 项 | GB |
|---|---:|
| 权重 | 6.20 |
| 常驻专家 | 14.04 |
| caches | 0.38 |
| expert ring（208 slots × 10.23 MB） | 1.98 |
| free | 0.59 |
| **合计** | **23.19** |

Arc Pro B70 标称 32 GB，**缺口约 8.8 GB**。但这 8.8 GB 不是分配策略保守造成的——
`--vram-experts 1.5` 也拿不到，说明引擎看到的可用显存就是这些
（xe 驱动的可用 VRAM 通常少于标称，另有 UHD 770 共享内存等开销）。

### 本轮的有效结论

1. **别再拿 `baseline-1117` 的 23.4 当基线**（3 个样本、slot=255）
2. **`expert_slots` 是每次启动的随机放置结果**，跨启动比速度必须先比 slot 数
3. slab 和 vram-experts 的天花板都已确认，**加显存只能靠加卡**

## 4.17 第 16 轮：**专家放置是确定性的**——修正 §4.16 的“随机”判断（2026-11-17 05:28–05:36）

### 上一轮说错了什么

§4.16 我写「`expert_slots` 是每次启动重新放置后占到的槽位数、不由配置直接控制」，
暗示它像掷骰子。**这是错的。**

### 用引擎自带的诊断验证

`DS4_PLACE_HASH=1` 会打印一行放置哈希，源码注释就写着它的用途：
> debugging: which experts hold a VRAM slot, as one hash (**is the placement the same from run to run?**)

连续加载两次，结果：

```
ds4: placement hash ae82307afdced274
ds4: placement hash ae82307afdced274      ← 完全相同
```

**结论：专家放置是确定性的。** 同样的配置 + 同样的 pack，每次得到的放置完全一致，
`expert_slots` 也稳定在 1597。

### 那 255 / 635 / 1597 是怎么来的

是**配置变化**，不是随机：

| slots | 当时的配置 |
|---:|---|
| 255 | `--vram-experts` 更早的低值 |
| 635 | 中间值 |
| **1597** | **`--vram-experts 1.0`（当前生产）** |

所以「跨启动比速度要先比 slot 数」这条仍然成立（slot 数变了就没有可比性），
但**不需要担心它自己会变**——只要配置不变，它就是可复现的。
**生产速度因此是稳定的**：近期 4 次测量都是 slot=1597，引擎中位 25.1–25.6。

### 顺带发现的一个运维风险

服务是 `--lazy --idle-unload 3600`：**空闲 1 小时就卸载模型**，下次请求重新加载。
放置虽是确定性的，但**加载本身要读 118 GB**，期间速度会掉到 10–15 tok/s 直到 page cache 热起来。
（本轮实测卸载冷启后第一次预热中位仅 11.96 / 23.03，第二次才回到 23.96。）

**如果在意“随时可用就快”，应考虑把 `--idle-unload` 调大或关掉**；
代价是常驻内存与显卡。这是运维取舍，本轮未改动生产。

### 本轮生产复验

| 测量 | 中位 | 引擎中位 | e2e |
|---|---:|---:|---:|
| postrestore2 | 23.96 | — | — |
| placement-deterministic-r16（官方） | — | 25.2 | 22.97 |

与 §4.13 的 25.1–25.6 / 22.9–23.4 一致，配置未改。

## 4.18 第 17 轮：硬件层面实地审查——**机器上有三块卡，但引擎只能用一块**（2026-11-17 05:37–05:41）

前 16 轮的结论都建立在「手上只有一块 Arc、显存已满」这个前提上，但那都是从引擎日志推断的。
本轮直接查硬件。

### 机器上实际有三块 GPU

```
00:02.0  Intel Raptor Lake-S GT1 [UHD Graphics 770]      ← 核显
03:00.0  Intel Battlemage G31 [Arc Pro B70]              ← 当前在用的
0b:00.0  NVIDIA TU104 [GeForce RTX 2080]                 ← 一直在闲置
```

`nvidia-smi` 确认 **RTX 2080 有 8192 MiB 显存，仅用了 124 MiB**。

### 但这三块一块都加不进来，三条路各自的原因都查实了

**① RTX 2080：SYCL 后端根本看不见它**

```
sycl-ls 只列出：
  [opencl:gpu][opencl:2]   Intel Arc Pro B70
  [opencl:gpu][opencl:3]   Intel UHD Graphics 770
  [level_zero:gpu][level_zero:0]  Intel Arc Pro B70
  [level_zero:gpu][level_zero:1]  Intel UHD Graphics 770
```

**没有 NVIDIA 设备。** 要用它必须走 CUDA 后端（`src/dsv41/ds4_model.cu`），
而本机所有构建产物（`build-sycl`/`-jit`/`-tc`/`-tc2`）**全是 SYCL**，
且 SYCL 分支的 `ds4_model.dp.cpp` 已经和 `.cu` 分叉（见 §4.6）。等于要另做一次完整移植。

**② UHD 770 核显：能被 sycl-ls 看到，但引擎设备列表里没有它**

实测：

| 配置 | 结果 |
|---|---|
| `--gpus 0,1` | **崩**：`what(): invalid device id`（`dpct::select_device(d.id)`） |
| `--gpus 1` | **同样崩**：`invalid device id` |

`--gpus 1` 也报 invalid，直接证明**引擎只枚举到 1 个可用 GPU**——核显没进设备列表
（多半因为它是 `gpu` 而非 `gpu discrete`，或显存类型检查把它滤掉）。

**③ 加显存的第二条路（`--vram-experts` / slab）已在 §4.16 证伪**

### 本轮的有效结论

**「加第二块卡」这条建议在物理上不成立**：机器上确实有闲置的 RTX 2080 和一块核显，
但当前 SYCL 引擎一个都用不了。想让它们发挥作用，代价是：

- 用 RTX 2080 → 需要完整移植 CUDA 引擎（不是配置能解决）
- 用 UHD 770 → 需要改设备枚举，且核显本身算力远低于 Arc，只适合当专家仓库，
  还受共享内存带宽限制（DDR 与 CPU 车道抢同一份 67 GB/s）

**这解释了为什么 17 轮下来所有配置手段都撞墙**——不是配置不够巧，是可用的显存物理上就这么多。

## 4.19 第 17 轮事故复盘：**我把 Arc 驱动搞 wedge 了**（2026-11-17 05:37–06:05）

### 事故经过

为验证「能不能用核显 UHD 770 分担专家」，我用 `--gpus 1` / `--gpus 0,1` 直接启动引擎：

1. 引擎当场 `terminate called after throwing an instance of 'std::runtime_error'` / `what(): invalid device id`（`dpct::select_device(d.id)`）——**核显不在引擎的设备列表里**
2. 我用 `kill $P` 清理这些进程
3. 之后引擎再也起不来：`level_zero backend failed with error: 2147483646 (UR_RESULT_ERROR_UNKNOWN)`
4. **`sycl-ls` 里 Arc Pro B70 彻底消失**（只剩 UHD 770），`ttm` 内核线程一度卡 D 状态

**这是设备 wedge，只有重启机器能恢复。** 机器至今 `up 8 days`，Arc 仍未回来。

### 根因：我违反了两条自己记录过的规则

**规则一（2026-10-24 记忆里就有）**：绝不对正在跑的 GPU 作业发 SIGKILL/SIGTERM。
**规则二（本次才看清）**：单元文件里写着 `KillSignal=SIGINT`，注释是
> *the engine ignores SIGTERM; the wrapper's own shutdown path handles it*

也就是说，**我这 17 轮里每次用 `kill $P`（默认 SIGTERM）都没有真正停掉引擎**——
引擎忽略 SIGTERM，进程是被后续的超时/强杀结束的。这就是 wedge 的直接成因。

### 正确的停引擎方式（以后必须这样做）

```bash
# 唯一安全的方式：走 systemd，它用 SIGINT + wrapper 的关闭路径
systemctl --user stop dsv41.service

# 如果你用的是 /tmp/start_dsv41.sh 起的裸进程：
#   先发 SIGINT（不是 SIGTERM），并等它自己退出
kill -INT <pid>; while kill -0 <pid> 2>/dev/null; do sleep 2; done
#   ★ 绝不要 kill -9，绝不要在 GPU 作业进行中强杀
```

### 修掉的一个连带隐患

原来的 `dsv41.service` 只有 `Restart=always` + `RestartSec=5`，
默认 `StartLimitBurst=5 / StartLimitIntervalSec=10s`——**引擎快速失败时会在几十秒内被锁死，
之后再也不重启**（本次现场就是这样）。已改为：

```ini
StartLimitIntervalSec=0     # 不限次数，重启后 Arc 起得慢也能自己爬起来
RestartSec=20               # 原来 5s 太激进
```

备份：`/tmp/dsv41.service.bak-r18`。

### 恢复后要做的第一件事

```bash
systemctl --user start dsv41.service
```

配置与代码**全部完好**（已核对）：`CACHE_ROUTE=0.2,0.3`、`--window 32`、`--vram-experts 1.0`、
`--gpus 0`、SYCL 补丁 +61/−4。恢复到事故前的 **引擎中位 25.1 / e2e 22.97**。

### 本轮唯一的实质发现（代价很大）

`lspci` 显示机器上还有一块**闲置的 RTX 2080（8 GB）**，加上 UHD 770 核显，一度看起来是「白捡的显存」。
实地验证后：

| 设备 | 结论 |
|---|---|
| **RTX 2080** | `sycl-ls` **完全看不到 NVIDIA 设备**；要用它必须走 CUDA 后端（`ds4_model.cu`），而本机全是 SYCL 构建且两分支已分叉 |
| **UHD 770** | `--gpus 1` 直接崩溃，`invalid device id`——它不在引擎设备列表里 |

**「加第二块卡」在物理上不成立**，但我不该用这么鲁莽的方式去证明它。

## 4.20 第 22 轮：**CACHE_ROUTE 的质量实测——没有明显劣化**（2026-11-17 13:55–14:02）

### 先排除工具路线

`tools/quant_quality.py` 是仓库里正规的质量度量（teacher-forced top-1 一致率 + KL），
但它**在本 SYCL 移植版上跑不起来**：

| 它需要 | SYCL 引擎里 |
|---|---|
| `--expert-cache <N>` | **不存在**（只有 `--no-expert-cache`），引擎直接 `unknown option` |
| `--short-read` | **不存在**，`grep` 出现 0 次 |
| `STRATA_LOGPOS` / `STRATA_LOGPOS_TOPK` | **不存在**，`grep` 出现 0 次 |

这些是 CUDA 引擎的能力，SYCL 分支没有移植。所以精确的 KL/一致率**在本平台量不了**。

### 改用黑盒 A/B（这才是"答案会不会变"的直接证据）

写了 `tools/dsv41/bench/quality_ab.py`：同一批提示词、`temperature 0`、
固定 `max_tokens`，分别在 `STRATA_DS4_CACHE_ROUTE=0.2,0.3` 开着和关掉的两个引擎上生成，
逐字比对。两实例串行跑（共用一张卡）。

| 题目 | 结果 |
|---|---|
| What is 17 * 23? | **相同**（391，正确） |
| reverse a linked list (Python) | **相同** |
| Why is the sky blue? | 措辞不同、内容正确（sim 0.964） |
| Translate "quick brown fox…" to Chinese | **相同**（敏捷的棕色狐狸跳过了那只懒狗） |
| First five primes | **相同**（2, 3, 5, 7, 11） |
| Capital of Australia | **相同**（Canberra） |

**6 题中 5 题逐字相同，唯一差异是开放题的措辞。没有观察到质量退化。**

### 但必须说清楚这个结论的边界

- **样本只有 6 题、全是短答**。这能说明"没有明显劣化"，**不能**说明长任务、多轮、
  代码生成这些场景也不受影响。
- 上游 PR 自己报的是 top-1 一致率 93.2%、PPL +0.5% —— 与我们看到的
  "大多数答案不变、少数措辞变化"是**一致的**。
- 精细度量（KL、PPL）在本平台需要先移植 `--short-read` / `STRATA_LOGPOS`，成本不小。
  若将来要严评，那是一个独立任务。

### 结论

**CACHE_ROUTE 可以继续留在生产配置里。** 它带来的 +26% 速度没有以可观察的质量退化作代价。
若你之后在真实任务里发现输出变差，回退方式仍是删掉 `strata-server.json` 的
`env.STRATA_DS4_CACHE_ROUTE`。

## 4.21 第 23 轮：**真实 agent 负载实测——瓶颈不是 decode，是首字等待**（2026-11-17 14:41–14:46）

### 为什么必须补这一课

前 22 轮所有测速都用 **54–2269 token** 的输入。而真实 agent 用法是
**大上下文（几十 K）+ 长输出**。这两者的瓶颈分布可能完全不同，之前一直是盲区。

新工具：`tools/dsv41/bench/agent_load.py`（构造 ~50K token 的规则+代码+对话记录，
要求输出 1200+ 字符的工程报告；含预热，避免把磁盘读算进去）。

### 实测（生产配置，slot=1596）

| 输入 | 输出 | **decode** | prefill | 总耗时 |
|---|---|---|---|---|
| 26,489 token | 800 tok / 1741 字符 | 22.73 tok/s | 27.1 s | 62 s |
| **49,699 token** | 800 tok / **1670 字符** | **22.86 / 23.19 tok/s** | **47.7 s** | **82 s** |

### 结论一：decode 与上下文长度几乎无关

| 上下文 | decode |
|---|---|
| 54 token（短 prompt） | 23.5 |
| 26K | 22.73 |
| **50K** | **22.86** |

26K→50K 只变动 **+0.6%**，与短 prompt 的差是 −2.7%（噪声内）。
**这说明 decode 的瓶颈是每 token 都要付的专家读取，不随上下文增长——
与 §4.11 的关键路径分析完全一致。**

### 结论二（重要）：**首字等待占总耗时 58%**

50K 场景：prefill **47.7 s** + decode **34.5 s** = 82 s。
用户在 agent 里的体感，**接近六成时间是在等 prefill**。

### 结论三：**推翻我上一轮的一个判断**

§4.20 之前我写「大量 PR 的 +10~35% 都是 prompt 收益，对 decode 目标无意义」，
并据此把 #4635（SYCL IQ2_XXS int8）、#3248（SYCL prompt +10~35%）判为"不适用"。

**在真实 agent 负载下这个判断是错的**：

- decode 再优化 10%，82 s 里只省 ~3.4 s
- **prefill 优化 30%，82 s 里省 14.3 s**——对体感的价值是 decode 的四倍多

**所以 #4635 / #3248 / QSA XMX 一类 prefill 优化，对 agent 用户是有价值的，不该被划掉。**
（这不改变「40+ tok/s 单流 decode 不可达」的结论，只改变"该优化什么"的优先级。）

### 目标随之调整

原目标（单流 decode 40+）在物理上不可达（§4.11 三条证据）。
新目标改为：**按真实 agent 负载做端到端体验优化**——主攻 prefill/首字延迟，
同时保住 decode 不回退。基线即上表。

## 4.22 第 24 轮：**先把测量方法做对——提示复用把我的 A/B 全废了**

### 惨痛教训：之前的 prefill 对比**全部不可信**

我用 `agent_load.py` 测 `--prefill-chunk` 的 A/B，得到的数字是
14.5 / 17.6 / 16.7 / 22.2 / 17.7 / **253.1** / 60.0 / 19.8 秒——
**同一个配置能差 14 倍，说明测的根本不是 prefill。**

真相：引擎会**复用**上一份 prompt 的状态，后续请求只"读"了 1 个 token。
引擎日志里写得很清楚：

```
prompt 32196 tokens = 0 reused      <- 真的读了（prefill 真发生）
prompt 32196 tokens = 32195 reused  <- 只读了 1 个 token，前面全复用
```

`serve/server.py:476` 的正则 `prompt (?P<prompt>\d+) tokens = (?P<reused>\d+) reused`
是权威判据。**`reused > 0` 的每一次测量都必须丢弃。**

### 尝试过的错误解法（都失败，记下来别再试）

| 做法 | 结果 |
|---|---|
| 在 prompt **开头**加一个 nonce | ❌ 13796/13797 仍复用 |
| 在每个 block **末尾**加注释标记 | ❌ 21639/21640 仍复用 |
| 把唯一标识**织进正文**（替换变量名、文件名） | ❌ 12937/12938 仍复用 |
| 唯一 header 放在最前 + 固定正文 | ❌ 11946/11947 仍复用 |
| **每次请求重新生成整篇文档（每行都不同）** | ✅ **0 reused，三次三次成功** |

倒数第二行还暴露了我脚本自己的 bug：**`prompt` 只在循环外构造了一次，
三次请求发的是同一个字符串**。这也是复用的一部分原因。

### 现在的正确方法（`agent_load.py` 已修正）

```python
def fresh_prompt():                      # 每测量一次就重新生成
    header = "Session " + " ".join(uid(6) for _ in range(4))
    filler = "".join(rnd_line(i) for i in range(reps * 22))   # 每行都随机
    return header + BLOCK + filler + BLOCK + "\n" + TASK
```

并且**每次验收都要查 `reused`**：

```bash
grep -oE "prompt [0-9]+ tokens = [0-9]+ reused" serve-engine.log | tail -5
```

### 第一批可信的 prefill 数字

| 输入 | 耗时 | 速率 | reused |
|---|---|---|---|
| 32,133 token | 51.3 s | 626 tok/s | 0 ✅ |
| 32,269 token | 47.5 s | 679 tok/s | 0 ✅ |
| 32,206 token | 46.4 s | 694 tok/s | 0 ✅ |

**32K 输入的真实 prefill ≈ 47–51 s，速率 ≈ 626–694 tok/s。**

> 注：§4.21 里 50K 的 "prefill 47.7 s" 是**干净的一次**（那是新实例的第一个请求，
> 必然 `0 reused`），所以那个数仍然有效；但之后我在它上面做的所有 A/B 都无效。

## 4.23 第 25 轮：**可信的 50K operator 基线 + 自动化脚本失败的教训**

### 可信数字（生产配置 chunk=40960，均已验收 `0 reused`）

| 输入 token | prefill 耗时 | 速率 | reused |
|---|---|---|---|
| 49,753 | 54.5 s | 913 tok/s | **0** ✅ |
| 49,700 | 54.2 s | 917 tok/s | **0** ✅ |
| 136,707 | 251.5 s | 544 tok/s | **0** ✅ |
| 136,489 | 229.9 s | 594 tok/s | **0** ✅ |

**50K 输入首字延迟 ≈ 54 s（913–917 tok/s），两次几乎一致，可信。**
注意 136K 时速率掉到 544–594 tok/s——**上下文越长，prefill 越慢**，这是真规律。

### 自动化 A/B 脚本失败记录（`tools/dsv41/bench/prefill_ab.py`，**暂不可用**）

连续 5 个 bug，每次修一个又冒一个，两小时内零有效数据：

| # | 错误 | 正解 |
|---|---|---|
| 1 | 用 `urlopen(timeout=3600)` 等 warmup，引擎加载期不发数据，无限挂起 | warmup 要放后台线程，且**先发请求**才会起引擎 |
| 2 | 等 wrapper 的**子进程**出现——`--lazy` 下不发请求永远不会有 | 先发请求，引擎才起 |
| 3 | 用 `RSS > 50 GB` 判就绪 | 模型走 mmap，**实测 RSS 仅 9.7 GB**，阈值应为 5 GB |
| 4 | `--target-tokens 50000` 实际产出 136K | 随机填充行约 **26.4 token/行**，不是 164 |
| 5 | `pkill -TERM -f "prefill_ab.py"` 把自己的 shell 也匹配上，**自杀** | 用 pid 文件，别用宽泛的 `-f` |
| 6 | `systemd-run --scope ... bash -c "..."` 起来后 wrapper 在监听但**没有引擎子进程** | 未定位，改用逐条手工会话更可靠 |

**教训：一个每步都要起 95 GB 模型、等 1 分钟加载的流程，不适合写成一次性自动化脚本。
应改为手工分步、每步肉眼验收。** 脚本保留在树里但不作为结论依据。

### 下一步（手工步骤，每步验收）

1. `systemctl --user stop dsv41.service`，确认 0 引擎
2. 用 `setsid nohup` 起测试实例（记 pid），`--prefill-chunk` 换成目标值
3. **发一个请求**触发加载，`ps` 看到 `strata-dsv41` 且 RSS>5 GB 才算就绪
4. 连续发 3 个**全新 50K 文档**，每次查日志 `0 reused`
5. `kill -INT <引擎pid>` 停（**绝不 SIGKILL**），恢复生产

## 4.24 第 26 轮：**--prefill-chunk 的 A/B 结论——当前值 40960 已是最优**

### 权威验收方式（别忘了这一步）

引擎日志里的这一行才是判据，**`cached` 必须为 0**：

```
request prompt 49756 cached 0 output 2 prompt_read 122820 ms total 122926 ms prefill 405.1 tok/s
```

起实例时加 `STRATA_REQUEST_LINES=1` 才会有这行。

### 实测（全部 50K 输入，均已确认 cached=0）

| `--prefill-chunk` | 各次 prefill 耗时 | 中位 | 相对 40960 |
|---|---|---:|---:|
| **2048** | 136.7 / 122.5 / 122.8 s | **122.8 s** | **+126% 更慢** |
| **8192** | 93.7 / 91.8 / 91.1 s | **91.8 s** | **+69% 更慢** |
| **40960（当前生产）** | 54.5 / 54.2 s | **54.4 s** | 基准 |

**结论：chunk 越小越慢，当前生产值 40960 已是最优。prefill-chunk 调参这条路到此为止——不动它。**

### 为什么小 chunk 反而慢

每次 chunk 边界都要重新调度一轮专家（本机 13,763 个专家在 CPU 车道）。
chunk 从 40960 降到 2048 = **多 20 倍的调度轮次**，而每轮的固定开销吃掉了一切。
这与 §4.11 的结论一致：**这台机器的成本在"每 token 都要碰专家"，而不是在算力。**

### 本轮真正的收获：测量方法

见 §4.22 / §4.23。核心三条：
1. **`cached 0` 是唯一判据**，别看耗时猜
2. 每次请求必须是**全新文档**（每行随机，`agent_load.py` 的 `fresh_prompt()`）
3. 停引擎用 **`kill -INT <引擎pid>`**（实测 2 秒干净退出）；**SIGTERM 无效、SIGKILL 会 wedge**

## 4.25 第 27 轮：prefill 代码层候选全部证伪——**本机 prefill 已到现有代码的效率上限**

### 本轮测试（全部 50K 全新文档，日志确认 `cached 0`）

| 候选 | 配置 | 50K prefill | 对比基线 54.4 s |
|---|---|---|---|
| `STRATA_DS4_A_MB=32` | base slab 8→32 MB | 57.1 / 56.4 / 56.1 s | **+4%（噪声内，无收益）** |
| `DS4_COPY_PIN=1` | pin 住 CPU 车道 RAM，prefill DMA 原地进行 | 58.6 / 56.8 / 55.9 s | **+4%（噪声内，无收益）** |
| `DS4_COPY_PIN=1` **同进程连发 5 次** | 验证"收益只在第二个 prompt"假设 | 56.3 / 55.9 / 55.6 / 55.4 / 55.9 s | 第1→第4 仅 +1.6%，**假设证伪** |

**三个候选全部无收益，生产配置保持原样。**

### 为什么 `DS4_COPY_PIN` 没有预期效果

源码注释说 pin 能把 122 GB 的 staging 中转从 **6.8 GB/s** 提到 **24–28 GB/s**，理论上省十几秒。
但实测无效。可能的原因（**未验证**）：

1. 本机 PCIe 实测是 **9.5 GB/s**（`PCIe probe`），远低于注释里 24–28 GB/s 的平台；
   在这条更慢的链路上，staging 拷贝未必是主导项。
2. 注释的收益来自 **4x R9700 + 2.25bpw** 配置（GPU 持有 72% 专家）。
   我们 GPU 只持有 **10.4%**（1596/15360），prefill 的主要成本是 CPU 车道读 13763 个专家，
   而不是 RAM→staging 的那一段。

### 结论：prefill 的三条路都已封板

| 方向 | 结论 | 依据 |
|---|---|---|
| `--prefill-chunk` 调参 | **40960 最优** | 2048 慢 126%、8192 慢 69%（§4.24） |
| int8 / MMQ prompt 专家 | **本 pack 无可用路径** | 三条内核路只覆盖 IQ2_S/IQ3_*/Q2_K，不含 IQ2_XXS（UPSTREAM_PRS §五） |
| `A_MB` / `COPY_PIN` 等运行时开关 | **均无收益** | 本节实测 |

**50K 首字延迟 ≈ 54 秒（913 tok/s）是用现有代码能做到的水平。**
再往前需要换 pack 量化类型（重新量化成 IQ3_S/IQ2_S 才能吃到 int8），那是换模型文件级别的决策，
不是配置或小补丁能解决的。

## 4.26 第 28 轮：**发现——生产 pack 根本没有 MTP 权重，`--dspark on` 一直在空转**

### 怎么发现的

`/metrics` 里读到的硬数据：

```
engine.drafting = off
totals.drafts_offered = 0
totals.drafts_accepted = 0
```

配置里明明写着 `--dspark on`。顺着查下去：

1. `strata_control/drafting.py` 的 `engine_info` 只看 `--mtp` 参数 ——
   **那是另一个引擎（`strata`）的开关，DS4 引擎根本没有 `--mtp`**，所以 `/metrics` 显示 off 是**误报**，不能当作判据。
2. 真正的判据是 `drafts_offered = 0`，它来自引擎的 DONE 行。
3. 根因在 pack 的 `ds4.txt`：

| 文件 | dspark_block_size | markov_rank | n_routed_experts | top-k |
|---|---|---|---|---|
| **`dsv41-iq2xxs-pack-real`（当前生产）** | **0** | **0** | **0** | **0** |
| `dsv41-iq2xxs-pack-mtp` | 5 | 256 | 128 | 3 |
| `dsv41-iq2xxs-pack-mtp2` | 5 | 256 | 128 | 3 |

**生产 pack 的 dspark 参数全是 0 → `g.n_mtp = 0` → `--dspark on` 从头到尾是空转。**
decode 一直是纯单 token 前进，MTP 从未参与。

### 这是最干净的对照实验

`diff` 两个 pack 的 `ds4.txt`，**唯一差异就是那 5 行 dspark 参数**，其余完全相同。
换 pack 就是「无 MTP → 有 MTP」的单变量对比。

### 已知风险（未验证）

- `pack-mtp2` 用 `tensors.txt` 索引权重（指向 `/data/models/dsv41-uncensored-iq2xxs/*.gguf` + engram stub），
  而 `pack-real` 用 `profile.bin`；**两者加载路径不同，mtp2 能否正常加载未验证**。
- 历史记录里测过一次 `-mtp` pack：decode 18.93 → 16.45（**-13%**）。
  但那次是在 CACHE_ROUTE 之前、window 16 的旧配置下测的，**今天的环境已经完全不同**，值得重测。

### 4.26 续：**实测结果——MTP 接受率 100%，但 decode 反而慢 28%**

同一脚本（`/tmp/decode_ab.py`，6 题 × 256 token，含预热）、同机同时段对比：

| pack | MTP | decode 中位 | 范围 |
|---|---|---:|---|
| **`dsv41-iq2xxs-pack-real`（生产）** | ❌ 无（dspark 全 0） | **22.60** | 21.26–23.53 |
| **`dsv41-iq2xxs-pack-mtp2`** | ✅ 有 | **16.36** | 6.50–18.55 |

**mtp2 慢 27.6%。**

引擎侧证据（256 token 请求后读 `/metrics`）：

```
drafts_offered = 198
drafts_accepted = 198      ← 接受率 100%
output_tokens  = 260
decode_ms      = 12041.6   → 21.6 tok/s
```

**接受率是 100%，但速度还是慢。** 这说明瓶颈不在"猜得准不准"：

MTP 每轮要**验证 5 个 draft token**，每个都要走完整 40 层、每层 6 个专家。
本机 13,763 个专家在 **CPU 车道**上，车道是**带宽墙**，5 个 token 的验证要从内存
串行读约 5 倍的专家数据，批处理摊不动这个成本。接受的 draft 反而成了"多算的活"。

这与历史上的记录（18.93 → 16.45，−13%）**方向一致**，今天在 CACHE_ROUTE + window 32 的
配置下实测是 **−28%**。

### 结论

**MTP 在本机（专家大量在 CPU 车道、GPU 只持有 10.4%）是负收益，不要启用。**
只有当 GPU 能装下大部分专家时，验证 5 个 token 才是"摊薄"而不是"多读 5 倍"。

## 4.27 通宵轮：MTP 的 60ms 开销已定位到根因，**不是 bug，是 CPU 车道的结构性限制**

### 一、先扫了调参空间（全部实测，含预热，6 题 × 256 token）

| 配置 | decode 中位 | 接受率 | 对比基线 |
|---|---:|---:|---:|
| **base_prod（无 MTP）** | **22.02** | — | 基准 |
| mtp block=1, `DS4_DSPARK_CONF=0.5` | 19.77 | 82.1% | −10.2% |
| mtp block=1, conf=0.7 | 18.10 | 81.4% | −17.8% |
| mtp block=1, conf=0.9 | 18.18 | 82.6% | −17.4% |

**conf 阈值无效**：0.7/0.9 反而更差，接受率也没有提升（81–83%）。
**结论：MTP 的调参空间已经挖完，靠参数救不回来。**

### 二、60ms 的账

| 项目 | 数值 |
|---|---|
| 纯 decode 每 token | 43.7 ms |
| MTP block=1 每轮 | 104.2 ms |
| 每轮产出 | 1.855 token |
| T=2 的 verify | ≈ 87 ms（≈ 2 × 43.7） |
| drafter 开销 | ≈ 17 ms |

**verify 的 87ms 几乎精确等于两次串行单 token。** 所以设计上它没有额外损耗，
问题是**两次单 token 的费用不能合并**。

### 三、根因（源码定位）

`ds4_model.dp.cpp:13295` 起，专家按 token 聚合：

```cpp
for (int t = 0; t < T; ++t)
  for (int i = 0; i < l.k_exp; ++i)
    per[expert].push_back({t, i});          // 按专家聚合，同一专家只出现一次
...
st.experts += (int64_t) T * l.k_exp;         // 但计入的是 T × 6
st.cpu_experts += nslots;                    // 车道实际读的是去重后的 nslots
```

**GPU 驻留的那 1596 个专家（10.4%）按 `nvex` 去重处理，能共享；
而落到 CPU 车道的 13763 个专家（89.6%）走 `else` 分支，按 `ent_cap` 切块、每个 token 的行单独入队。**

MTP 的两个 token 路由通常不同（实测接受率 82% 只说明 draft 猜对了 token，
不代表两个位置的专家相同）。**两套专家就要两次读取，而 CPU 车道是带宽墙。**
想去重也去不了——本来就没有交集。

### 四、所以「让 T=2 并行」这个方向不成立

不是提交串行（`moe_gate_up` 已经是异步提交、只在中间 `wait_seq` 一次），
而是**两个 token 要读的专家集合基本不相交**，总字节数翻倍。
把两次提交改成一次批处理，读的字节数还是那些，**带宽墙不会因此变矮**。

### 五、MTP 在这台机器上成立的唯一条件

GPU 持有足够大比例的专家（社区那台 4×R9700 是 72%），
此时两 token 共享的专家能真正共享一次读取，验证才可能摊薄。
本机 GPU 只持有 **10.4%**，其余 89.6% 每次都要从内存读 —— 这条路在当前硬件上没有解。

### 六、结论

**MTP 不采用，生产继续用无 MTP 的 `pack-real`。** 这不是配置问题，是
「GPU 太小 / 专家太多」的结构问题。若将来换更小的专家集或更大的显卡（能装下
>50% 专家），`pack-mtp2` 值得重新评估——它已经验证过能正常工作、接受率 82–100%。

## 4.28 通宵轮（续）：`DS4_LANE_NOHELP=1` 在当前配置下**不复现历史收益**

历史文档 `DECODE_PCIE_PLACEMENT_2026-11-03.md` 记录过：

| env | decode | 车道等待 |
|---|---:|---:|
| 未设 | 22.93 tok/s | 10.62 ms |
| `DS4_LANE_NOHELP=1` | **24.46 tok/s** | **7.88 ms** |

本轮在**当前生产配置**（CACHE_ROUTE + window 32）下重测，两边都先预热、各测多次：

| 配置 | 中位 |
|---|---:|
| 生产（未设） base | 23.69 |
| 生产（未设） base2 | 23.43 |
| **`DS4_LANE_NOHELP=1`** | **23.99** |

**差值 0.3–0.56 tok/s，落在生产自身波动区间（23.43–23.69）内，无统计意义。**
11-03 那次 +6.7% 在今天的配置下**不复现**。

（源码注释也写明这个变量是 `Diagnosis only`，它让调用线程不参与车道批处理。
既然收益不复现，**不写进生产配置**。）

### 另一条：`DS4_EXP_2PHASE` 是死开关

生产 env 里有 `DS4_EXP_2PHASE=1` / `DS4_EXP_2PHASE_MINROWS=96`，
但 `grep -c DS4_EXP_2PHASE sycl/src/dsv41/ds4_model.dp.cpp` = **0**，引擎根本不读。
属于早前审计里"约 20 个被编译掉的开关"之一，删不删都不影响行为，但**看配置时不要被它误导**。

## 4.29 每 token 42.82ms 的完整构成与可重叠性分析

### 构成（4800 样本，稳定态）

| 类别 | 阶段 | ms | 占比 | 性质 |
|---|---|---:|---:|---|
| **GPU 计算** | attn proj (norm+q_a/kv) | 7.35 | 56.0% | 串行 kernel |
| | **down+post** | **7.07** | | 依赖车道 |
| | attn tail (o_fin+wo) | 6.70 | | 串行 kernel |
| | sparse attn | 2.05 | | 串行 kernel |
| | compressor+indexer | 0.82 | | 串行 kernel |
| **混合** | routing+shared | 6.83 | 26.6% | router 小 GEMM |
| | experts gate/up | 4.56 | | 驻留专家 |
| **CPU 车道** | cpu-lane wait | **7.32** | 17.1% | 纯 CPU，33.8 条目 × 0.217ms |
| 层间 | between layers | 0.13 | 0.3% | |

### 可重叠性：唯一的大机会

一层的依赖链：

```
attn proj → sparse attn → attn tail → routing → gate/up ⇄ CPU车道 → down+post
```

- CPU 车道 7.32ms **只与 gate/up 的 4.56ms 重叠**，**剩余 2.76ms 是纯等**
- 而**下一层的 attn proj（7.35ms）只依赖本层输出，不依赖车道结果**

**若让车道与下一层 attn 完全重叠：42.82 → 40.06 ms，23.4 → 26.9 tok/s（+13%）。**
这是唯一能在不大改内核的前提下拿到的显著收益，但需要跨层流水化，改动较大。

### 已证伪的两个"可简化"假设（记下来别再试）

**① `down+post` 里的 `s->memcpy(d.pre, d.f_pre, T*8*4)` 是同步拷贝、每次 32 字节**
→ **证伪**。DPCT 注释（`DPCT1124:534`）说明 `cudaMemcpyAsync` 被迁移成了**异步** memcpy API，
`dpct::queue_ptr::memcpy` 本身是异步入队的，不会同步等待。这条没有收益。

**② `down+post` 里的 `allreduce` 在单卡是多余开销**
→ **证伪**。代码是 `if (nm > 1) allreduce(...)`，而 `nm` 初值 1，
只有多卡 group（`groups[gi].mem.size()`）才 >1。**单卡根本不执行。**

所以 `down+post` 的 7.07ms 是**真实的 GPU 计算**（`hc_post_kernel` + moe_down，
0.177ms/层），不是可省的调度开销。

## 4.30 `--cpu-threads` 与 engram 两项排查（均无收益）

### `--cpu-threads`（车道线程数）

引擎自动选择时进程有 **62 个线程**（32 逻辑核，存在超订嫌疑）。显式指定对照：

| 配置 | decode 中位 |
|---|---:|
| 自动（生产，基线） | 22.6–23.7 |
| `--cpu-threads 24` | **12.16**（−46%，明显劣化） |
| `--cpu-threads 32` | **22.37**（与基线相当） |

**结论：线程数不是瓶颈，引擎自动选择已经是合理配置，不需要显式指定。**
`24` 明显更差（车道算力不足）；`32` 与自动持平。**这条不再深挖。**

### engram 的逐 token memcpy 循环

`attn proj` 段里 `l.eg >= 0` 时有两个 `for (t=0; t<T; ++t)` 的 `s->memcpy`，
看起来像可疑的逐 token 串行拷贝。但引擎自己的剖析里：

```
ds4 prof  engram   4.8 ms   0.2%
```

**engram 只占 0.2%，不是瓶颈。** 且这些 memcpy 与 `down+post` 那处一样是
DPCT 迁移后的**异步** memcpy。**这条也不深挖。**

### 4.29 续：down+post 三部分全部核实完毕

`down+post` 每层 0.19ms（40 层 7.07ms），代码只有三件事，逐一核实：

```cpp
if (nm > 1) allreduce(...);                      // ① 单卡 nm==1，不执行
dump_sub(...)  // 三条调试 dump，DS4_PROF 关闭时是空操作
hc_post(d.moe_out, d.h, d.f_post, d.f_comb, D, H, T, d.h2, s);   // ② GPU kernel
std::swap(d.h, d.h2);
tmark(3);
CK(s->memcpy(d.pre, d.f_pre, T*8*4));            // ③ 32 字节，异步
prof_mark(d, 5);
```

**③ `hc_post_kernel` 的实际计算量很小**：

```cpp
if (i >= dim * hc) return;
const int k = i / dim, e = i - k * dim;
float a = post[t*8 + k] * y[t*dim + e];
for (int j = 0; j < hc; ++j) a += comb[t*64 + j*hc + k] * res[j*dim + e];
out[t*hc*dim + i] = a;
```

dim=5120、hc=8 → 40960 个元素、每个元素 8 次乘加。**这是极小的 kernel**，
0.19ms/层里主要是 `moe_down` 的矩阵乘（占大头）加上 kernel 启动开销。

**结论：down+post 没有可省的部分。** 三部分全部核实：①不执行 ②必要计算 ③异步。
这条主线到此为止，**没有任何优化空间**。

## 4.31 **推翻 4.29/4.30 的「+13% 跨层流水化」结论**：重叠本来就有

### 之前的错误推理

看到代码顺序是 `moe_gate_up → wait_seq → moe_down`，而 `cpu_experts` 在更早的位置，
就推断「gate/up 排在车道之后，GPU 空闲等车道」，得出「把 gate/up 提前能拿 +13%」。

### 推翻它的证据：`wait_seq` 是**设备端自旋 kernel**

`ds4_kernels.dp.cpp`：

```cpp
void wait_seq_kernel(const unsigned* seq_ptr, unsigned seq, int spins_max, int cached) {
    for (int spins = 0; (cached ? *(volatile const unsigned*) seq_ptr : ds4_sys_load(seq_ptr)) != seq; ++spins)
        if (spins > spins_max) break;
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
}
```

- 它**不是**主机阻塞，而是**提交到 GPU 队列的一个自旋 kernel**
- 注释写明：*"the lane's answer is seen ~1 ms in"*，且这是**有界自旋**（防死锁）

### 真实时序

```
GPU: [gate/up 计算] → [wait_seq 在 GPU 上自旋等车道] → [down 计算]
CPU:                      [cpu_experts 车道计算]
```

**GPU 算完 gate/up 后自旋，CPU 车道在同一时间跑，两者本来就是并行的。**

`cpu-lane wait 7.32ms` 是**主机侧统计的**（主机在某处等设备），不是 GPU 空转。
GPU 侧的重叠**引擎早就做了**。

### 结论

- 把 `moe_gate_up` 提前到 `cpu_experts` 之前提交，**不会有任何收益**（它已经并行）
- 4.29 算的「42.82 → 40.06ms，+13%」**作废**
- **没有做这个改动**（读清了 `wait_seq` 的实现才避免了一次无用且高风险的修改）

### 现在的真实处境

把 `cpu-lane wait` 与 GPU 的关系理清后，**decode 的 42.82ms 里已经不存在"软件可以抠出来的空闲"**：
GPU 计算、CPU 车道自旋重叠、必要的 kernel 都已在跑。剩余空间只在
「能不能算得更少 / 读得更少」，而这受限于 1596/15360 的显存比例。

**今晚到此为止，不再制造虚假希望。**

### 4.29 续二：`dump_sub` 也是空操作（down+post 第四个可疑点排除）

`down+post` 段里三条调试 dump：

```cpp
dump_sub(d, "sh_out", ...);  dump_sub(d, "ed", ...);  dump_sub(d, "moe_out", ...);
```

`dump_sub` 第一行：

```cpp
if (!dump_s_on(il) || !dump_s_name(name)) return;
```

而 `dump_s_on` 第一行：

```cpp
if (dump_s == nullptr) return false;      // 生产未设 DS4_DUMP_S
```

**`dump_s == nullptr` → 三条 dump 立即返回，零开销。**

至此 `down+post` 的**四个**可疑点全部核实完毕：
| # | 可疑点 | 结论 |
|---|---|---|
| ① | `allreduce` | 单卡 `nm==1`，不执行 |
| ② | `hc_post` | 必要计算（dim=5120 × hc=8，极小 kernel，倒在 moe_down 上） |
| ③ | `memcpy(d.pre, d.f_pre, 32B)` | 异步（DPCT1124） |
| ④ | 三条 `dump_sub` | `dump_s==nullptr`，立即返回 |

**down+post 没有任何可省的部分。这条主线彻底完结。**

### 4.32 `routing+shared`（6.83ms）四个组成部分全部核实

```cpp
for (a = 1; lead && a <= std::min(2, ahead_mode); ++a) {   // ① 前瞻路由
    gemv_f32(nx->gate_w, d.x, ...);  route_ahead(...);
}
route_publish(...);                                         // ② 发布路由
mv(s1, s3) → swiglu → mv(s2)                                // ③ shared expert
// ④ 背压（在这段之前）
```

| # | 组成 | 核实结果 |
|---|---|---|
| ① | 前瞻路由 `route_ahead` | **不执行**：生产 `DS4_AHEAD=0` → `ahead_mode=0` → `a <= min(2,0) = 0` 不成立，循环体为空 |
| ② | `route_publish` | 必要计算（router + 发布 plan） |
| ③ | shared expert（3 次 `mv` + `swiglu`） | 真实 GPU 计算，每层必跑 |
| ④ | 车道背压 `lane_bp` | **正常运行零开销**：只在车道落后**整整一圈**（`kRing = 64` 个请求）时才等；代码注释记录了不设它会导致请求丢失（"waiting 200 ms for request 10335 in slot 31"） |

**结论：`routing+shared` 也没有可省的部分。** shared expert 是每层必算的稠密部分，
router 是必要的，前瞻已关，背压是正确性保证。

### 至此，42.82ms 里**每一个阶段**都做了逐项核实

| 阶段 | ms | 核实结论 |
|---|---:|---|
| attn proj | 7.35 | 必要 GEMM（norm + q_a/kv 投影） |
| cpu-lane wait | 7.32 | GPU 端自旋等车道，**已与 CPU 并行**；89.6% 专家不在显存导致 |
| down+post | 7.07 | 四部分组成全部排除（allreduce / hc_post / memcpy / dump_sub） |
| routing+shared | 6.83 | 四部分组成全部排除（前瞻 / publish / shared / 背压） |
| attn tail | 6.70 | 必要 GEMM（o_fin + wo） |
| experts gate/up | 4.56 | 真实 GPU 专家计算 |
| sparse attn | 2.05 | 必要 |
| compressor+indexer | 0.82 | 必要（DS4_YOCO_KEEP 影响的是 prefill，非 decode） |
| between layers | 0.13 | 忽略 |

**没有任何一项是调试代码、冗余同步或可跳过的优化残留。**
