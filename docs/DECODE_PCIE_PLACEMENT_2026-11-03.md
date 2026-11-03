# dsv41 解码：PCIe 双通道实测否决 + 专家放置规则实测收益（2026-11-03 晚）

承接 `docs/DECODE_HANDOVER.md` §3.4 的验证顺序。本文只写**实测**，每条都附命令与原始数字。
所有解码数字来自引擎自报（`decode: N tokens in X ms`）与 `DS4_PROF` 阶段表，短上下文用 CLI 直跑
（16-token 提示，`--n 128/256`），长上下文用 server + 45K 提示。

## 0. 结论（先看这个）

| # | 命题 | 结果 | 判定 |
|---|---|---|---|
| 1 | §3.2「CPU 车道 + PCIe→VRAM 双通道能把 38 GB/s 抬到 73」 | PCIe 在本引擎路径里只有 **≈6 GB/s**（单队列、每专家一次 memcpy、与计算同队列串行），把专家全交给它 → **2.9–3.2 tok/s** | ❌ **作废** |
| 2 | §2.2 第 3/4 条还悬着的「38 GB/s 是带宽还是主机份额」 | `DS4_LANE_NOHELP=1`（主机线程不参与车道）**更快**（24.46 vs 22.93 tok/s，车道等待 7.9 vs 10.6 ms） | 主机份额不是瓶颈，车道自身的池就够 |
| 3 | §3.1「每 token 216 个专家不驻留、车道 1.6 GB/42 ms」 | 实测车道 **21 个专家/token**（5489/61200 = 9.0%），不是 216 | 数字口径要用这个 |
| 4 | §3.3 专家分布规则 | 用解码 trace 造 profile 后车道专家 **5489 → 2147（−61%）**，解码 **25.9 → 26.8 tok/s（+3.5%）** | ✅ 有效但小 |
| 5 | `DS4_HEAT_BUDGET=1`（跨层背包重分配） | 车道专家再降到 1668（−70%），但解码 26.59 ≈ profile 的 26.79（噪声内） | 无额外收益，不开 |

## 1. 实验一：PCIe 通道到底有多快（否决 §3.2）

`DS4_DECODE_GPU=1` 是本仓已有的「专家经 PCIe 搬进 ring、由设备算」路径
（`ds4_model.dp.cpp` `decode_gpu_stage/kick`）：服务线程把每个专家的三块 memcpy 进 pinned staging，
主机侧再 `s->memcpy` 进 ring slot 并改 plan 行。生产配置是 `--ssd-cache 0`，该路径**默认关**。

同一二进制、同一 prompt、只差一个 env（16-token 提示，`--n 128`）：

| 跑次 | env | 解码 | ms/token | 车道专家 | `experts gate/up` |
|---|---|---:|---:|---:|---:|
| base1 | — | 22.93 tok/s | 43.99 | 4499/30480 (14.8%) | 4.94 ms |
| **gpu1** | `DS4_DECODE_GPU=1` | **2.94 tok/s** | **338.23** | 0 | **309.95 ms** |
| **gpu2** | `DS4_DECODE_GPU=1` | **3.16 tok/s** | **314.41** | 0 | **286.08 ms** |
| base2 | — | 24.28 tok/s | 41.19 | — | 5.04 ms |

换算：240 个专家/token × ≈8.4 MB ≈ **2.0 GB/token**，314–338 ms → **≈6.0–6.4 GB/s**。
这就是「一次 memcpy 一个专家、全在 in-order 计算队列上」的真实速率（与文档里的单队列探针 9.5 GB/s 同量级）。

**为什么这不是「换更深队列就能救」**：即使按 hotpin 深队列实测的 35 GB/s 算，2.0 GB/token 也要 **57 ms**，
已经比现在的整 token 37 ms 更长；而 CPU 车道读同样字节只要 ≈10 ms（21 个专家 × 0.3 ms 里含读+算）。
两条通道**不是「38+35」相加**——PCIe 侧 DMA 的源仍是同一块主机内存，主机带宽并不因此变宽。
§3.2 的算式把「主机内存读」和「PCIe 传输」当成两条独立带宽，这一点在 B70 上是错的。

判据（文档 §3.4 步 1 的写法）：PCIe 不是「接近饱和所以别用」，而是**用它更慢 8 倍**，所以 3.2 作废，
直接进 3.3。

## 2. 实验二：`DS4_LANE_NOHELP`（补上 §2.2 第 3/4 条的解释）

| env | 解码 | ms/token | 车道等待 |
|---|---:|---:|---:|
| — | 22.93 tok/s | 43.99 | 10.62 ms |
| `DS4_LANE_NOHELP=1` | **24.46 tok/s** | 40.99 | 7.88 ms |

主机线程不帮忙反而更快 → 车道的吞吐来自它自己的池；「38 GB/s」不是主机份额造成的假象，
也不是靠加线程能改善的。§2.2 第 3/4 条到此闭合：**车道是它自己那条路径的带宽/延迟，换核数无用**。

## 3. 实验三：专家放置规则（§3.3）

### 3.1 先看真实的解码路由有多尖

`DS4_TRACE` 抓 256 个解码 token 的路由（10240 条记录，65040 次挑选）后离线算（`/tmp/prof_from_trace.py`）：

| 放置方式 | 预测命中 | 车道占比 |
|---|---:|---:|
| 无 profile（按 index 放 0..39） | **10.9%** | 89.1% |
| 每层 top-40（profile 热度序） | **97.3%** | 2.7% |
| 跨层背包（`DS4_HEAT_BUDGET`） | 97.7% | 2.3% |

结论：**解码路由比预填充尖得多**——每层 384 个专家里前 40 个就吃掉 97%。§3.3 里「单层内不尖锐」的
结论来自预填充，对解码不成立。

### 3.2 A/B（n=256，每配置两次，只认后一次）

| 跑次 | 配置 | 解码 | ms/token | 车道专家 | swaps |
|---|---|---:|---:|---:|---:|
| ctrl | 生产配置 | 25.89 tok/s | 37.29 | 5489/61200 (9.0%) | 716 |
| **prof** | + `--expert-profile`（本 trace） | **26.79 tok/s** | **36.21** | **2147 (3.5%)** | 273 |
| profh | prof + `DS4_HEAT_BUDGET=1` | 26.59 | — | 1668 (2.7%) | 219 |
| prof2 | prof 复跑 | 26.68 | 36.32 | 1874 (3.1%) | 208 |
| ctrl2 | 生产配置复跑 | 25.49 tok/s | 37.91 | 5348 (8.7%) | 714 |

**+3.5~4% 解码，车道专家降到 1/2.5，换入换出从 716 降到 ~250。** 收益小于「车道专家少了 61%」的原因是：
车道的计算有相当一部分与同层 GPU 工作重叠，只有尾巴暴露成 `cpu-lane wait`（5.1 → 4.0 ms）。

### 3.3 怎么在生产用上

生产 `strata-server.json` 的 args 里没有 profile。加两行即可（serve 模式会持续学习并在退出/每 N 分钟写盘）：

```
--expert-profile <pack>/profile.bin --expert-profile-save <pack>/profile.bin --expert-profile-save-every 10
```

首轮冷启动会边跑边学（车道专家数会从 ~9% 降到 ~3.5%），之后每次启动直接吃学到的排名。

## 4. 现在解码的钱花在哪（短上下文，n=256，`DS4_PROF` 每 token）

| 阶段 | ms | 说明 |
|---|---:|---|
| attn proj (norm+q_a/kv) | 6.82 | m=1 的瘦 GEMM，权重读不满带宽 |
| attn tail (o_fin+wo) | 6.48 | 同上 |
| routing + shared | 5.67 | gate GEMV + route_publish + shared expert 三发 |
| experts gate/up | 5.45 | 6 专家 × m=1 |
| cpu-lane wait | 4.10 | 设备自旋等车道（profile 后） |
| down + post | 4.99 | |
| sparse attn | 1.89 | |
| compressor + indexer | 0.80 | |

合计 ≈36.3 ms/token。GPU 在单 token 解码里接近满忙（见 `docs/MTP_STATUS_2026-11-01.md` §二十一），
所以剩下的空间只有「同样的字节用更少的 GPU 时间」——即 m=1 的效率，或者一次喂多个 token（MTP 窗口路径
实测天花板 24.9 tok/s，等于白干）。

## 5. 短上下文的钱花在哪之后：下一步（按性价比）

1. **把 profile 进生产并用长上下文验收**（本文的 45K 数字见 §6）——零代码，收益确定。
2. **`routing + shared` 5.7 ms**：shared expert 的权重读只值 ~0.08 ms（MTP 文档的账），这一格是唯一
   「确定还有收益」的软件项（~5%）：把 gate GEMV + route_publish + shared 的 3 次派发合成 1 次。
3. **m=1 的瘦 GEMM**（attn proj + attn tail ≈13.3 ms，36%）：要么合并 layer 的 kernel，要么换掉
   单行 GEMV 的 tiling。这是真正的 2× 级空间，但要动内核。
4. 不再碰：PCIe 双通道（§1 否决）、MTP 窗口（天花板=基线）、加线程（§2）。

## 6. 长上下文（62,289-token 提示，server API，128 token 解码）

协议同 `tools/overnight/ab2ph_clean.py`：每配置两次，只认后一次（热），每次请求带唯一 nonce。

| 跑次 | 配置 | 预填充 | 解码 | 车道占比 |
|---|---|---:|---:|---:|
| base-warm | 生产配置 | 64,740 ms (962 tok/s) | 64 tok in 5,086 ms = 12.58 tok/s | 0.1% |
| **base-hot** | 生产配置 | 64,137 ms (971.5 tok/s) | **64 tok in 3,593 ms = 17.81 tok/s（56 ms/token）** | 0.2% |
| prof-warm | + profile（同工作负载学到） | 64,951 ms | 64 tok in 87,321 ms = **0.73 tok/s** | 0.1% |
| prof-hot | 同上 | 64,117 ms | 64 tok in 4,480 ms = 14.29 tok/s | 0.2% |
| store-warm | + `--ssd-cache 16`（RAM store） | 65,735 ms | 64 tok in 16,372 ms = 3.91 tok/s | 0.1% |
| store-hot | 同上 | 106,085 ms | 64 tok in 42,919 ms = 1.49 tok/s | 0.2% |

**结论一：长上下文里 CPU 车道几乎不出场（0.2% ≈ 0.5 个专家/token），profile 无从发挥。**
62K 的 trace 里每层 top-40 只覆盖 76.6%（短上下文是 97.4%）——解码路由随上下文变宽，
但运行期的自适应换入仍把命中率顶到 99.8%，所以放置规则在长上下文上不是杠杆。

**结论二（更重要）：长上下文的解码时间被「冷专家读盘」主导，而且是**方差**主导。**
62K 预填充要把 118 GB 专家流一遍，page cache 被冲干净；之后解码每 token 只缺 0.5 个专家，
但每个冷专家要 ~1 s（`cpu-lane wait` 的累计平均在坏跑次里是 **1328 ms/token**，好跑次 36 ms）。
这解释了生产日志里那个飘忽的「27–33 ms cpu-lane wait」，也解释了为什么九轮优化都在噪声里打转。

**结论三：`--ssd-cache`（RAM store）在这台机器上是负收益**（3.9 → 1.5 tok/s，预填充也退化到 106 s）：
12.1 GB 的 store 只装 1557 个专家，而它挤占的正是页面缓存本来就装着的热专家（当时只剩 3 GB free）。

### 6.1 一条方法论修正（会坑后面所有人）

`DS4_PROF` 的 per-token 阶段表是**引擎生命周期内的累计平均**，不是单次请求的。A/B 里如果前一次跑次很慢
（本例 87 s / 64 token），它的坏数字会一直摊在后一次的表里（prof-hot 表里 `cpu-lane wait 793 ms` 而它
自己只跑了 4.5 s）。**A/B 只认引擎自报的 `N generated in X ms (Y tok/s)`**，阶段表只用来在单次干净跑次里看结构。

## 7. 长上下文真正该做的事（下一轮）

1. **把「每 token 的冷专家读」变成预取或预算**：现在 0.5 个专家/token × 1 s 就能吃掉整个 token 的时间预算。
   可选：按 profile 的热度把每层前 N 个专家**常驻 RAM**（不是 store，是 mmap 常驻），或者给车道加
   「每 token 冷读上限」，超了就退化成用邻居近似（需精度验证）。
2. **`routing + shared` 7.0 ms / token（长上下文）**：三层派发（gate GEMV → route_publish → shared expert
   gate/up → swiglu → down）合成一到两次，是文档 `MTP_STATUS` 里也点名的「确定还有收益的软件项」。
3. 短上下文侧可以叠加：profile（+3.5~4%）进生产配置。

## 8. 62K 复核（干净协议：每配置 3 次请求，r1 付首轮预填充，只认 r2/r3）

| 配置 | r2 | r3 | 均值 | 相对基线 |
|---|---:|---:|---:|---:|
| 生产配置 | 17.51 | 17.72 | 17.62 tok/s | — |
| `DS4_AHEAD=1`（下一层专家预取） | 16.93 | 17.29 | 17.11 tok/s | **−2.9%** |
| `+ --expert-profile` | 17.84 | 18.15 | **17.99 tok/s** | **+2.1%** |

- 所有配置的 **r1 都是 ~12.5 tok/s**（64 token 比 r2/r3 多花 ≈1.5 s ≈ **23 ms/token**），
  这就是 §6 说的「冷专家读盘尾巴」，而且**每次预填充之后都会重来一遍**——真实用户的长请求正好吃这一口。
- `DS4_AHEAD=1` 无效：它只是 `madvise` 预取到 page cache，而一次冷读要 ~1 s，提前一层（~1 ms）根本藏不住。
- 上一轮那个 0.73 tok/s 的异常跑次**没有复现**（这次 prof 配置 r1 就有 14.14 tok/s），判定为当时 DS4_TRACE +
  上一次 store 实验留下的内存压力造成的伪影。

## 9. 已上线（2026-11-03 20:35）

生产 `strata-server.json` 加了：

```
--expert-profile /data/models/dsv41-iq2xxs-pack-real/profile.bin
```

- `profile.bin` = 62K 解码 trace（254 个 token、60,960 次挑选）算出的每层热度（40×384 uint32，61,440 B）。
- 原配置备份在 `strata-server.json.bak-20261103`；服务已重启并实测通过一次请求（引擎命令行确认带该参数）。
- 复核：短上下文 25.9 → 26.8 tok/s（+3.5%），62K 17.62 → 17.99 tok/s（+2.1%），四次跑次全部不劣于基线。

## 10. 又否掉一条：`--mmap-experts off`（专家复制进 RAM，抗 page cache 淘汰）

假设：62K 预填充把 page cache 冲掉，解码的冷专家从盘上读 ~1 s；把 118.4 GB 专家复制进**不可淘汰的匿名内存**
应该能消掉这条尾巴。实测（同一 3 次请求协议，只认 64-token 那一次的主解码）：

| 配置 | 第 1 次 | 第 2 次 | 第 3 次 |
|---|---:|---:|---:|
| 生产配置（`auto`） | 12.53 | 17.51 | 17.72 |
| `--mmap-experts off` | 13.33 | **13.21** | **13.60** |

**更慢（−24%）**：复制确实用掉 118.4 GB（载入 +32.7 s），但剩下的可用内存只够装下专家，
**稠密权重（attention/shared，每 token 都要读的那 1 GB）被挤出 page cache**，于是 attn proj / attn tail 从盘上读——
用一个更大的损失换掉了一个小损失。判定：**不开**，生产继续 `--mmap-experts auto`。

## 11. 本轮净结果

| 项 | 结论 | 状态 |
|---|---|---|
| PCIe 双通道（§3.2） | 6 GB/s，2.9 tok/s | ❌ 否决 |
| `DS4_AHEAD=1` 下一层预取 | −3%（提前一层藏不住 1 s 的冷读） | ❌ 否决 |
| `--mmap-experts off` | −24%（挤掉稠密权重的 page cache） | ❌ 否决 |
| `--ssd-cache 16` RAM store | 1.5–3.9 tok/s（内存压力） | ❌ 否决 |
| `DS4_HEAT_BUDGET=1` | 车道专家更少但速度不变 | ⏸ 不开 |
| **`--expert-profile`（解码热度放置）** | 短上下文 +3.5%，62K +2.1%，四次跑次不劣于基线 | ✅ **已进生产** |

剩下真正没试过的只有一件事：**每层 m=1 的瘦 GEMM 效率**（短上下文 36 ms/token 里 attn proj 6.8 + attn tail 6.5
+ routing/shared 5.7 + experts 5.5 + down/post 5.0），要么融合派发、要么换 tiling；这是唯一还可能 2× 的地方，
但必须动内核。

### 9.1 生产端复核（20:57，真实 62K 请求走 8160）

```
prompt 62289 tokens = 0 reused + 62289 read in 63925 ms (974.4 tok/s), 32 generated in 2551 ms (12.54 tok/s)
prompt 62338 tokens = 62321 reused + 17 read in 492 ms (34.6 tok/s), 15 generated in 877 ms (17.10 tok/s)
```

引擎命令行确认带 `--expert-profile /data/models/dsv41-iq2xxs-pack-real/profile.bin`；预填充 974 tok/s 与基线一致，
解码 12.54（首轮冷）/17.10（续轮）与 A/B 的 12.5/17.8 同档。**上线无回归。**

