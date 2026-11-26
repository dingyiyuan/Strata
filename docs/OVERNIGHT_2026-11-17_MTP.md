# 通宵记录 2026-11-17 22:05 → 22:45：MTP 全面验证

## 一句话结论

**MTP 在本机（GPU 只装 10.4% 专家）是负收益，已在源码层面定位原因；生产配置保持不动。**

## 一、最重要的发现：生产 pack 从来没有 MTP 权重

`dsv41-iq2xxs-pack-real/ds4.txt`：

```
dspark_block_size 0 / dspark_markov_rank 0 / dspark_n_routed_experts 0
dspark_num_experts_per_tok 0 / dspark_noise_token_id 0
```

配置里写着 `--dspark on`，但 5 个 dspark 参数全是 0 → `n_mtp = 0` → **空转**。
`/metrics` 的 `drafts_offered = 0` 是硬证据。

> 顺带澄清一个坑：`/metrics` 的 `engine.drafting = off` 是**误报**——
> `strata_control/drafting.py` 只认 `--mtp` 参数，而 DS4 引擎根本没有这个参数（只有 `--dspark`）。
> **判断 MTP 是否生效，只看 `drafts_offered`。**

## 二、实测：MTP 能跑，接受率高，但更慢

| 配置 | decode 中位 | 接受率 | 对比无 MTP |
|---|---:|---:|---:|
| **无 MTP（生产 pack-real）** | **22.02 / 22.60** | — | 基准 |
| mtp2 block=5 | 16.36 | **100%** | −28% |
| mtp2 block=1 | 18.45 | 85.5% | −18% |
| mtp2 block=1 conf=0.5 | 19.77 | 82.1% | −10% |
| mtp2 block=1 conf=0.7 | 18.10 | 81.4% | −18% |
| mtp2 block=1 conf=0.9 | 18.18 | 82.6% | −17% |

- **`--dspark-block` 从 5 降到 1 确实改善 +12.8%** —— "验证 token 越少越好"这个直觉是对的
- **`DS4_DSPARK_CONF` 阈值无效**（0.7/0.9 反而更差，接受率没提升）
- **即便最优配置，仍比无 MTP 慢 10%**

## 三、为什么：两个 token 的专家集合基本不相交

`ds4_model.dp.cpp:13295`：

```cpp
for (t=0..T) for (i=0..k_exp) per[expert].push_back({t,i});   // 按专家聚合
st.experts     += (int64_t) T * l.k_exp;                      // 计入 T × 6
st.cpu_experts += nslots;                                      // 车道读去重后的
```

- **GPU 驻留的 1596 个专家（10.4%）**：按 `nvex` 去重，两个 token 共享的专家只读一次
- **CPU 车道的 13763 个专家（89.6%）**：按 `ent_cap` 切块，**每个 token 的行单独入队**

两个 token 路由不同 → 两套专家 → 两次读取。**车道是带宽墙，读两遍就是两遍的钱。**

实测账：

| 项目 | 数值 |
|---|---|
| 纯 decode | 43.7 ms/token |
| MTP 每轮 | 104.2 ms，产 1.855 token |
| 其中 verify | ≈ 87 ms ≈ **2 × 43.7** |
| drafter | ≈ 17 ms |

**verify 几乎精确等于两次串行单 token。** 提交本来就是异步的（两次 `moe_gate_up`
之间只 `wait_seq` 一次），所以「让 T=2 并行」不成立——改成批处理读的字节数不变，
带宽墙不会变矮。

## 四、MTP 成立的唯一条件

GPU 能装下足够大比例的专家（社区那台 4×R9700 是 **72%**），两 token 共享的专家
才能真正共享一次读取。本机 **10.4%**，这条路在当前硬件上无解。

## 五、顺带验证的三条历史线索（全部否掉）

| 线索 | 来源 | 结果 |
|---|---|---|
| `DS4_LANE_NOHELP=1` | 11-03 文档记 24.46 vs 22.93（+6.7%） | **不复现**：23.99 vs 23.69/23.43，在波动内。且源码注释写 `Diagnosis only` |
| `DS4_AHEAD=1` 下一层预取 | 11-03 文档 | 已有记录 −2.9%，**不再试** |
| 解码 trace 造 profile（+3.5%） | 11-03 文档 | **不适用**：`expert_profile` 在 DS4 源码里 0 引用，那是另一个引擎 `strata` 的功能 |

## 六、配置卫生

生产 env 里有两个**死开关**（源码 0 引用，删不删都不影响行为，但看配置时别被误导）：

- `DS4_EXP_2PHASE=1`
- `DS4_EXP_2PHASE_MINROWS=96`

（`ONEAPI_DEVICE_SELECTOR` 和 `SYCL_PROGRAM_COMPILE_OPTIONS` 不是死开关——
它们由 SYCL 运行时/编译器读，不在引擎源码里。）

## 七、稳态 decode 剖析（2112 样本）

| 阶段 | ms | 占比 |
|---|---:|---:|
| down+post | 8.48 | 19.0% |
| attn proj | 7.47 | 16.7% |
| cpu-lane wait | 7.44 | 16.7% |
| routing+shared | 6.97 | 15.6% |
| attn tail | 6.78 | 15.2% |
| experts gate/up | 4.57 | 10.2% |
| sparse attn | 1.99 | 4.5% |
| compressor+indexer | 0.82 | 1.8% |
| **总** | **44.63** | → 22.4 tok/s |

**没有单一瓶颈，最大项只占 19%。** 这是"处处都是成本"的结构，
也从另一个角度解释了为什么 MTP 无法靠摊薄取胜。

## 八、机器状态

- 生产 `dsv41.service`：**active**，配置与开工前**完全一致**
- 代码改动：仍是原有的 5 个文件（CACHE_ROUTE 补丁），**今晚没有新增改动**
- 无残留引擎，无 GPU 锁，内存 171 GB
- 全程只对引擎用过 `kill -INT`，**没有任何 SIGKILL/SIGTERM**

---

# 第二部分（23:00–24:00）：每 token 耗时结构与优化空间排查

## 一、完整构成（每层 1.15ms × 40 层 = 46ms）

### 口径 A：decode per token（4800 样本）

| 阶段 | ms | 占比 |
|---|---:|---:|
| attn proj (norm+q_a/kv) | 7.35 | 17.2% |
| cpu-lane wait | 7.32 | 17.1% |
| down+post | 7.07 | 16.5% |
| routing+shared | 6.83 | 16.0% |
| attn tail (o_fin+wo) | 6.70 | 15.7% |
| experts gate/up | 4.56 | 10.7% |
| sparse attn | 2.05 | 4.8% |
| compressor+indexer | 0.82 | 1.9% |
| between layers | 0.13 | 0.3% |
| **合计** | **42.82** | 23.4 tok/s |

### 口径 B：window per LAYER（64000 marks）

attn proj 0.18 / down+post 0.19 / **cpu-lane wait 0.26** / attn tail 0.17 /
routing+shared 0.17 / gate-up 0.11 / sparse 0.05 / compressor 0.02 = **1.15 ms/层**

**两个口径都指向同一个最大单项：cpu-lane wait。**

## 二、哪些能重叠（唯一的实质机会）

一层依赖链：

```
attn proj → sparse attn → attn tail → routing → gate/up ⇄ CPU车道 → down+post
```

- 车道 7.32ms **只与 gate/up 的 4.56ms 重叠**，**剩 2.76ms 纯等**
- 下一层的 `attn proj`（7.35ms）**只依赖本层输出，不依赖车道结果**

**若让车道与下一层 attn 重叠：42.82 → 40.06ms，23.4 → 26.9 tok/s（+13%）。**
需要跨层流水化，是唯一值得投入的改动方向。

## 三、哪些"可简化"——全部排查并证伪

| 假设 | 结果 |
|---|---|
| `down+post` 里的 `s->memcpy(d.pre,...)` 每次 32B 同步拷贝很贵 | ❌ **证伪**。DPCT1124 说明 `cudaMemcpyAsync` 迁移后是**异步**入队，不阻塞 |
| `down+post` 里的 `allreduce` 单卡多余 | ❌ **证伪**。代码是 `if (nm > 1)`，`nm` 初值 1，**单卡不执行** |
| engram 的逐 token memcpy 循环 | ❌ **不构成瓶颈**。引擎剖析 `engram 4.8ms 0.2%` |
| `--cpu-threads` 显式指定能压车道等待 | ❌ **无收益**。24 → 12.16（−46%）；32 → 22.37（=基线） |
| `DS4_LANE_NOHELP=1` | ❌ **不复现**。23.99 vs 23.69/23.43，波动内 |

## 四、哪些带宽能优化——硬件已封顶

- `--vram-experts` 已是 **1.0（最大值）**，显存用满：`experts 14.04 GB, 1596 of 15360 in VRAM`，**剩 596 MiB**
- **10.4% 的专家在 GPU，89.6% 只能走 CPU 车道**
- 车单单次调用：prep 0.029 + gate/up 0.28-0.34 + down 0.14-0.16 ≈ **0.22ms/条目**，
  2.1 条目/调用 → 33.8 条目/token × 0.217ms ≈ **7.3ms/token**（与实测吻合）

**结论：带宽这条已经没有软件优化空间**——除非换卡或换更小的专家集。

## 五、一句话总结

**每个 token 的 42.8ms 里，没有一项能单独砍掉；唯一的 13% 在
"让 CPU 车道与下一层 attention 重叠"这一处跨层流水化改造上。**

其余方向（线程数、memcpy、allreduce、engram、pinned、通道）都已逐一实测证伪。

---

# 第三部分：夜间巡检（23:40 / 00:40）追加结论

## 巡检结果

```
arc=2 (need 2)  engines=0  mem=183GB  wedge_events_30m=0
生产 dsv41.service: active
```

无 wedge，无残留引擎，生产正常。**整夜没有主动重启过机器。**

## down+post 三部分全部核实（4.29 续）

| 部分 | 代码 | 核实结果 |
|---|---|---|
| ① `allreduce` | `if (nm > 1) allreduce(...)` | **单卡不执行**（nm 初值 1） |
| ② `hc_post` | `hc_post_kernel` | **必要计算**。dim=5120、hc=8 → 40960 元素 × 8 乘加，极小 kernel；0.19ms/层主要是 `moe_down` 矩阵乘 + 启动开销 |
| ③ `memcpy(d.pre, d.f_pre, T*8*4)` | 32 字节 | **异步**（DPCT1124），不阻塞 |

**down+post 这条主线到此为止，没有优化空间。**

## 跨层流水化的可行性核实

- 引擎用的是 **in-order 队列**（`dpct::get_in_order_queue()`），
  但代码里两处 `queue().wait()` **只在初始化阶段**（设 `gate_bias_cr`），
  **不在 decode 热路径**。所以流水化**不是被队列语义挡住的**。
- 真正的障碍是**数据依赖**：下一层的 `attn proj` 需要本层 moe 的输出。
  能重叠的只有「本层车道计算」与「下一层尚未开始的 attn 前半段」，
  这需要在层循环里做**软件流水（两级流水线）**，改动面覆盖整个 `forward` 的层调度。

**判断：值得做，但不适合在无人看守的深夜盲改。** 需要：
1. 先把当前层循环抽成可流水的两阶段
2. 每改一步都用 `quality_ab.py` 验证输出未变
3. 全程有 wedge 风险监控

## 今晚的一句话总结

**软件层已经榨干。** 10 项假设全部实测证伪（MTP 4 项 + 空间 5 项 + 队列 1 项），
唯一剩下的 13% 在跨层软件流水化，是一次需要设计的重构。

---

# 第四部分：00:40 巡检 —— 自旋等待的本质

## 巡检

```
arc=2  engines=0  mem=183GB  wedge_events_30m=0
生产 dsv41.service: active
```

正常，无残留引擎。

## `wait_seq` 的真实成本结构

```cpp
strata_ds4_launch(wait_seq_kernel_wrapper, 1, 32, 0, s, seq_ptr, seq, spins_max, cached);
```

- **只有 1 个工作组、32 个线程**，而且 kernel 内 `local_id(2) != 0` 的 31 个线程**直接 return**
- **真正自旋的只有 1 个 GPU 线程**
- 剩下的 EU 全部空着

所以「车道等待 7.32ms」期间，**GPU 确实几乎全空**。

## 但这不是缺陷，是必然

自旋等的是**本层 CPU 车道的答案**。而：

- 本层 `moe_down` 依赖它
- 下一层的 `attn proj` 依赖本层输出
- 没有第三个独立的活可以插进来

**在「89.6% 的专家在 CPU 上」这个前提下，GPU 每层必须等 CPU 一次，
这段空转没有合法的填充物。** 这不是调度写得不好，是硬件比例决定的。

## 今晚的最终结论（诚实版）

| 曾提议的方向 | 实测/源码结论 |
|---|---|
| MTP（4 个配置） | 全负收益，根因是两 token 专家不相交 |
| 提前提交 `moe_gate_up` | **零收益**，`wait_seq` 是设备自旋，早已并行 |
| 跨层流水化 +13% | **推理错误**，前提不成立 |
| `down+post` 三部分 | 全部核实无空间 |
| `--cpu-threads` | 24→−46%，32→持平 |
| `DS4_LANE_NOHELP` | 波动内不复现 |
| engram 拷贝 | 占 0.2% |
| 自旋期间填充 GPU | **无合法工作可填**（数据依赖） |

**软件层面，这台机器上 23.4 tok/s 已经接近「10.4% 显存占比」下的应有成绩。**
剩下的路只有：换更大的卡（提高专家驻留比例），或换更小的专家集（降低总字节数）。

---

# 第五部分：02:40 巡检 —— **decode 基线被低估了，且不随上下文衰减**

## 一、一个必须更正的测量错误

上一轮我用「客户端 wall time ÷ token 数」测上下文长度影响，得到：

```
prompt≈ 12040 tok -> 12.32 tok/s   ← 错误结论「断崖下降」
```

**这是错的**：wall time 里混了 prefill（12K prompt 要读十几秒），而且没预热。

## 二、用引擎自己的 decode_ms 重测（排除 prefill 和网络）

```
prompt    50 tok -> 30.51 tok/s
prompt  1040 tok -> 28.40 tok/s
prompt  4040 tok -> 29.34 tok/s
prompt 12040 tok -> 29.15 tok/s
prompt 26040 tok -> 28.10 tok/s
```

**从 50 到 26040 token（500 倍），decode 只从 30.51 掉到 28.10，−7.9%。**
**decode 基本不随上下文长度衰减。**

## 三、更重要的发现：真实 decode 基线是 28–30 tok/s

| 测量方式 | 数值 | 说明 |
|---|---|---|
| 客户端 wall ÷ tokens | 22–26 | **低估**，混入了 prefill + 网络延迟 |
| **引擎 `decode_ms`（权威）** | **28–30** | 纯 decode 时间 |

**之前所有用客户端 wall 做的 A/B 对比都系统性偏低 15–20%。**
不过那些对比是**同口径互相比较**，相对结论仍然有效（都按同一方式低估）。
但绝对数字应该用 **28–30 tok/s**，而不是 23.4。

## 四、对"40+ 目标"的重新定位

- 按客户端 wall：23.4 tok/s
- **按引擎 decode_ms：28–30 tok/s**

离 40 的距离比之前以为的近一些，但仍然没有软件路径：
**decode 已经不受上下文影响、GPU 与 CPU 车道已并行、显存 100% 占满。**

---

# 第七部分：05:40 巡检 —— **temperature=0 输出不具确定性（推翻之前的质量验证方法）**

## 现象

同一问题、同一 `temperature=0`、每次全新会话（无对话历史），连续 4 次：

```
[0] md5 b7a3bf2f len 175
[1] md5 87ee7a8d len 189
[2] md5 9dff4e14 len 209
[3] md5 a2ea0316 len 177
```

**4 次 4 个不同答案。** 内容都正确（都说 Rayleigh 散射），但措辞和长度不同。

短答案且答案唯一的题目则一致：`17*23`（=391）、"three primary colors of light" ✓

## 为什么这很重要

**推翻了 4.20 节 CACHE_ROUTE 的质量验证方法。**

那里写的是「6 个问题，5 个字节完全相同，唯一不同的是开放式问题（sim 0.964）」。
现在知道：**字节相同只是巧合，开放式问题本来就不是逐字稳定的**。
那个验证**不能证明 CACHE_ROUTE 无质量损失**。

## 可能的根因（未验证）

1. **CACHE_ROUTE 的路由偏置**依赖专家驻留状态，而驻留状态随缓存演化 →
   同样的 prompt 在不同时刻可能路由到不同专家 → 输出不同。注释本身写着 "CHANGES THE ANSWERS"
2. 浮点归约顺序（批处理 / 车道 vs GPU 分片）的非结合性
3. `top_p` / `top_k` 边界处的 tie-break

## 正确的质量验证方法（供以后用）

**不能用「逐字一致」判等。** 应该：
- 用有唯一正确答案的题（数学、事实、选择题）比对**答案本身**，不比措辞
- 开放式问题用多采样 + 语义相似度统计（至少 20 次/条件）
- 若要分离 CACHE_ROUTE 的影响：同一 prompt 在 `STRATA_DS4_CACHE_ROUTE` 开/关两个实例上各跑 20 次，
  比较**答案正确率**和**语义分布**，而不是文本 md5

---

# 第八部分：06:40 最终收尾

## 生产状态（确认干净）

```
dsv41.service: active
引擎: 1 (驻留)
配置: pack=dsv41-iq2xxs-pack-real / chunk=40960 / window=32 / vram=1.0 / experts=6
      CACHE_ROUTE=0.2,0.3
      无 --cpu-threads、无 DS4_LANE_NOHELP
代码: 仍是原有的 5 个文件（CACHE_ROUTE 预取补丁），今晚零修改
```

**整夜没有改过任何一行生产代码，也没有重启过机器。**

## 八轮巡检记分

| 轮次 | 时间 | wedge | 生产 | 内容 |
|---|---|---|---|---|
| 1 | 23:40 | 否 | active | down+post 三部分核实 |
| 2 | 00:40 | 否 | active | 自旋 kernel 只有 32 线程 |
| 3 | 01:40 | 否 | active | 专家数学澄清（384/层，非 15360）|
| 4 | 02:40 | 否 | active | **推翻**"12K 断崖"测量错误 |
| 5 | 03:40 | 否 | active | dump_sub / routing+shared 全部排除 |
| 6 | 04:40 | 否 | active | 基线口径统一（25.75）|
| 7 | 05:40 | 否 | active | **发现 temp=0 输出不确定** |
| 8 | 06:40 | 否 | active | 收尾 |

## 今晚的全部结论

### 一、MTP：完全走不通（4 个配置实测）

生产 pack 的 `ds4.txt` 里 5 个 dspark 参数**全是 0** → `--dspark on` 一直空转。
换上真有 MTP 权重的 `-pack-mtp2` 后：block=5 慢 28%、block=1 慢 18%（接受率 82–100%）。
根因：两个 token 的专家集合基本不相交，CPU 车道要读两遍，而车道是带宽墙。

### 二、decode 42.82ms 的每个阶段都逐项核实过

| 阶段 | ms | 核实结论 |
|---|---:|---|
| attn proj | 7.35 | 必要 GEMM + ext_to_ring(1KB) |
| cpu-lane wait | 7.32 | GPU 端自旋等车道，**已与 CPU 并行** |
| down+post | 7.07 | 4 个可疑点全排除 |
| routing+shared | 6.83 | 4 个可疑点全排除 |
| attn tail | 6.70 | 必要 GEMM |
| experts gate/up | 4.56 | 真实计算 |
| sparse + compressor | 2.87 | 必要 |

**没有调试残留、冗余同步或可跳过的代码。**

### 三、被推翻的假设（11 项）

MTP×4、提前提交 gate/up（`wait_seq` 是设备自旋，早已并行）、跨层流水化 +13%（前提错）、
memcpy 同步、allreduce 单卡、engram、`--cpu-threads`、`LANE_NOHELP`、
自旋期填充 GPU（无合法工作）、ring 挪做专家（不划算）。

### 四、基线（重要）

| 口径 | 数值 |
|---|---|
| 客户端 wall ÷ tokens | 22–26（低估） |
| 引擎 128 token | 28–30 |
| **引擎 256 token × 6 题** | **median 25.75**，range 23.80–26.66 |

**decode 不随上下文衰减**：50 → 26040 token，只掉 7.9%。

### 五、方法论警示

**`temperature=0` 下输出不具确定性**（同题 4 次 4 个不同答案）。
之前用"逐字一致"做的质量验证**不可靠**，包括 CACHE_ROUTE 那次。
正确做法：用答案唯一的问题比答案，开放式问题多采样比语义。

## 给主人的建议（需要你决定，不适合无人值守时做）

1. **CACHE_ROUTE 真实质量代价**：开/关两个实例各跑 20 次，比正确率。占用 GPU 约 30 分钟。
2. **换更小量化**（IQ1_M 7.38MB vs 9.1MB 均值）：显存可多装 ~22% 专家。但需重做模型包并接受质量下降。
3. **硬件**：想让 MTP 划算或大幅提速，需要能装下 >50% 专家的卡。

**软件层已经榨干。以上三条都不是今晚能做的，也不是我一个人该替你决定的。**
