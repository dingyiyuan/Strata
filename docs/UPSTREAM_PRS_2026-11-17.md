# 上游 Strata PR 在本机（SYCL 移植版 / Arc Pro B70 / IQ2XXS）的适配性排查

> 目的：把 open PR 里**可能提升单流解码**的想法逐个过一遍，给出「能测 / 不能测、为什么」。
> 判定基准：docs/SPEED_STATS.jsonl，当前生产 **引擎中位 25.1 / e2e 22.9**（slot=1596）。
> 结论优先，不逐个 PR 都去编译——**先判定平台适配性，不适用的绝不浪费时间**。

## 一、已采用（有效）

| PR | 内容 | 收益 | 状态 |
|---|---|---|---|
| **#5596** | `STRATA_DS4_CACHE_ROUTE` 选择加成 | **+26%** | ✅ 已上生产，质量已验（5/6 逐字相同） |
| **#5765** | one-token IQ2_XXS/IQ2_XS/IQ1_M AVX2 行 | +0.6%（带宽受限） | 已移植，**默认关闭** |

## 二、已判定不适用（附理由，勿再重复排查）

| PR | 标题要点 | 不适用的原因 |
|---|---|---|
| **#5712** | NUMA 感知空闲 CPU 专家预取 | 需 `-DSTRATA_NATIVE_EXPERTS=ON`，而 SYCL 版**没有 native_experts 实现**；PR 自己写明 **"The standalone SYCL and Metal projects do not wire this feature"** |
| **#4635** | SYCL IQ2_XXS 融合 int8 专家 | 只优化 **prompt/prefill**（历史 +4~10%）；作者明确 **"no same-output decode speed-up is claimed"**，decode 仅 4/12 输出逐字相同。目标是 decode，故不适用 |
| **#2806** | SYCL decode QSA 少发射/短发射 | 单流 decode 实测 **+0.3%**（70.6→70.8，噪声内）；收益主要在双流 batch window（+1.9%）。且针对 Qwen 的 QSA 路径 |
| **#5540** | helper 卡模式 decode 32→61 tok/s | 机制是「adaptive tier 空转」，靠 `--adapt-every 0` 关闭。**我们的 SYCL 版没有 `--adapt-every` 这个选项**（grep 0 次，引擎 unknown option），该前提不存在 |
| **#4302** | cache card，+30% | 需要**第二块 CUDA GPU**；本机 NVIDIA 卡不在 SYCL 设备列表里 |
| **#6085** | IQ_FAST AVX-512 VBMI | 需 **AVX-512**（i9-13900K 没有）；且是 IQ3_XXS/IQ3_S/IQ2_S，不是我们的类型 |
| **#5471** | Q4_K/Q5_K decode GEMV | 我们的专家是 IQ2_XXS/IQ2_XS/IQ1_M，**没有 Q4_K/Q5_K** |
| **#5916 / #1798 / #2205** | 多卡张量并行 / 专家并行 | 需 ≥2 张可见的同代卡；本机只有 1 张 SYCL 可见 |
| **#5815** | `--batch-mtp` 双请求 | 提升的是**并发吞吐**，不是单流 decode |
| **#3607** | Windows 支持 | 我们在 Linux |

## 三、已查完的剩余项

| PR | 结论 |
|---|---|
| **#3919** KV ring 自适应 | **深上下文才有用**：+23.9% @128K，但 **64K 及以下是 no-op（实测 -0.1%）**，1K 是噪声。我们的测速用 256 token 短 prompt = 浅上下文，**当前场景无效**。且作者声明只验证了 HIP/gfx1100，**"CUDA and SYCL builds: not run — the sycl/ tree is a separate Intel port"**。<br>**→ 若你以后跑 128K 长上下文，这个值得再评估。** |
| #6124 PinnedRing | 收益在 **16K prompt + 两卡 layer split**，我们是单卡、目标是 decode |
| #3248 SYCL prompt 提速 +10~35% | 是 **prompt** 不是 decode |
| #3941 / #2808 QSA XMX | prompt / 长上下文 |
| #4367 流式加载 | 启动更快，非 decode |
| #3472 Zen1/2 无 BMI2 | 我们是 Raptor Lake，有 BMI2，前提不成立 |

## 三之二、留给未来的一个线索

`#3919` 提醒了一件我们没测过的事：**我们的 decode 在深上下文下会怎样？**
本会话所有测速都用 54–2269 token 的输入。如果实际用法是长对话（16K+），
`attn`/`sparse attn` 的占比会变化，那时结论可能不同。
**建议：以后若主要跑长上下文，先用长 prompt 复测一遍基线再优化。**

## 四、方法学结论

1. **先看「这不是给我们的」**：CUDA/Metal/HIP/gfx 专属、多卡、AVX-512、非本型号量化类型——这五条能筛掉绝大多数。
2. **再看「这是给 prompt 还是 decode」**：大量 PR 的 +10~35% 都是 **prompt/prefill** 收益，
   对单流 decode 目标无意义。**标题里的 tok/s 必须分清是哪一阶段的**。
3. **最后看「作者自己的实测」**：#2806 的 +0.3%、#4635 的 "no decode speed-up claimed"，
   都是作者自己写明的，比评论区的乐观说法可信。

## 五、SYCL int8 / MMQ prompt 专家路径：**三条路都不通**（2026-11-17 源码核实）

针对 #4635 / #3248 这类 prompt 优化，我把本仓库里**已经存在**的 int8 专家路径全部查了一遍：

| 路径 | 运行时开关 | 支持的类型 | 我们的模型 | 结论 |
|---|---|---|---|---|
| DSV41 原生 MMQ | `STRATA_SYCL_DSV41_MMQ`（**CMake OFF**） | — | — | **编译期关闭**，注释写明"需要先把 ggml-cuda 的 common.cuh/mmq.cuh/quantize.cuh 移植过来"，是未完成工作 |
| llama.cpp SYCL MMQ | `DS4_EXPERT_MMQ=1` | **仅 Q2_K**（`is_q2k` 只认 `kQ2_K`） | IQ2_XXS/IQ2_XS/IQ1_M | **不匹配** |
| ESIMD int8 DPAS | `DS4_EXPERT_I8=1` | IQ3_S/IQ3_XXS/IQ2_S(gate+up) + IQ4_NL/Q2_0(down)，且要求 `kFmtMXFP4` | 同上 | **不匹配** |

`sycl/src/dsv41/expert_i8.dp.cpp` 第 7-8 行的原注释直接说明了这件事：

> Their coverage is IQ3_S / IQ3_XXS / IQ2_S (gate+up) and IQ4_NL / Q2_0 (down)
> — **not this pack's IQ2_XXS / IQ2_XS / IQ1_M** — so the switch only pays once
> the experts are requantized into those

### 所以

- **不需要打 #4635 的补丁**：它补的是 ESIMD 路径的 IQ2_XXS，而我们的 build 里 ESIMD prompt 路径
  （`STRATA_SYCL_I8_ESIMD`）虽然开着，但专家格式是 `kFmtMXFP4` 才有条件进入，DSV41 的 IQ2 打包不走那条。
- 真正能吃到 int8 收益的前提是**把模型重新量化成 IQ3_S/IQ3_XXS/IQ2_S**——
  那是换模型文件，不是改代码，且会改变质量和显存占用，是另一个量级的决策。
- **本仓库现有代码，对 IQ2_XXS 模型没有可利用的 prefill int8 加速路径。**

## 六、MTP / DSpark 在本机的完整结论（2026-11-17 通宵）

### 一、生产 pack 从来没有 MTP 权重

`dsv41-iq2xxs-pack-real/ds4.txt` 的 5 个 dspark 参数**全是 0**：

```
dspark_block_size 0 / dspark_markov_rank 0 / dspark_n_routed_experts 0
dspark_num_experts_per_tok 0 / dspark_noise_token_id 0
```

所以 `--dspark on` 一直是空转（`n_mtp = 0`），**decode 从一开始就是纯单 token**。
有 MTP 权重的是 `-pack-mtp` / `-pack-mtp2`（block 5 / rank 256 / 128 专家 / top-3），
且与 `-pack-real` 的 `ds4.txt` **唯一差异就是这 5 行** —— 干净的对照实验。

### 二、MTP 确实能跑，接受率高，但更慢

| 配置 | decode 中位 | 接受率 | 对比无 MTP |
|---|---:|---:|---:|
| **无 MTP（生产 pack-real）** | **22.02 / 22.60** | — | 基准 |
| mtp2 block=5 | 16.36 | 100% | −28% |
| mtp2 block=1 | 18.45 | 85.5% | −18% |
| mtp2 block=1 conf=0.5 | 19.77 | 82.1% | −10% |
| mtp2 block=1 conf=0.7 | 18.10 | 81.4% | −18% |
| mtp2 block=1 conf=0.9 | 18.18 | 82.6% | −17% |

`--dspark-block` 从 5 降到 1 **确实改善**（+12.8%），证实"验证 token 越少越好"；
但 **`DS4_DSPARK_CONF` 阈值无效**，且即便最优配置也仍比无 MTP 慢。

### 三、根因：两个 token 的专家集合基本不相交，CPU 车道要读两遍

`ds4_model.dp.cpp:13295` 专家按 token 聚合到 `per[]`，然后：

```cpp
st.experts     += (int64_t) T * l.k_exp;   // 计入 T × 6
st.cpu_experts += nslots;                   // 车道实际读去重后的 nslots
```

GPU 驻留的 1596 个专家（10.4%）按 `nvex` 去重、能共享一次读取；
**落到 CPU 车道的 13763 个专家（89.6%）按 `ent_cap` 切块、每个 token 的行单独入队**。
两个 token 路由不同 → 两套专家 → 两次读取，而车道是带宽墙。

实测账：纯 decode 43.7ms/token，MTP 每轮 104.2ms、产 1.855 token，
其中 verify ≈ 87ms **几乎精确等于两次串行单 token**，drafter 另占 ~17ms。
**所以「让 T=2 并行」不成立**：提交本来就是异步的（两次 `moe_gate_up` 之间只 `wait_seq` 一次），
改成批处理读的字节数不变，带宽墙不会变矮。

### 四、MTP 成立的唯一条件

GPU 能装下足够大比例的专家（社区那台 4×R9700 是 72%），两 token 共享的专家才能真正共享一次读取。
本机 10.4% —— **这条路在当前硬件上无解**。

### 五、结论

**MTP 不采用，生产继续用 `pack-real`（无 MTP）。**
若将来换更小的专家集或换能装下 >50% 专家的卡，`-pack-mtp2` 值得重新评估
（已验证能正常工作、接受率 82–100%）。
