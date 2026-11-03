# 上游 MTP 实现考察与结论（2026-11-04）

三个子智能体分别啃了 vLLM、SGLang、DeepSeek 官方的 MTP/投机解码实现，原始报告：
[ref-vllm-mtp.md](ref-vllm-mtp.md)、[ref-deepseek-mtp.md](ref-deepseek-mtp.md)、`ref-sglang-mtp.md`（进行中）。
本文只写**对本引擎有用的结论**。

## 0. 最重要的两条

1. **DeepSeek-V3 / V3.2-Exp 的参考推理代码里没有 MTP**：`DeepSeek-V3/inference/convert.py:53-54` 转换时直接
   跳过 `model.layers.61`（V3.2 同处 `:57`），`model.py:792` 只取末位 logits（`h[:, -1]`），`generate.py` 里
   `mtp|draft|verify|accept` 零命中。**第一方 MTP serving 代码是 DeepInfer（DFlash/DSpark，2026-10-20 开源）**，
   和本机 pack 的 `block_size 5 / markov_rank 256 / noise_token_id` 正好对上。
2. **DeepSeek 自己的实测：低并发下 MTP 是负收益**。变长验证窗在 60 并发 +5.4%，**16 并发 −1.5%**
   （`DeepInfer/doc/inference_deployment_qa.md:307-316`）。我们是 batch=1，比 16 并发还低一个量级。

## 1. 为什么 MTP 在我们这儿不赚（三方一致的算术）

| 来源 | 结论 |
|---|---|
| DeepInfer `v4_modules/mlp.py:119-136` | MoE 按 `total_q` 行一次分组 GEMM，小 m 用 `expected_m` 提示 |
| 子智能体算术 | 384 专家 top-6、6 token 窗 → 期望不同专家 `384(1-(1-6/384)^6) ≈ 34.6/36`，**重叠仅 4%** |
| 我们实测 | dense 21 → 5 ms/token（**摊薄成功**），但 MoE 每 token 贵 2×、注意力贵 1.8×、车道贵 3× |
| DeepInfer 实测 | 低并发 −1.5% |

**MTP 的收益只能来自 dense 与 attention 的权重摊薄；MoE 的权重流量近乎线性，摊不了。** 我们把这四个数
量出来之后，结论与上游状态一致：batch=1 时 MTP 不赚。

## 2. 真要接着做，唯一零风险的形态：变长验证窗

DeepInfer 不是固定 5 窗：`seqlens_q[i] = 1 + 本轮验证的 draft 数`，窗口大小由
`期望产出 / 实测耗时` 最大化决定（`csrc/engine/mtp_varlen.hpp:228-249`，在线成本模型 `:48-131`）。
最坏情况退化成 1，即**纯 decode，等于我们现在的 23.9 tok/s**。

对我们是零风险但也几乎零收益：按我们的实测（T=4 15.1、T=5 19.1 vs 不开 23.2），这个判据会永远选 1。

## 3. vLLM 那边真正能搬的三条（与 MTP 无关，对单 token 解码也有用）

1. **k+1 个 query 是一条扁平 token 流**，attention 把 "1+k" 归入 decode 桶（`attention/backend.py:569-596`），
   verify 不掉进 prefill/varlen kernel。我们的窗口路径是独立的一套内核，正是效率低 1.8× 的原因之一。
2. **回滚零成本**：KV 槽位是 position 的纯函数（`worker/block_table.py:153-179`），被拒 token 的 KV 不截断不清零。
3. **tiny per-expert MoE**：`num_tokens*top_k*4 <= num_experts` 时跳过 block 对齐、每 (token,expert) 读一次权重
   （`fused_moe.py:1614-1675`）；但块量化权重与 host-resident 权重被排除（`:1633-1645`）——**这两条例外我们都踩**，
   所以只能抄「分组 + M tile=16（`:1413-1414`）+ `GROUP_SIZE_M=1`（`:1432-1433`）」。

## 4. 结论与建议

- **batch=1 的服务上，MTP 不值得继续投入**：上游（DeepSeek 自己）在低并发也是负收益，我们的实测与之一致。
  生产继续 `--dspark off`。
- 真正值得做的是 vLLM 建议的第一条：**压每层的提交次数**。它同时改善单 token 解码（主机 32 ms ≈ GPU 计算 32 ms，
  §12）和窗口路径（每层 7 ms 主机时间，§26–27），是唯一对两条路都有效的杠杆。
- 若将来做多并发（>16 请求），MTP + 变长窗才有意义；那时再按 DeepInfer 的形态实现。
