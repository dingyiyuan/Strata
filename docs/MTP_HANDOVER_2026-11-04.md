# MTP / DSpark 交接（2026-11-04）

这份文档把 MTP 这条线上**试过的每一件事、每个数字、以及为什么停在这里**写清楚。上游调研见
[REF_SYNTHESIS_2026-11-04.md](REF_SYNTHESIS_2026-11-04.md) 与三份 `ref-*.md`。

## 0. 一句话现状

`--dspark on` 在 512 token 的跑次上 **24.37 tok/s**，不开 **23.73–23.91**——**已经打平略胜**；
但一轮 T=6 窗口要 6.2 ms/层（不开只要 1.0 ms/层），窗口对冷缓存更敏感，首轮/长上下文会吃亏。
生产维持 `--dspark off`。

## 1. 硬数字（512 token，暖态，相邻跑次，同一二进制）

| 指标 | 不开 MTP | 开 MTP（T=5/6 窗口） |
|---|---:|---:|
| 解码 | 23.73–23.91 tok/s | **24.37 tok/s** |
| 每层 GPU 时间 | 0.99 ms | **6.23 ms** |
| 　其中 MoE（down+post） | 0.23 | **4.89** |
| 　其中 attn proj | 0.17 | 0.36 |
| 　其中 attn tail | 0.16 | 0.27 |
| 　其中 routing+shared | 0.15 | 0.40 |
| 　其中 sparse attn | 0.06 | 0.10 |
| 接受率 / 每轮 token | — | 100% / 5.8–5.95 |
| 稠密权重每 token | 21 ms | **~5 ms（真收益）** |

窗口 MoE 4.89 ms/层 = **CPU 车道 ~1.8 + GPU 专家 ~3.1**（引擎自报 `dspark cpu: lane 73–75 ms/窗口`）。

## 2. 已否决（全部实测，别再试）

| 尝试 | 结果 |
|---|---|
| 车道线程 `--cpu-threads 2`、留核 `LANE_FREE 2/8/12` | 中性（主机时间是被 GPU 节流的，不是发射成本） |
| 两段式 `DS4_EXP_2PHASE=0`、light 路径 `STRATA_DS4_NO_LIGHT=1` | 中性（窗口专家根本不走这些） |
| `--dspark-block 3/15` | pack 的 drafter 配置覆盖，无效 |
| `DS4_WIN_HOSTWAIT=1` | 中性 |
| `h_part` 改直接传主机指针（去掉每层 H2D） | 无提速且 logits 不一致 → 已回退 |
| 窗口路由的 `--expert-profile`（top-40 覆盖 97.9%） | **−47%**：drafter 的专家被重排，接受率 5.95 → 3.2 |
| 稠密权重降精度（fp8 → Q5_K） | 用户明确不做 |
| PCIe 双通道 / `DS4_AHEAD` / `--mmap-experts off` / `--ssd-cache` | 早前各轮已否决（见 `DECODE_PCIE_PLACEMENT_2026-11-03.md`） |

## 3. 剩下的唯一工作（内核工程）

把窗口每层 6.23 ms 压到 1.5–2.0 ms（= 不开的 1.5–2 倍），收益上界 **5.8 token / 110 ms ≈ 53 tok/s**。三件事，按优先级：

1. **窗口专家改用 token 内核**：T≤8 时对每个 token 调 `moe_gate_up` / `moe_down`（m=1 手写，实测 0.038 ms/组）
   而不是 `win_experts`（0.086 ms/组，2.3× 差）。要做：按 token 切 `d.plan_ptr`（行偏移 `t*kPicks`）、
   复用窗口的 `resps[slot].part/cpu` 作为 `ma.cpu_part/cpu_flag`、把 `combine` 的元数据按 token 重建。
   建议加 `DS4_WIN_TOKEN_KERNELS=1` 开关，先对拍再 A/B。
2. **窗口内降低车道占比**（37% vs token 路径 9%）：窗口 36 次挑选摊得更散。注意 §2 里 profile 那条路是负的，
   要么改缓存策略（让窗口的命中在不扰动 drafter 的前提下提高），要么接受。
3. **验证窗口的 KV 行搬运**（`ext_to_ring` / `ring_to_ext`）确认无重复搬运。

## 4. 工具与协议（下次直接用）

- **必须暖机**：`page cache` 冷暖让解码在 8.7↔25.6 tok/s 跳 3 倍；每次 A/B 先跑一次暖机，且相邻对照。
- **只认 `decode: N tokens in X ms`**；`DS4_PROF` 的表对 T>1 要用每层表（`ds4 prof window per LAYER`），
  早先按 token 摊平是错的。
- **`DS4_TLOG=1`** 打开主机分相（`tmark`：wait/boundary/qkv/…），`DS4_TLOG` 在 SYCL 构建上原本是死的
  （`ds4_dbg` 恒 false），已修。
- 编译：`ninja -C build-sycl-jit strata-dsv41`，单文件改动约 **15 分钟**。
- 对拍：`--dump-logits /tmp/a.bin` 两次比 md5（同 seed、同 prompt）。
- 跑测：`tools/overnight/gpu_lock.sh take lead` → `gate.sh` → 引擎 → `release`；服务用 `systemctl --user stop/start dsv41`。
- 本机有两份 drafter pack：`dsv41-iq2xxs-pack-mtp`（8.5 GB）与 `-mtp2`（4.92 GB，推荐）。

## 5. 结论

MTP 在 batch=1 的收益上界是 **~53 tok/s**（现在 24），但它要求窗口路径的内核效率与单 token 路径持平；
所有「不动内核」的旋钮都已试完并且是中性或负的。**下一轮要动内核，先钉死 logits 对拍基准再改。**
