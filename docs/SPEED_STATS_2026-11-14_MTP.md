# poorseek MTP 服务 · 测速统计（基线）

启动：2026-11-14 21:52，带 MTP（`--dspark on`，pack = `dsv41-iq2xxs-pack-mtp`，含 1245 个 mtp 张量）

| 项 | 值 |
|---|---|
| 端点 | http://127.0.0.1:8160/v1 （局域网 192.168.2.42:8160） |
| 配置 | `/data/strata-new/dsv41-mtp-server.json` |
| 模型名 | `deepseek-v4.1-flash-abliterated-iq2xxs-mtp` |
| pack | `dsv41-iq2xxs-pack-mtp` / vram-experts 0.75 / experts 6 / 262144 ctx / lazy+3600s 空闲卸载 |
| 日志 | `/data/strata-new/serve-engine-mtp.log`、`serve-mtp.out` |

## 2026-11-14 21:59 首轮基线（mtp-baseline-1）

| 测项 | 数值 |
|---|---|
| 冷加载 | 310.2 s（189 GB 预读；15105 个专家落在 CPU 车道，129.9 GB） |
| 解码 e2e（curl 墙钟） | 16.76 / 11.63 tok/s（两题，256/166 token） |
| 解码（引擎自报 decode_tok_s） | 9.0 / 14.3 / 16.3 / 16.9 / 24.2，中位 **15.6** |
| 预填充 | 2269 token 输入，265 tok/s（引擎口径；e2e 含首 token） |
| MTP 接受率 | **85.0%**（377 offered / 320 accepted），**3.51 token/轮** |
| MTP 开销 | draft 19.0 ms/轮，verify 153.2 ms/轮 |
| CPU 车道占比 | 25.7% 的专家 |

## 怎么看这些数

- **"drafting: off" 是服务层误报**：`strata_control/drafting.py` 的 `engine_info` 只认 `--mtp`，
  而本引擎用 `--dspark on`。真伪以引擎日志 `ds4 dspark: ... accepted (85.0%) ... 3.51 tokens a round` 为准。
- 历史对照（`docs/DECODE_PCIE_PLACEMENT_2026-11-03.md` §24）：pack-mtp2 `--dspark off` 23.18 tok/s，
  `--dspark on` 18.74 tok/s —— **当时 MTP 比不开慢 20%**。本次 mtp pack + dspark on 中位 15.6，
  与该报告同量级，尚未复现「MTP 变快」。
- 输出质量：本轮回答偏「复读式」，`2+2=` 类正确性仍未解决（与 11-09 记录的 compressor/APE 线一致）。

## 复跑

```bash
cd /data/strata-new && python3 tools/dsv41/speed_stats.py run --tag <名字>
python3 tools/dsv41/speed_stats.py show --last 10      # 查历史
```

数据落在 `docs/SPEED_STATS.jsonl`（一行一轮，追加）。
