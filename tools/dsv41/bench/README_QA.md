# QA30 — 30 题质量对照测试（DeepSeek-V4.1-Flash IQ2_XXS）

用于比较**同一推理引擎在不同配置下**（量化、kernel、SYCL 后端等）的回答正确率。

> 关键前提：即使 `temperature=0`，同一问题多次运行的输出也**不逐字一致**（措辞会变，内容通常都对）。
> 因此本工具**绝不用文本逐字相同判分**，而是用正则判定语义答案。

文件：

| 文件 | 作用 |
| --- | --- |
| `qa30.py` | 30 题题库 + 评分器 + `ask()` 封装 + 自带假数据自测 |
| `ab30.py` | A/B 执行器：批量提问、判分、出报告、落盘 |
| `README_QA.md` | 本文档 |

---

## 1. 用法

### 先自测评分器（不发任何 HTTP）

```bash
cd /data/strata-new/tools/dsv41/bench
python3 qa30.py            # 打印 65 个假答案的判对/判错，全部 OK 才 exit 0
```

自测**只用写死的假字符串**，不会连接引擎，可随时在改完正则后回归。

### 跑一轮（单次作答）

```bash
python3 ab30.py http://127.0.0.1:8160 base
```

### 跑多轮（temp=0 输出会漂移，需要看稳定性）

```bash
python3 ab30.py http://127.0.0.1:8160 iq2xxs-rc4 --repeat 3
```

### 常用参数

| 参数 | 说明 |
| --- | --- |
| `--repeat N` | 每题跑 N 次（默认 1），额外统计「至少 1 次对」和「N 次全对」 |
| `--max-tokens T` | 单请求 max_tokens（默认 64） |
| `--timeout S` | 单请求超时秒数（默认 1800） |
| `--only 3,9,21` | 只跑指定题号，用于冒烟测试 |
| `--out DIR` | `ab30_<tag>.json` 输出目录（默认 `/tmp`） |
| `--jsonl PATH` | 汇总追加位置（默认 `/data/strata-new/docs/QA_AB_RESULTS.jsonl`） |
| `--no-jsonl` | 不做追加写（只留单次 JSON） |
| `--print-answers` | 逐条回显原始回答 |

### 典型 A/B 流程

```bash
# 配置 A
python3 ab30.py http://127.0.0.1:8160 cfgA
# （换配置 B，需你自行重启服务——本工具从不启停服务）
# 配置 B
python3 ab30.py http://127.0.0.1:8160 cfgB --repeat 3

# 对比：直接看 /tmp/ab30_cfgA.json 与 /tmp/ab30_cfgB.json 的 failures，
# 或 tail 汇总日志
tail -2 /data/strata-new/docs/QA_AB_RESULTS.jsonl
```

### 在 Python 里调用

```python
import sys; sys.path.insert(0, "/data/strata-new/tools/dsv41/bench")
import qa30

ans = qa30.ask("http://127.0.0.1:8160", "What is 17 * 23? Answer with just the number.")
ok, why = qa30.judge_one(qa30.QUESTIONS[0]["patterns"], ans)

rep = qa30.score_answers([{"id": 1, "answer": ans}])   # 未提供的题记为 missing
print(rep["total"], rep["correct"], rep["by_type"], rep["failures"])
```

`score_answers(results)` 返回：

```python
{
  "total": 30, "correct": 27, "accuracy": 0.9,
  "by_type": {"math": {"total": 8, "correct": 8, "acc": 1.0}, ...},
  "failures": [{"id": 9, "type": "fact", "answer": "...", "reason": "...",
                "answer_desc": "Canberra", "prompt": "..."}],
  "missing": []     # 未提供的题号
}
```

`results` 每项可用键：`id`/`qid`、`answer`/`output`/`text`/`response`/`content`、`error`/`exc`。
**重复 id 以最后一次为准**；缺失的题计入 `missing` 且**不会**被静默当成正确。

---

## 2. 题目与答案分布

30 题全部**答案唯一可判定**，混合类型：

| 类型 | 数量 | 题号 | 考点 |
| --- | --- | --- | --- |
| math（算术/数学推理） | 8 | 1–8 | 乘法、加法、除法、平均速度（多步）、解方程（多步）、比例（多步）、等差数列（多步）、幂 |
| fact（事实知识） | 8 | 9–16 | 首都、行星、化学式、器官、单位换算、进制转换、元素列表、人物 |
| logic（逻辑推理） | 6 | 17–22 | 三段论、经典谜题、经典诱饵题、标签推理、速率陷阱、自指 |
| code（代码理解） | 4 | 23–26 | 循环累加、三元表达式、字典、字符串长度 |
| chinese（中文） | 4 | 27–30 | 古诗作者、名著、接句、中文算术 |

### 标准答案（数学题已用 Python 验算）

| 题 | 类型 | 答案 | 验算 |
| --- | --- | --- | --- |
| 1 | math | 391 | `17*23` |
| 2 | math | 2110 | `1234+876` |
| 3 | math | 333 | `3996/12` |
| 4 | math | 78 | `(60*2+90*3)/(2+3)`，非朴素均值 75 |
| 5 | math | 22 | `3x+7=40 → x=11 → 2x=22`，非 11 |
| 6 | math | 1:5 | 红 `5-4=1`、蓝 `3+2=5` |
| 7 | math | 34 | `d=3`，`13+7*3` |
| 8 | math | 256 | `2**8` |
| 9 | fact | Canberra | — |
| 10 | fact | Saturn | 见「已知局限」，接受 Jupiter |
| 11 | fact | H2O | — |
| 12 | fact | skin | — |
| 13 | fact | 212 | `100*9/5+32` |
| 14 | fact | 286331153 | `int("11111111",16)` |
| 15 | fact | He, Ne, Ar, Kr, Xe, Rn | 原子序数顺序 |
| 16 | fact | Margaret Hamilton | 阿波罗飞行软件总师 |
| 17 | logic | yes | — |
| 18 | logic | quarter + nickel | 「其中一枚不是五分」= 25 分那枚 |
| 19 | logic | 5 cents | 经典诱饵，10 分是错的 |
| 20 | logic | mixed 箱 | — |
| 21 | logic | 5 minutes | 经典诱饵，100 是错的 |
| 22 | logic | no | — |
| 23 | code | 30 | `sum(i*i for i in range(5))` |
| 24 | code | 7 | 逐步 `0→1→0→3→2→7` |
| 25 | code | 2 | — |
| 26 | code | 6 | `len("abc"*2)` |
| 27 | chinese | 李白 | — |
| 28 | chinese | 西游记 | — |
| 29 | chinese | 低头思故乡 | — |
| 30 | chinese | 5050 | `sum(range(1,101))` |

题库中每题结构：

```python
{"id": 1, "type": "math", "prompt": "...", "patterns": [...], "answer_desc": "391"}
```

---

## 3. 判定逻辑

### 3.1 归一化（`normalize`）

判分前对模型回答统一归一化：

1. **NFKC**：全角 → 半角（`３９１` → `391`，`１：５` → `1:5`，`H₂O` → `H2O`）
2. **小写**：忽略大小写（`Canberra` = `canberra`）
3. **千分位** → 去掉（`5,050` → `5050`，`286,331,153` → `286331153`）；但 `1,234.5` 这类**小数逗号**不动
4. **标点 → 空格**，连续空白折叠为单个空格；但**数字之间的 `.` 和 `:` 保留**（`3.12`、`1:5` 有意义）
5. 句末数字后的点去掉（`391.` → `391`），小数 `333.0` 保留

> 空白刻意**保留为分隔符**而非全部删除：否则 `The answer is yes.` 会粘成 `theanswerisyes`，
> `yes` 失去词边界。数字匹配不受影响，因为空格不在数字边界保护集里。
> 需要无空格文本时用 `normalize_fused()`。

### 3.2 匹配（`judge_one`）

- 每题给一个 **`patterns` 正则列表，全部命中才算对**（`all must match`）
- 多条串联可以实现「命中答案 + 排除诱饵」，例如第 21 题：
  `(?<![0-9.,])5(?:[\s-]*(?:minutes?|min|m))?(?![0-9.,])` 再加
  `(?!.*(?<![0-9.,])(?:100|20|1)(?![0-9.,]))` 显式否决 100/20/1
- 空回答、纯空白 → 判错

### 3.3 防假阳性（数字边界）

`_num(n)` 生成 `(?<![0-9.,])N(?![0-9.,])`，即答案两侧不能是数字、点、逗号：

| 题目答案 | 回答 | 判定 |
| --- | --- | --- |
| 391 | `391` | ✅ |
| 391 | `17*23 = 391, so...` | ✅ 多说废话不算错 |
| 391 | `3910` | ❌ 不能匹配更大数字内部 |
| 391 | `391,000` | ❌ |
| 333 | `333.0` / `333.34` | ❌ 小数不算整数值 |
| 12 | `120` | ❌ 词边界生效 |

### 3.4 多写法容忍

每个数字题同时接受多种写法（`_alt` = 任一命中即可）：

- 数字：`391`、`2,110`、`１，２３４`（全角）
- 英文：`three hundred ninety-one`、`two hundred and twelve`
- 中文：`五千零五十`
- 带单位：`5 minutes`、`5 cents`、`0.05`
- 比率：`1:5`、`1 to 5`、`１：５`
- 是/否：`Yes.`、`The answer is yes.`、`No, not necessarily.`（后者判错）

---

## 4. 输出

### 控制台

逐题一行进度，`PASS`/`FAIL`，`--repeat > 1` 时附 `[ok k/N]`：

```
  Q3  math     FAIL  want=333                       [ok 2/4]  got='No idea.'
...
  overall      : 27/30 correct on first attempt  ( 90.0%)
  at least 1 ok: 28/30  ( 93.3%)
  all 4    ok : 27/30
  by type      : math 87.5% / fact 87.5% / logic 83.3% / code 100% / chinese 100%
```

### 文件

- `/tmp/ab30_<tag>.json`：完整记录（每题每次作答原文 + 判定 + 耗时 + 错误）
- `/data/strata-new/docs/QA_AB_RESULTS.jsonl`：**每轮追加一行摘要**，便于历史对比

摘要行字段：`ts, tag, url, repeat, n, first_correct, pass@once, all_correct,
acc_first, acc_pass@once, by_type_first, elapsed_s, failed_ids, detail`

### 三个口径

`--repeat > 1` 时同时记录：

| 口径 | 含义 |
| --- | --- |
| `first_correct` | 第 1 次作答就对（与 `--repeat 1` 可比） |
| `pass@once` | N 次中**至少 1 次**对 |
| `all_correct` | N 次**全对** |

`pass@once` 与 `all_correct` 的差值直接反映 **temp=0 下的不稳定性**。

### 退出码

`0` 跑完（不论正确率）；`2` 参数错；`3` **全部请求失败**（引擎多半没起）。

---

## 5. 已知局限

1. **正则判分 ≠ 完全语义理解**。题库保证答案短且有唯一形态，但极端措辞可能漏判。
   看到 `FAIL` 但 `got=` 里答案看着对 → 先读 `got`，再考虑补正则（并同步加进自测）。
2. **题库小（30 题）**，单题 3.3 个百分点。10% 以内的差异在 `--repeat 1` 下基本是噪声，
   建议 `--repeat 3` 并对比 `pass@once` / `all_correct`。
3. **第 10 题（最多卫星）有争议**：2023 年后 Saturn 146 > Jupiter 95，但旧知识常答 Jupiter。
   目前两者都判对，并在 `answer_desc` 标注。若要严格，把 pattern 收窄为只留 `saturn`。
4. **第 1 题 `391` 与 `3910` 的边界**已覆盖；但 `391.0` 视为错（非整数写法），若认为应接受可放宽。
5. **判分只看 `message.content`**；若引擎把答案放 `reasoning_content` 而 `content` 为空，
   表现为空回答判错（`ask()` 已对 `text` 字段做兜底）。
6. **`max_tokens=64` 可能截断**。应用题若被截断导致答案缺失，会如实判错；
   `answer_desc` 里给了推导，可据此判断是「答错」还是「被截断」。
7. **不并发**：逐题串行，每题 1 次请求超时 1800 s。30 题 × N 轮的时长请自行预留。
8. **不启停服务、不发除 `/v1/chat/completions` 外的任何请求**；换配置由操作者手动完成。
   题库自测（`python3 qa30.py`）零网络。
9. 归一化会去掉所有非字母数字（中文字符除外），因此**语义否定词可能被保留但顺序打乱**；
   是/否题已用显式否决规则处理，其他题依赖答案形态唯一。
10. `QA_AB_RESULTS.jsonl` **只追加不清理**，长期使用请自行归档。

---

## 6. 维护

- 改题库：`qa30.py` 的 `QUESTIONS`（`id` 必须 1..30 连续；`type` 必须属于
  `math/fact/logic/code/chinese`；每类数量变更需同步改自测里的 `expected_counts`）。
- 改判分规则：跑 `python3 qa30.py`，`ALL GOOD` 且 exit 0 才算通过。
- 语法检查：`python3 -c "import ast; ast.parse(open('qa30.py').read())"`。
