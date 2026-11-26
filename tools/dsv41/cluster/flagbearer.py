#!/usr/bin/env python3
"""旗手识别 + 严格向后预测（只用过去预测未来）。
用法: flagbearer.py build <trace.bin> <out.json>   # 训练
      flagbearer.py eval  <trace.bin> <model.json> # 评估
核心：所有统计都只用 t 时刻及之前的信息预测 t 时刻的选择，绝不使用同时刻共现。
"""
import sys, json
from collections import defaultdict
sys.path.insert(0, __file__.rsplit('/',1)[0])
from analyze import parse, to_tokens

MIN_CUE = 20      # 旗手 cue 至少出现次数
MIN_HIT = 3       # 预测对至少命中次数

def build(trace, out):
    toks = to_tokens(parse(trace))
    model = {}
    for L in range(40):
        cue_cnt = defaultdict(int)          # a 出现在 t 的次数
        pred_cnt = defaultdict(int)         # (a,b): a 在 t，b 在 t+1
        succ_cnt = defaultdict(int)         # b 在 t+1 的次数（算先验）
        n = 0
        for x, y in zip(toks, toks[1:]):
            if L not in x or L not in y: continue
            n += 1
            A, B = set(x[L]), set(y[L])
            for a in A: cue_cnt[a] += 1
            for b in B: succ_cnt[b] += 1
            for a in A:
                for b in B: pred_cnt[(a, b)] += 1
        if n < 200: continue
        # 每层：建 a -> [(b, P(b|a), lift)]，过滤掉无信息量的
        table = {}
        for (a, b), c in pred_cnt.items():
            if cue_cnt[a] < MIN_CUE or c < MIN_HIT: continue
            p_cond = c / cue_cnt[a]
            p_prior = succ_cnt[b] / n
            lift = p_cond / max(1e-9, p_prior)
            if lift < 1.5: continue          # 只保留有预测力的
            table.setdefault(str(a), []).append([b, round(p_cond, 4), round(lift, 2)])
        for a in table: table[a].sort(key=lambda r: -r[1])
        model[str(L)] = {"n_tokens": n, "cues": table,
                         "cue_count": len(table),
                         "prior_top": [[b, round(succ_cnt[b]/n,4)]
                                       for b,_ in sorted(succ_cnt.items(), key=lambda z:-z[1])[:20]]}
    json.dump(model, open(out,'w'), ensure_ascii=False)
    print(f"model -> {out}")
    print(f"{'层':>3} {'旗手数':>6}  {'最强旗手 (a->b, P, lift)':<42}")
    for L in sorted(model, key=int):
        m = model[L]; best=None; bestp=-1
        for a, rows in m["cues"].items():
            if rows and rows[0][1] > bestp: bestp=rows[0][1]; best=(a,rows[0])
        if best: print(f"L{int(L):>2} {m['cue_count']:>6}  a={best[0]:>3} -> b={best[1][0]:>3}  P={best[1][1]:.2f} lift={best[1][2]:.1f}x")

def eval_model(trace, mf):
    toks = to_tokens(parse(trace)); model = json.load(open(mf))
    print(f"\n=== 严格向后预测评估（只用 t 的路由预测 t+1 的第 6 位）===")
    print(f"{'层':>3} {'可用预测次数':>10} {'命中':>6} {'准确率':>7} {'基线(先验top1)':>14} {'提升':>7}")
    total_hit=total_n=base_hit=0
    for L in range(40):
        m = model.get(str(L))
        if not m: continue
        cues = {int(k): v for k, v in m["cues"].items()}
        prior = m["prior_top"]
        if not prior: continue
        top_prior = prior[0][0]
        hit=n=0; bh=0
        for x, y in zip(toks, toks[1:]):
            if L not in x or L not in y: continue
            A = set(x[L]); B = list(y[L])
            if len(B) < 6: continue
            # 目标：预测 B 里的第 6 位（权重最低的，也是最可能冷的）
            target = B[5]
            cand = None
            for a in A:
                if a in cues and cues[a]:
                    cand = cues[a][0][0]; break
            if cand is None: continue
            n += 1
            if cand == target: hit += 1
            if top_prior == target: bh += 1
        if n < 20: continue
        total_hit+=hit; total_n+=n; base_hit+=bh
        print(f"L{L:>2} {n:>10} {hit:>6} {hit/n:>6.1%} {bh/n:>13.1%} {(hit/n)/max(1e-9,bh/n):>6.2f}x")
    if total_n:
        print(f"\n合计: n={total_n} 命中={total_hit} 准确率={total_hit/total_n:.1%} "
              f"基线={base_hit/total_n:.1%} 提升={(total_hit/max(1,bh))/max(1,total_n/base_hit) if base_hit else 0:.2f}x" )

if __name__ == "__main__":
    if sys.argv[1] == "build": build(sys.argv[2], sys.argv[3])
    else: eval_model(sys.argv[2], sys.argv[3])
