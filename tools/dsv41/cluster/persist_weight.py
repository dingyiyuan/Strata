#!/usr/bin/env python3
"""按层持续性计算槽位分配权重。
依据：实测「上一 token 的 6 个专家在本 token 仍被选中的平均个数」= 持续性
     该值高的层，专家更稳定 → 槽位价值更高
输出：每层建议槽位数（保持总量不变）
"""
import sys, json
from collections import defaultdict
sys.path.insert(0, __file__.rsplit('/',1)[0])
from analyze import parse, to_tokens

def per_layer_persistence(trace):
    toks = to_tokens(parse(trace))
    out = {}
    for L in range(40):
        h = n = 0
        for x, y in zip(toks, toks[1:]):
            if L not in x or L not in y: continue
            h += len(set(x[L]) & set(y[L])); n += 1
        if n >= 100: out[L] = h / n
    return out

def allocate(persist, total_slots, nexp=384, min_slots=16):
    """按持续性权重分配。同时用覆盖率曲线做实际增益估算需要 profile，
    这里先用持续性作为权重的简化版。"""
    # 权重 = 持续性；但槽位数不能超过 nexp
    layers = sorted(persist)
    wsum = sum(persist[L] for L in layers)
    alloc = {}
    for L in layers:
        alloc[L] = max(min_slots, int(round(total_slots * persist[L] / wsum)))
    # 归一到总量
    diff = total_slots - sum(alloc.values())
    order = sorted(layers, key=lambda L: -persist[L])
    i = 0
    while diff != 0:
        L = order[i % len(order)]
        if diff > 0 and alloc[L] < nexp: alloc[L] += 1; diff -= 1
        elif diff < 0 and alloc[L] > min_slots: alloc[L] -= 1; diff += 1
        i += 1
        if i > 100000: break
    return alloc

if __name__ == "__main__":
    p = per_layer_persistence(sys.argv[1])
    total = int(sys.argv[2]) if len(sys.argv) > 2 else 1596
    a = allocate(p, total)
    print(f"{'层':>3} {'持续性':>7} {'槽位':>6}")
    for L in sorted(p):
        print(f"L{L:>2} {p[L]:>6.2f}/6 {a[L]:>6}")
    print(f"\n总计 {sum(a.values())} (目标 {total})")
    print(f"持续性最高 5 层: {sorted(p,key=p.get,reverse=True)[:5]}")
    print(f"持续性最低 5 层: {sorted(p,key=p.get)[:5]}")
    json.dump({"persistence": p, "alloc": a}, open('/tmp/persist_alloc.json','w'), indent=1)
    print("-> /tmp/persist_alloc.json")
