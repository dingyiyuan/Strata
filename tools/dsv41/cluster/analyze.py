#!/usr/bin/env python3
"""解析 DS4_TRACE 并统计专家簇现象。用法: analyze.py <trace.bin> <segments.jsonl>"""
import sys, struct, json, math
from collections import defaultdict

def parse(path):
    """返回 events[(layer, [ids...], is_prefill)]，按写入顺序"""
    ev = []
    with open(path, 'rb') as f:
        data = f.read()
    i = 0; n = len(data)
    while i < n:
        b0 = data[i]; i += 1
        if b0 & 0x80:                      # prefill: u8(layer|0x80), u16 T, T*k int16
            layer = b0 & 0x7f
            T = data[i] | (data[i+1] << 8); i += 2
            cnt = T * 6
            ids = struct.unpack_from('<%dh' % cnt, data, i); i += cnt * 2
            ev.append((layer, list(ids), True))
        else:                              # decode: u8 layer, u8 T, T*k int16
            layer = b0
            T = data[i]; i += 1
            if T & 0x80:                   # DS4_TRACE_AHEAD 变体，跳过
                T &= 0x7f
                na1 = data[i]; na2 = data[i+1]; i += 2
                i += (T * (na1 + na2)) * 2
                continue
            cnt = T * 6
            ids = struct.unpack_from('<%dh' % cnt, data, i); i += cnt * 2
            ev.append((layer, list(ids), False))
    return ev

def to_tokens(ev):
    """把 decode 事件按 layer 0..39 归组成 token 序列。返回 [{layer: set(ids)}]"""
    toks = []; cur = {}
    for layer, ids, pre in ev:
        if pre: continue
        if layer in cur:                   # 层号重复 -> 新 token 开始
            toks.append(cur); cur = {}
        cur[layer] = set(ids)
    if cur: toks.append(cur)
    return toks

def main():
    trace, segf = sys.argv[1], sys.argv[2]
    ev = parse(trace)
    toks = to_tokens(ev)
    segs = [json.loads(l) for l in open(segf)]
    print(f"events={len(ev)}  decode-tokens={len(toks)}  segments={len(segs)}")
    if not toks: print("NO DECODE TOKENS"); return

    # ---- 1) 相邻 token 重选率（全层平均） ----
    def reselect(tokens, layer=None):
        R = []
        for a, b in zip(tokens, tokens[1:]):
            for L in ((layer,) if layer is not None else a.keys()):
                if L in a and L in b:
                    R.append(len(a[L] & b[L]) / max(1, len(a[L])))
        return R
    R = reselect(toks)
    print(f"\n[1] 相邻 token 重选率: mean={sum(R)/len(R):.3f}  n={len(R)}")
    print(f"    随机基线 ~14% (top6/384)；若显著高于此，说明存在时间聚集")

    # ---- 2) 逐层重选率 ----
    print("\n[2] 逐层相邻 token 重选率")
    per = {}
    for L in range(40):
        r = reselect(toks, L)
        if r: per[L] = sum(r)/len(r)
    for L in range(0, 40, 5):
        row = "  ".join(f"L{l}={per.get(l,float('nan')):.3f}" for l in range(L, min(L+5,40)))
        print("   " + row)
    vals = list(per.values())
    print(f"    层间极差: min={min(vals):.3f}(L{min(per,key=per.get)})  max={max(vals):.3f}(L{max(per,key=per.get)})  spread={max(vals)-min(vals):.3f}")

    # ---- 3) 衰减：滞后 k 的重选率 ----
    print("\n[3] 滞后 k 的重选率衰减（判断簇的半衰期）")
    for k in (1,2,4,8,16,32,64):
        Rk = []
        for a, b in zip(toks, toks[k:]):
            for L in a:
                if L in b: Rk.append(len(a[L] & b[L]) / max(1, len(a[L])))
        if Rk: print(f"    lag={k:3d}: {sum(Rk)/len(Rk):.3f}")

    with open('/tmp/cluster_stats.json','w') as f:
        json.dump({"tokens": len(toks), "reselect_mean": sum(R)/len(R),
                   "per_layer": per}, f, indent=1)
    print("\nstats -> /tmp/cluster_stats.json")

if __name__ == "__main__":
    main()
