#!/usr/bin/env python3
"""抓取逐 token 路由 trace。用法: capture.py <base_url> <out_jsonl>
每段最后一段 decode 的 token id 序列由服务端日志无法直接拿到，
所以这里只负责发请求并记录每段的 token 数；trace 由引擎 DS4_TRACE 写二进制。
"""
import json, sys, time, urllib.request, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jobset import JOBS, SEG_TOKENS

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8163"
OUT  = sys.argv[2] if len(sys.argv) > 2 else "/tmp/cluster_segments.jsonl"
KEY  = "sk-dsv41-7xX7qByqRfdjLhjisE6-40GUoNeBQdiz"

def ask(prompt, maxtok):
    b = {"model": "x", "messages": [{"role": "user", "content": prompt}],
         "max_tokens": maxtok, "temperature": 0}
    r = urllib.request.Request(BASE + "/v1/chat/completions",
        data=json.dumps(b).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t0 = time.time()
    o = json.loads(urllib.request.urlopen(r, timeout=3600).read())
    dt = time.time() - t0
    u = o["usage"]
    return u.get("completion_tokens", 0), dt

# 预热（trace 只关心 decode，但预热让段间状态一致）
ask("warmup " + str(time.time()), 16)

with open(OUT, "w") as f:
    for i, (jid, jname, prompt) in enumerate(JOBS):
        n, dt = ask(prompt, SEG_TOKENS)
        rec = {"idx": i, "id": jid, "name": jname, "tokens": n, "sec": round(dt, 1)}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(f"[{i+1}/{len(JOBS)}] {jid:16s} {n:4d} tok  {dt:6.1f}s")
print("DONE", OUT)
