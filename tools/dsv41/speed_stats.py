#!/usr/bin/env python3
"""poorseek (strata dsv41) 测速统计：解码 + 预填充，写入/追加 JSONL 历史。

用法:
  speed_stats.py run [--tag NAME] [--port 8160]     # 跑一轮测速并记录
  speed_stats.py show [--last N]                    # 打印历史统计（默认最近 10 条）

测项（贪心 temperature=0，各跑一次，取 engine 自报的 decode_tok_s 为准）:
  - decode:  短 prompt "Explain ..." 256 token  -> 解码 tok/s
  - prefill: 唯一 nonce + 约 4K token 长文       -> 预填充 tok/s
  - mtp:     自报 drafting / accepted 比例（若引擎提供）
"""
import argparse, json, os, statistics, sys, time, urllib.request

API = "http://127.0.0.1:8160"
KEY = "sk-dsv41-7xX7qByqRfdjLhjisE6-40GUoNeBQdiz"
OUT = "/data/strata-new/docs/SPEED_STATS.jsonl"
PAD = ("The quick brown fox jumps over the lazy dog while the early bird catches the worm. "
       "Measurement discipline matters: every number needs a unique nonce, a fixed prompt and a warm engine. ")


def post(path, body, key=KEY, timeout=2400):
    req = urllib.request.Request(API + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + key})
    t0 = time.time()
    o = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    return o, time.time() - t0


def metrics():
    try:
        req = urllib.request.Request(API + "/metrics",
                                     headers={"Authorization": "Bearer " + KEY})
        return json.loads(urllib.request.urlopen(req, timeout=30).read())
    except Exception as e:
        return {"error": str(e)}


def one(prompt, max_tokens, tag):
    o, dt = post("/v1/chat/completions",
                 {"model": "x", "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": max_tokens, "temperature": 0})
    u = o.get("usage", {})
    out_t = u.get("completion_tokens") or 0
    in_t = u.get("prompt_tokens") or 0
    rec = {"tag": tag, "wall_s": round(dt, 2), "in": in_t, "out": out_t,
           "e2e_tok_s": round(out_t / dt, 2) if dt else None,
           "text_head": (o["choices"][0]["message"].get("content") or "")[:80]}
    print(f"  [{tag}] wall {dt:.1f}s in {in_t} out {out_t} e2e {rec['e2e_tok_s']} tok/s", flush=True)
    return rec


def run(tag):
    nonce = str(int(time.time()))
    print("预填充测试 ...", flush=True)
    long_prompt = f"[nonce {nonce}] Summarise the passage below in three sentences.\n\n" + PAD * 60
    pre = one(long_prompt, 64, "prefill")

    print("解码测试 ...", flush=True)
    dec = one("Explain in two paragraphs why PCIe bandwidth matters for large language model inference. "
              f"(nonce {nonce})", 256, "decode")
    dec2 = one("Write a short Python function that reverses a linked list, with a brief comment. "
               f"(nonce {nonce})", 256, "decode2")

    m = metrics()
    eng = (m.get("engine") or {}) if isinstance(m, dict) else {}
    reqs = (m.get("requests") or []) if isinstance(m, dict) else []
    dec_speeds = [r.get("decode_tok_s") for r in reqs if r.get("decode_tok_s")]
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tag": tag,
        "prefill": pre, "decode": dec, "decode2": dec2,
        "engine_decode_tok_s": [round(x, 2) for x in dec_speeds] if dec_speeds else None,
        "engine_median": round(statistics.median(dec_speeds), 2) if dec_speeds else None,
        "engine": {k: eng.get(k) for k in ("expert_slots", "drafting", "vram_used_gib") if k in eng},
        "mtp": {k: v for k, v in eng.items() if "draft" in k.lower() or "mtp" in k.lower() or "accept" in k.lower()},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("已记录 ->", OUT, flush=True)
    return rec


def show(last):
    if not os.path.exists(OUT):
        print("还没有记录"); return
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    print(f"{'时间':<20}{'tag':<14}{'解码 e2e':>10}{'引擎中位':>10}{'预填充':>9}{'out':>6}")
    for r in rows[-last:]:
        d = r.get("decode", {})
        p = r.get("prefill", {})
        print(f"{r['ts']:<20}{r.get('tag',''):<14}"
              f"{str(d.get('e2e_tok_s')):>10}{str(r.get('engine_median')):>10}"
              f"{str(p.get('e2e_tok_s')):>9}{str(d.get('out')):>6}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "show"])
    ap.add_argument("--tag", default="manual")
    ap.add_argument("--port", type=int, default=8160)
    ap.add_argument("--last", type=int, default=10)
    a = ap.parse_args()
    API = f"http://127.0.0.1:{a.port}"
    if a.cmd == "run":
        run(a.tag)
    else:
        show(a.last)
