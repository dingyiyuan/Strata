#!/usr/bin/env python3
"""Multi-request decode soak: median/mean/range over a fixed prompt set.

Usage: python3 tools/dsv41/bench/soak.py <tag> [n_prompts] [max_tokens]
Writes the raw samples to /tmp/soak_<tag>.json for later comparison.

WHY a warmup run first: the engine is --lazy and reads 118 GB on the first request,
so a cold session measures disk, not decode. Always throw away the first round.
"""
import json, statistics, sys, time, urllib.request

API = "http://127.0.0.1:8160"
KEY = "sk-dsv41-7xX7qByqRfdjLhjisE6-40GUoNeBQdiz"
QS = [
    "Explain how TCP congestion control works and compare cubic with bbr in detail.",
    "Write a Python asyncio server that handles 10000 concurrent connections, with explanation.",
    "Describe how garbage collectors work in modern JVMs, covering G1 and ZGC.",
    "Explain the CAP theorem and give real database examples for each tradeoff.",
    "Write a detailed explanation of transformer attention with the math.",
    "How does a modern SSD wear-leveling algorithm work? Explain in detail.",
]


def one(prompt, max_tokens):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(API + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t = time.time()
    out = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    dt = time.time() - t
    n = out.get("usage", {}).get("completion_tokens", 0)
    return n / dt if dt else 0.0


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "run"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else len(QS)
    mt = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    speeds = []
    for i in range(n):
        s = one(QS[i % len(QS)], mt)
        speeds.append(s)
        print(f"  {tag} #{i+1}: {s:.2f}", flush=True)
    print(f"{tag}: median {statistics.median(speeds):.2f} mean {statistics.mean(speeds):.2f} "
          f"range {min(speeds):.2f}-{max(speeds):.2f}")
    with open(f"/tmp/soak_{tag}.json", "w") as f:
        json.dump({"tag": tag, "speeds": speeds}, f)


if __name__ == "__main__":
    main()
