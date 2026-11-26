#!/usr/bin/env python3
"""Black-box A/B: does a config change alter the ANSWERS?

Same prompts, temperature 0, fixed max_tokens; prints each answer plus a
similarity summary against a reference file.

Usage:
  quality_ab.py gen <out.json>          # record answers from the running service
  quality_ab.py cmp <ref.json> <new.json>
"""
import json, sys, urllib.request

import os
API = os.environ.get("QA_API", "http://127.0.0.1:8160")
KEY = "sk-dsv41-7xX7qByqRfdjLhjisE6-40GUoNeBQdiz"
PROMPTS = [
    "What is 17 * 23? Answer with just the number.",
    "Write a Python function that reverses a linked list. Code only.",
    "Explain in two sentences why the sky is blue.",
    "Translate to Chinese: The quick brown fox jumps over the lazy dog.",
    "List the first five prime numbers, comma separated.",
    "What is the capital of Australia? One word.",
]


def ask(prompt, max_tokens=120):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(API + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    out = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    return out["choices"][0]["message"].get("content") or ""


def gen(path):
    res = [{"prompt": p, "answer": ask(p)} for p in PROMPTS]
    with open(path, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for r in res:
        print(f"--- {r['prompt'][:48]}\n{r['answer'][:200]}\n")
    print(f"written {path}")


def ratio(a, b):
    """Character-level similarity, cheap and dependency free."""
    if not a and not b:
        return 1.0
    sa, sb = set(a), set(b)
    inter = len(sa & sb)
    return inter / max(1, len(sa | sb))


def cmp(refp, newp):
    ref = json.load(open(refp))
    new = json.load(open(newp))
    same = 0
    for r, n in zip(ref, new):
        if r["answer"].strip() == n["answer"].strip():
            same += 1
            tag = "IDENTICAL"
        else:
            tag = f"DIFF sim={ratio(r['answer'], n['answer']):.3f}"
        print(f"[{tag}] {r['prompt'][:52]}")
        if tag != "IDENTICAL":
            print(f"   ref: {r['answer'][:110]}")
            print(f"   new: {n['answer'][:110]}")
    print(f"\nidentical {same}/{len(ref)}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        gen(sys.argv[2])
    elif cmd == "cmp":
        cmp(sys.argv[2], sys.argv[3])
