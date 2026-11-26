#!/usr/bin/env python3
"""Measure decode speed under a realistic AGENT workload.

The whole session so far measured with 54-2269 token prompts. Real agent use is
different: a large context (code + history, ~50K tokens) and a long answer
(1000+ characters / several hundred tokens). Both phases matter:
  - prefill: how long the user waits before the first token
  - decode : how fast the answer streams (what the 40+ target is about)

The engine is --lazy; the FIRST request after a start reads 118 GB, so this
script always runs a warmup request and discards it.
"""
import argparse, json, os, time, urllib.request

API = os.environ.get("QA_API", "http://127.0.0.1:8160")
KEY = "sk-dsv41-7xX7qByqRfdjLhjisE6-40GUoNeBQdiz"

# A realistic agent context: rules + a code file + a transcript. Repeated to reach ~50K.
BLOCK = '''### Project rules
- Never kill a GPU process while a job is in flight; it wedges the Arc and only a reboot recovers it.
- Always warm the engine before measuring: the first request after a start reads 118 GB from disk.
- Report real numbers from tools/dsv41/speed_stats.py, not from a scratch script.

### File: src/dsv41/ds4_store.hpp (excerpt)
struct ExpertStore {
    bool holds(int layer, int e) const;
    int where(int layer, int e) const;
    void prefetch(int layer, const std::vector<int>& experts);
};

### Transcript
user: why is decode slower than prefill per token here?
assistant: prefill batches many tokens per GEMM, so the per-token cost of the attention
and expert matrices is amortised. decode runs one token at a time, and on this box 13763 of
15360 routed experts live on the CPU lane, so every token pays a serialised memory walk.

'''

TASK = """Based on the project rules and the transcript above, write a detailed engineering
report (at least 1200 characters) covering:
1. Why single-stream decode on this machine is bounded by the CPU expert lane.
2. The three independent pieces of evidence that the 40 tok/s target is out of reach.
3. What a smaller expert set would change, quantitatively.
Use concrete numbers where the context provides them."""


def post(prompt, max_tokens):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(API + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    out = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    dt = time.time() - t0
    u = out.get("usage", {})
    text = out["choices"][0]["message"].get("content") or ""
    return {"wall_s": round(dt, 1), "in": u.get("prompt_tokens", 0),
            "out": u.get("completion_tokens", 0),
            "chars": len(text), "text": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=50000)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--reps", type=int, default=2, help="repeat the measured run")
    ap.add_argument("--tag", default="run", help="nonce tag, keeps prompts unique")
    a = ap.parse_args()

    reps = max(1, int(a.target_tokens / 212))
    target_lines = max(2, int(a.target_tokens / 26.4))   # measured: ~26.4 tokens per random line
    # Every measured request must be a NEW prompt, otherwise the engine reuses the
    # cached prefix and prefill is never actually paid. The SYCL build has no
    # --prompt-cache switch, so uniqueness has to come from the prompt itself.
    import random, string
    rnd = random.Random()
    def uid(n=10):
        return "".join(rnd.choice(string.ascii_lowercase) for _ in range(n))
    # The prompt cache matches a shared PREFIX. A marker at the end of a block is
    # worth ~1 token and never survives the next block's common text. So each block
    # is given its OWN identifiers woven through the prose: every line differs.
    # MEASURED FACT: the engine reuses the state whenever the prompt "continues" it.
    # A unique header alone did NOT break it (11946/11947 still reused); a unique
    # header plus identifiers woven into fixed prose also did not. What DID work
    # (three for three, 0 reused) was every line carrying fresh random text.
    # So build the filler from random tokens and keep the agent-like prose sparse.
    def rnd_line(i):
        return (f"line {i} {uid(6)} {uid(6)} note {uid(5)} "
                f"field {uid(4)}={uid(6)} ok {uid(3)}\n")
    def fresh_prompt():
        """A brand new document each call: every line differs, header first."""
        header = "Session " + " ".join(uid(6) for _ in range(4)) + "\n"
        filler = "".join(rnd_line(i) for i in range(target_lines))
        return header + BLOCK + filler + BLOCK + "\n" + TASK
    print(f"context blocks: {reps} (~{reps*400} tokens) + task\n", flush=True)

    print("warmup (discarded) ...", flush=True)
    w = post("warmup " + uid(24) + "\n" + "".join(rnd_line(i) for i in range(max(2, target_lines // 8))) + "\n" + TASK, 32)
    print(f"  warmup: in={w['in']} tokens, prefill {w['wall_s']}s\n", flush=True)

    rows = []
    for i in range(a.reps):
        r = post(fresh_prompt(), a.max_tokens)
        dec = r["out"] / r["wall_s"] if r["wall_s"] else 0
        pre = r["in"] / r["wall_s"] if r["wall_s"] else 0
        print(f"run {i+1}: in={r['in']} out={r['out']} chars={r['chars']} "
              f"wall={r['wall_s']}s | e2e decode {dec:.2f} tok/s | "
              f"prefill+decode {pre:.0f} tok/s", flush=True)
        print(f"  head: {r['text'][:110]!r}", flush=True)
        rows.append(r)
    with open("/tmp/agent_load.json", "w") as f:
        json.dump([{k: v for k, v in r.items() if k != "text"} for r in rows], f)


if __name__ == "__main__":
    main()
