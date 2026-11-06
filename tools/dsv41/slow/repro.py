#!/usr/bin/env python3
"""Reproduce the long-session slowdown: a few real requests through the serve layer, per request the rate, the
expert-ring swaps and the window's per-layer time; a request that takes longer than R3_TIMEOUT is abandoned and
counted (the engine never recovers once it stalls, so abandoning is what lets a loop keep going).

usage: repro.py VRAM TAG [extra engine args...]
  R3_TIMEOUT  per-request seconds (default 90)   R3_PORT  preferred port (default 8173, first free above it)
Kept in the repo on purpose: /tmp is wiped by a host restart and the harness took 20 minutes to rebuild each time.
"""
import json, os, re, signal, socket, subprocess, sys, time, urllib.request

VRAM, TAG = sys.argv[1], sys.argv[2]
EXTRA = sys.argv[3:]
OUT = os.environ.get("R3_OUT_DIR", f"/tmp/repro_{TAG}")
PROD = "/data/models/dsv41-iq2xxs-pack-real/strata-server.json"
PACK = "/data/models/dsv41-iq2xxs-pack-mtp2"
TIMEOUT = int(os.environ.get("R3_TIMEOUT", "90"))
PORT = int(os.environ.get("R3_PORT", "8173"))
QS = ["Explain how a transformer attention layer works, with the shapes.",
      "List ten tips for debugging a memory leak in C++.",
      "Write a haiku about autumn, then explain the imagery.",
      "Summarise the causes of the First World War in one paragraph."]


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


def make_cfg(path):
    d = json.load(open(PROD))
    a, i = [], 0
    while i < len(d["args"]):
        k = d["args"][i]
        if k == "--dspark":
            i += 2; continue
        if k == "--pack":
            a += ["--pack", PACK]; i += 2; continue
        if k == "--vram-experts":
            a += ["--vram-experts", VRAM]; i += 2; continue
        a.append(k); i += 1
    d["args"] = a + ["--dspark", os.environ.get("R3_DSPARK", "on")] + EXTRA
    d["log"] = f"{OUT}/engine.log"
    d["slot_save_path"] = f"{OUT}/slots"
    json.dump(d, open(path, "w"), indent=1)


def stats():
    p = f"{OUT}/engine.log"
    if not os.path.exists(p):
        return 0, 0.0, 0.0, None
    txt = open(p, errors="ignore").read()
    sw = re.findall(r"swaps (\d+)", txt)
    dp = re.findall(r"^ds4 prof window per LAYER.*?down\+post ([\d.]+) ms", txt, re.M)
    tp = re.findall(r"^ds4 prof window per LAYER.*?total ([\d.]+) ms", txt, re.M)
    rt = re.findall(r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)", txt)
    return (int(sw[-1]) if sw else 0, float(dp[-1]) if dp else 0.0,
            float(tp[-1]) if tp else 0.0, rt[-1] if rt else None)


def free_port(start):
    for cand in range(start, start + 40):
        with socket.socket() as sk:
            if sk.connect_ex(("127.0.0.1", cand)) != 0:
                return cand
    return start


def main():
    global PORT
    PORT = free_port(PORT)
    os.makedirs(f"{OUT}/slots", exist_ok=True)
    make_cfg(f"{OUT}/cfg.json")
    sh("systemctl --user stop dsv41.service; sleep 3")
    sh(f"rm -f {OUT}/engine.log")
    p = subprocess.Popen(["/usr/bin/python3", "-m", "serve.server", "--engine", "strata", "--config", f"{OUT}/cfg.json",
                          "--host", "127.0.0.1", "--port", str(PORT), "--api-key", "k", "--lazy", "--idle-unload", "3600"],
                         cwd="/data/strata-new", stdout=open(f"{OUT}/server.out", "w"), stderr=subprocess.STDOUT,
                         start_new_session=True)
    open(f"{OUT}/server.pid", "w").write(str(p.pid))
    t0 = time.time()
    while time.time() - t0 < 600:
        if sh(f"curl -sf --max-time 2 http://127.0.0.1:{PORT}/health"):
            break
        time.sleep(1)
    # a leftover engine from an earlier round would hold the VRAM and hang this one's load: wait until no other
    # engine is alive, then force the load with a one-token request and wait for the engine's own start line
    for _ in range(60):
        if not sh("pgrep -f 'strata-dsv41 --serve' | head -1"):
            break
        time.sleep(2)
    print(f"=== {TAG}: vram {VRAM} {' '.join(EXTRA)} (port {PORT}, timeout {TIMEOUT}s) ===", flush=True)
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "temperature": 0}
    rq = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                headers={"Content-Type": "application/json", "Authorization": "Bearer k"})
    try:
        urllib.request.urlopen(rq, timeout=900).read()
    except Exception as e:
        print(f"  !! the load itself failed: {type(e).__name__} - this round is not a measurement", flush=True)
    prev = 0
    nq = int(os.environ.get("R3_NQ", str(len(QS))))
    for r in range(1, nq + 1):
        q = QS[(r - 1) % len(QS)]
        body = {"model": "m", "messages": [{"role": "user", "content": q}], "max_tokens": int(os.environ.get("R3_MAXTOK", "128")), "temperature": 0}
        rq = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                    headers={"Content-Type": "application/json", "Authorization": "Bearer k"})
        t1 = time.time()
        try:
            json.loads(urllib.request.urlopen(rq, timeout=TIMEOUT if r > 1 else max(TIMEOUT, 600)).read())
            ok = True
        except Exception as e:
            ok = False
            # #1 carries the model load (~90 s) - a timeout there is not the bug
            tag = "LOAD" if r == 1 else "STALL"
            print(f"  #{r} {tag} (>{TIMEOUT}s, {type(e).__name__})", flush=True)
        sw, dp, tp, rt = stats()
        if ok:
            print(f"  #{r} {time.time()-t1:6.1f}s | {rt[0] if rt else '?':>4} tok {rt[2] if rt else '?':>6} tok/s | "
                  f"swaps +{sw-prev:5d} (all {sw}) | down+post {dp:5.2f} | total {tp:5.2f} ms/layer", flush=True)
        else:
            print(f"       swaps {sw} (was {prev}), down+post {dp:.2f}, total {tp:.2f} ms/layer", flush=True)
        prev = sw
    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    for _ in range(120):
        if p.poll() is not None:
            break
        time.sleep(0.5)
    time.sleep(2)
    for ln in open(f"{OUT}/engine.log", errors="ignore").read().splitlines():
        if "lane_tlog" in ln or "ring_tlog" in ln:
            print("   >>", ln[:170], flush=True)
    return 0


sys.exit(main())
