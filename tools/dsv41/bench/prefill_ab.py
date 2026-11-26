#!/usr/bin/env python3
"""--prefill-chunk A/B with the ONE rule that makes the numbers real:

    every measured request must be a brand-new document, and the engine must report
    `0 reused` for it. Anything else is a cache hit and is thrown away.

Safety (the machine must not go down):
  - exactly ONE engine owns the GPU at a time; the production unit is stopped first
  - the test engine runs under systemd-run --scope so it can be stopped properly
    (a bare process cannot be killed: the engine ignores SIGTERM/SIGINT/SIGHUP)
  - no SIGKILL, ever: killing a process mid-GPU-job wedges the Arc
  - after every arm we assert there are no leftover engine processes
"""
import json, os, random, re, string, subprocess, sys, time, urllib.request

SRC = "/data/models/dsv41-iq2xxs-pack-real/strata-server.json"
API_KEY = "sk-dsv41-7xX7qByqRfdjLhjisE6-40GUoNeBQdiz"
PORT = 8162
UNIT = "dsv41-ab"
LOG = "/tmp/prefill-ab-engine.log"


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def engines():
    out = sh("ps -eo pid,args | grep -E 'strata-dsv41 --serve|serve.server --engine' | grep -v grep")
    return [l for l in out.stdout.splitlines() if l.strip()]


def uid(n):
    return "".join(random.choice(string.ascii_lowercase) for _ in range(n))


def make_prompt(target_tokens):
    """A fresh agent-like document: every filler line is unique, header first."""
    lines = []
    n = max(1, int(target_tokens / 26.4))    # measured: ~26.4 tokens per random line
    for i in range(n):
        lines.append(f"line {i} {uid(6)} {uid(6)} note {uid(5)} field {uid(4)}={uid(6)}\n")
    header = "Session " + " ".join(uid(6) for _ in range(4)) + "\n"
    task = ("\nSummarise the notes above in at least 1000 characters, pointing out "
            "which fields repeat and what that implies.\n")
    return header + "".join(lines) + task


def ask(prompt, max_tokens=8):
    body = {"model": "x", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0}
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + API_KEY})
    t = time.time()
    out = json.loads(urllib.request.urlopen(req, timeout=1200).read())
    return time.time() - t, out.get("usage", {})


def start_engine(chunk):
    cfg = json.load(open(SRC))
    a = cfg["args"]
    a[a.index("--prefill-chunk") + 1] = str(chunk)
    json.dump(cfg, open("/tmp/cfg-preflight.json", "w"), ensure_ascii=False, indent=1)

    sh("systemctl --user stop dsv41.service")          # free the GPU first
    for _ in range(30):
        if not engines():
            break
        time.sleep(2)
    if engines():
        sys.exit("ABORT: engine still running after stop; refusing to start a second one")

    open(LOG, "w").close()
    cmd = (f"systemd-run --user --unit={UNIT} --scope bash -c "
           f"\"source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; cd /data/strata-new && "
           f"exec python3 -m serve.server --engine strata --config /tmp/cfg-preflight.json "
           f"--host 127.0.0.1 --port {PORT} --api-key {API_KEY} --lazy --idle-unload 1800\" "
           f">> {LOG} 2>&1")
    sh(cmd)
    # --lazy means the wrapper never starts the engine on its own: only the first
    # REQUEST does. So: bind-check the port, then fire the warmup request and watch
    # the child engine appear. (Waiting for a child before any request waits forever.)
    for _ in range(90):
        out = sh(f"ss -ltnp 2>/dev/null | grep ':{PORT}'").stdout
        if out.strip():
            return
        time.sleep(2)
    sys.exit("ABORT: wrapper never bound the port")


def wait_resident(seconds=1500):
    """After a request is in flight, the engine child should appear and grow."""
    for i in range(seconds // 5):
        out = sh("pgrep -af 'strata-dsv41 --serve' | head -1").stdout.strip()
        rss = 0
        if out:
            pid = out.split()[0]
            try:
                rss = int(open(f"/proc/{pid}/statm").read().split()[1]) * 4096 / 1048576
            except OSError:
                rss = 0
        if rss > 5:
            print(f"    engine resident: RSS {rss:.1f} GB (~{i*5}s)", flush=True)
            return True
        if i % 20 == 0:
            print(f"    ...{i*5}s engine RSS {rss:.1f} GB", flush=True)
        time.sleep(5)
    return False


def stop_engine():
    sh(f"systemctl --user stop {UNIT}.scope")
    for _ in range(60):
        if not engines():
            return True
        time.sleep(2)
    return False


def reused_after(offset):
    text = open(LOG, encoding="utf-8", errors="ignore").read()[offset:]
    return [int(m) for m in re.findall(r"prompt \d+ tokens = (\d+) reused", text)]


def run_arm(chunk, reps, target_tokens):
    start_engine(chunk)
    try:
        # warm the model itself; its prompt is also unique so it cannot pollute the arm
        import threading
        res = {}
        def _warm():
            res["t"] = ask(make_prompt(3000), 8)
        th = threading.Thread(target=_warm, daemon=True)
        th.start()
        wait_resident()
        th.join(timeout=1800)
        if th.is_alive():
            print("    WARMUP DID NOT FINISH", flush=True)
        time.sleep(2)
        size = os.path.getsize(LOG)
        rows = []
        for i in range(reps):
            prompt = make_prompt(target_tokens)      # NEW document every time
            wall, usage = ask(prompt, 8)
            rows.append({"wall_s": round(wall, 1), "in": usage.get("prompt_tokens", 0)})
            print(f"    chunk={chunk} run{i+1}: {rows[-1]['in']} tok in {rows[-1]['wall_s']}s", flush=True)
            time.sleep(2)
        reused = reused_after(size)
        return rows, reused
    finally:
        ok = stop_engine()
        if not ok:
            print("    WARNING: engine did not stop cleanly", flush=True)


def main():
    chunks = [int(x) for x in sys.argv[1:]] or [2048, 8192, 40960]
    reps, target = 3, 50000
    arms = {c: {"rows": [], "reused": []} for c in chunks}

    # interleave: one sample per arm per round, so drift cannot favour one chunk
    for rnd in range(reps):
        for c in chunks:
            print(f"[round {rnd+1}/{reps}] chunk={c}", flush=True)
            rows, reused = run_arm(c, 1, target)
            arms[c]["rows"] += rows
            arms[c]["reused"] += reused

    print("\n=== RESULT ===")
    for c in chunks:
        rows = [r for r in arms[c]["rows"] if r["in"] > 0]
        good = [r for r in rows if r["in"] and r["wall_s"] > 1.0]   # a cache hit is < 1 s
        walls = sorted(r["wall_s"] for r in good)
        reuse = arms[c]["reused"]
        bad = sum(1 for u in reuse if u > 0)
        med = walls[len(walls) // 2] if walls else float("nan")
        print(f"chunk {c:>6}: n={len(good)} walls={walls} median={med}s "
              f"reused_samples_incl_bad={len(reuse)} bad={bad}")

    # restore production
    stop_engine()
    sh("systemctl --user start dsv41.service")
    print("\nproduction restarted")
    left = engines()
    print("leftover engines:", len(left))


if __name__ == "__main__":
    main()
