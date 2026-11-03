#!/usr/bin/env python3
"""两段式（DS4_EXP_2PHASE）的干净 A/B。

上一轮在这里翻过车的两个坑，这个脚本从协议上排掉：
  1) 冷/热缓存混杂 —— 两次运行之间只重启一次，第一次在为 118 GB 专家权重的 readahead 付账。
     对策：每种配置跑 **两次**，只认第二次（热），第一次当预热。
  2) 服务端 KV/slot 命中 —— 同一 token 序列第二次直接 "62279 reused"，报出假速率。
     对策：每次请求尾部加一个唯一 nonce，token 序列不同 -> 绝不可能命中。
     注意 nonce 只改变序列，不影响 118 GB 权重的 page cache（那是按文件页算的）。

另外记的是引擎自报的 prefill ms 与 DS4_PROF 阶段表（内核时间），不是墙钟。
"""
import json, os, re, subprocess, sys, time, urllib.request

CFG = "/data/models/dsv41-iq2xxs-pack-real/strata-server.json"
UNIT = "dsv41.service"
LOG = "/data/strata-new/serve-engine.log"
API = "http://127.0.0.1:8160"
KEY = open("/home/dyy/.config/dsv41/api-key").read().strip()
OUT = sys.argv[3] if len(sys.argv) > 3 else "/tmp/ab2ph"
PROMPT = sys.argv[1]
MAXTOK = int(sys.argv[2]) if len(sys.argv) > 2 else 8
# 顺序控制：先融合后两段式（默认）或反序。上一轮的"撤回"就是栽在反序那条腿上。
REVERSE = os.environ.get("AB_REVERSE") == "1"


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def set_env(on: bool):
    d = json.load(open(CFG))
    env = d.setdefault("env", {})
    if on:
        env["DS4_EXP_2PHASE"] = "1"
        env["DS4_EXP_2PHASE_MINROWS"] = "96"
    else:
        env.pop("DS4_EXP_2PHASE", None)
        env.pop("DS4_EXP_2PHASE_MINROWS", None)
    json.dump(d, open(CFG, "w"), ensure_ascii=False, indent=1)
    return {k: v for k, v in env.items() if "2PHASE" in k}


def wait_health(timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if sh(f"curl -sf --max-time 2 {API}/health").returncode == 0:
            return True
        time.sleep(0.5)
    return False


def restart():
    sh(f"systemctl --user stop {UNIT}; sleep 3")
    sh(f"systemctl --user start {UNIT}")
    if not wait_health():
        print("  !! 服务未就绪")
        return False
    return True


def run_once(tag, nonce):
    txt = open(PROMPT, encoding="utf-8", errors="replace").read() + f"\n\n[nonce {nonce}]"
    body = {"model": "deepseek-v4.1-flash-abliterated-iq2xxs",
            "messages": [{"role": "user", "content": txt}],
            "max_tokens": MAXTOK, "temperature": 0}
    off = os.path.getsize(LOG) if os.path.exists(LOG) else 0
    rq = urllib.request.Request(f"{API}/v1/chat/completions",
                                data=json.dumps(body).encode(),
                                headers={"Content-Type": "application/json",
                                         "Authorization": "Bearer " + KEY})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(rq, timeout=7200).read())
    wall = time.time() - t0
    u = d.get("usage") or {}
    time.sleep(0.5)
    log = open(LOG, encoding="utf-8", errors="replace").read()[off:]
    open(f"{OUT}/{tag}.engine.log", "w", encoding="utf-8").write(log)

    m = re.search(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\)", log)
    tot = re.search(r"expert kernels total ([\d.]+) ms", log)
    types = re.findall(r"expert kernels type (\w+)\s+(\w+)\s+([\d.]+) ms", log)
    act = re.findall(r"two-phase (\S+):(ACTIVE|NO-TAKEOVER|BELOW-MINROWS)(.*)", log)
    r = {"tag": tag, "nonce": nonce, "wall_s": round(wall, 1),
         "prompt_tokens": u.get("prompt_tokens"),
         "reused": int(m.group(2)) if m else None,
         "prefill_ms": int(m.group(4)) if m else None,
         "prefill_tok_s": float(m.group(5)) if m else None,
         "experts_total_ms": float(tot.group(1)) if tot else None,
         "by_type": types,
         "two_phase": sorted({f"{a}:{b}" for a, b, _ in act})}
    print(f"  [{tag}] prompt {r['prompt_tokens']} reused {r['reused']} | "
          f"prefill {r['prefill_ms']} ms = {r['prefill_tok_s']} tok/s | "
          f"experts {r['experts_total_ms']} ms | 2ph={r['two_phase']}")
    return r


os.makedirs(OUT, exist_ok=True)
res = []
COMBOS = [(False, "1-base"), (True, "2-tp")]
if REVERSE:
    COMBOS = [(True, "2-tp"), (False, "1-base")]
for on, name in COMBOS:
    envs = set_env(on)
    print(f"=== {name} (2PHASE env: {envs or 'off'}) ===")
    if not restart():
        sys.exit(1)
    # 第一次：预热（把 118 GB 专家权重读进 page cache），结果只作参考
    r1 = run_once(f"{name}-warm", int(time.time() * 1000) % 10 ** 8)
    # 第二次：热缓存 + 不同 nonce（无 KV 命中）—— 这一条才是判据
    r2 = run_once(f"{name}-hot", int(time.time() * 1000) % 10 ** 8 + 7)
    res += [r1, r2]

json.dump(res, open(f"{OUT}/result.json", "w"), ensure_ascii=False, indent=1)
print("\n================ 判据：热缓存那一次 ================")
hot = [r for r in res if r["tag"].endswith("-hot")]
for r in hot:
    print(f"{r['tag']:10s} prefill {r['prefill_ms']:>7d} ms  {r['prefill_tok_s']:>6.1f} tok/s   "
          f"experts {r['experts_total_ms']:>8.1f} ms  reused={r['reused']}")
if len(hot) == 2 and hot[0]["prefill_ms"] and hot[1]["prefill_ms"]:
    b, t = hot[0]["prefill_ms"], hot[1]["prefill_ms"]
    print(f"\n预填充时间 {b} -> {t} ms   ({b / t:.2f}x)   吞吐 {hot[0]['prefill_tok_s']:.1f} -> "
          f"{hot[1]['prefill_tok_s']:.1f} tok/s")
    if hot[0]["experts_total_ms"] and hot[1]["experts_total_ms"]:
        eb, et = hot[0]["experts_total_ms"], hot[1]["experts_total_ms"]
        print(f"专家内核  {eb:.1f} -> {et:.1f} ms   ({eb / et:.2f}x)   省下 {eb - et:.1f} ms")
print(f"\n原始日志在 {OUT}/")
