#!/usr/bin/env python3
"""ab30.py - run the qa30 question bank against one endpoint/config and record the score.

    python3 ab30.py <base_url> <tag> [--repeat N] [--max-tokens 96] [--out DIR]

Examples
    python3 ab30.py http://127.0.0.1:8160 baseline
    python3 ab30.py http://127.0.0.1:8165 mtp-on --repeat 3

What it writes
    /tmp/ab30_<tag>.json                 full record (every answer, every repeat)
    /data/strata-new/docs/QA_AB_RESULTS.jsonl   one summary JSON line, appended

Reproducibility note
--------------------
The engine is not byte-deterministic even at temperature=0: wording drifts between runs while
the content usually stays right.  That is exactly why scoring is content-based (see qa30.py)
and why ``--repeat`` reports several different numbers instead of "identical or not":

    pass_rate        fraction of ALL attempts judged correct          (main metric)
    per_q_rate       mean over questions of (correct attempts / attempts)
    pass_at_1        questions whose FIRST attempt was judged correct
    any_pass         questions judged correct at least once           (lenient upper bound)
    all_pass         questions correct on EVERY attempt               (strict lower bound)
    flaky            questions that passed on some attempts but not all  <-- the instability
                     signal you actually want when comparing configs

Under a deterministic engine all four agree; any gap between all_pass and any_pass is the
engine's own run-to-run variance, not a config difference.  Compare configs on pass_rate
(or on all_pass when you only trust answers that reproduce).

Constraints honoured: this script only speaks HTTP to the endpoint you give it.  It never
starts/stops a service, never touches a GPU, and never sets CUDA/GPU env vars.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qa30  # noqa: E402  (local import: same bench/ directory)

RESULTS_JSONL = "/data/strata-new/docs/QA_AB_RESULTS.jsonl"
TMP_JSON = "/tmp/ab30_{tag}.json"
REQUEST_TIMEOUT = 1800.0   # per request; a 3B-class model on a slow backend can take minutes


# --------------------------------------------------------------------------------------------
# per-question execution
# --------------------------------------------------------------------------------------------

def run_question(base_url: str, q: dict, repeat: int, max_tokens: int,
                 timeout: float, verbose: bool = False) -> dict:
    """Ask one question ``repeat`` times; return the record (answers + verdicts)."""
    attempts = []
    for k in range(repeat):
        t0 = time.time()
        rec = {"attempt": k + 1, "ok": False, "answer": "", "error": None, "elapsed": 0.0}
        try:
            got = qa30.ask(base_url, q["prompt"], max_tokens=max_tokens, timeout=timeout)
            rec["answer"] = got["text"]
            rec["reasoning"] = got["reasoning"]
            rec["usage"] = got.get("usage") or {}
            rec["elapsed"] = round(got["elapsed"], 2)
            ok, detail = qa30.check_answer(q, got["text"])
            rec["ok"] = bool(ok)
            rec["reason"] = detail
            if verbose:
                print("      attempt %d: %s (%.1fs) %r"
                      % (k + 1, "ok" if ok else "MISS", rec["elapsed"],
                         (rec["answer"] or "")[:90].replace("\n", " ")), flush=True)
        except Exception as exc:  # a dead backend must not kill the whole run
            rec["elapsed"] = round(time.time() - t0, 2)
            rec["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:400])
            rec["reason"] = "request failed"
            if verbose:
                print("      attempt %d: ERROR %s" % (k + 1, rec["error"][:120]), flush=True)
        attempts.append(rec)

    n_ok = sum(1 for a in attempts if a["ok"])
    first = attempts[0]["ok"] if attempts else False
    rec = {
        "id": q["id"],
        "type": q["type"],
        "answer_desc": q["answer_desc"],
        "attempts": attempts,
        "n": len(attempts),
        "n_ok": n_ok,
        "rate": (n_ok / len(attempts)) if attempts else 0.0,
        "pass_at_1": first,
        "any_pass": n_ok > 0,
        "all_pass": n_ok == len(attempts) and bool(attempts),
        "flaky": 0 < n_ok < len(attempts),
        "errors": sum(1 for a in attempts if a["error"]),
    }
    return rec


# --------------------------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------------------------

def aggregate(records) -> dict:
    """Roll per-question records up into the numbers the report prints."""
    total_attempts = sum(r["n"] for r in records)
    ok_attempts = sum(r["n_ok"] for r in records)
    questions = len(records)

    by_type = {}
    for r in records:
        t = by_type.setdefault(r["type"], {
            "questions": 0, "attempts": 0, "ok_attempts": 0,
            "pass_at_1": 0, "all_pass": 0, "any_pass": 0, "flaky": [], "failed": []})
        t["questions"] += 1
        t["attempts"] += r["n"]
        t["ok_attempts"] += r["n_ok"]
        t["pass_at_1"] += int(r["pass_at_1"])
        t["all_pass"] += int(r["all_pass"])
        t["any_pass"] += int(r["any_pass"])
        if r["flaky"]:
            t["flaky"].append(r["id"])
        if not r["all_pass"]:
            t["failed"].append(r["id"])
    for t in by_type.values():
        t["pass_rate"] = (t["ok_attempts"] / t["attempts"]) if t["attempts"] else 0.0
        t["all_pass_rate"] = t["all_pass"] / t["questions"] if t["questions"] else 0.0

    return {
        "questions": questions,
        "attempts": total_attempts,
        "ok_attempts": ok_attempts,
        "pass_rate": (ok_attempts / total_attempts) if total_attempts else 0.0,
        "per_q_rate": (sum(r["rate"] for r in records) / questions) if questions else 0.0,
        "pass_at_1": sum(int(r["pass_at_1"]) for r in records),
        "any_pass": sum(int(r["any_pass"]) for r in records),
        "all_pass": sum(int(r["all_pass"]) for r in records),
        "flaky": [r["id"] for r in records if r["flaky"]],
        "errors": sum(r["errors"] for r in records),
        "slowest": sorted(
            [(round(max((a["elapsed"] for a in r["attempts"]), default=0.0), 1), r["id"])
             for r in records], reverse=True)[:3],
        "by_type": by_type,
    }


def print_report(tag, base_url, repeat, records, stats) -> None:
    n = stats["questions"]
    print()
    print("=" * 78)
    print("ab30  tag=%s  endpoint=%s  repeat=%d" % (tag, base_url, repeat))
    print("=" * 78)
    print("pass_rate      %5.1f%%   (%d/%d attempts correct)"
          % (100.0 * stats["pass_rate"], stats["ok_attempts"], stats["attempts"]))
    print("per-question   %5.1f%%   (mean of each question's own success rate)"
          % (100.0 * stats["per_q_rate"]))
    print("pass_at_1      %5.1f%%   (%d/%d first attempts correct)"
          % (100.0 * stats["pass_at_1"] / n, stats["pass_at_1"], n))
    print("any_pass       %5.1f%%   (%d/%d correct at least once  <- lenient)"
          % (100.0 * stats["any_pass"] / n, stats["any_pass"], n))
    print("all_pass       %5.1f%%   (%d/%d correct every attempt  <- strict)"
          % (100.0 * stats["all_pass"] / n, stats["all_pass"], n))
    if stats["errors"]:
        print("errors         %d failed requests" % stats["errors"])
    print()
    print("  %-6s %3s %8s %8s %8s %8s" % ("type", "n", "attempts", "pass%", "all_pass", "any_pass"))
    for t, st in stats["by_type"].items():
        print("  %-6s %3d %8d %7.1f%% %7d/%d %7d/%d"
              % (t, st["questions"], st["attempts"], 100.0 * st["pass_rate"],
                 st["all_pass"], st["questions"], st["any_pass"], st["questions"]))

    flaky = stats["flaky"]
    if flaky:
        print("\nflaky (passed some attempts, not all): %s" % ",".join(map(str, flaky)))

    failed = [r for r in records if not r["all_pass"]]
    if failed:
        print("\nfailures (%d):" % len(failed))
        for r in failed:
            # show the most informative attempt: a failing one if any, else the first
            pick = next((a for a in r["attempts"] if not a["ok"]), r["attempts"][0])
            snippet = (pick["answer"] or pick["error"] or "").replace("\n", " ")[:150]
            print("  #%-2d %-5s %d/%d ok  expected %-28s | got: %s"
                  % (r["id"], r["type"], r["n_ok"], r["n"], r["answer_desc"], snippet))
    else:
        print("\nno failures")
    if stats["slowest"]:
        print("\nslowest questions (max seconds per attempt): %s"
              % ", ".join("#%d %.1fs" % (qid, el) for el, qid in stats["slowest"]))


def _summary(tag, base_url, repeat, max_tokens, stats, started, finished, duty) -> dict:
    return {
        "tag": tag,
        "base_url": base_url,
        "repeat": repeat,
        "max_tokens": max_tokens,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(started)),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(finished)),
        "duration_s": round(finished - started, 1),
        "questions": stats["questions"],
        "attempts": stats["attempts"],
        "ok_attempts": stats["ok_attempts"],
        "pass_rate": round(stats["pass_rate"], 4),
        "per_q_rate": round(stats["per_q_rate"], 4),
        "pass_at_1": stats["pass_at_1"],
        "any_pass": stats["any_pass"],
        "all_pass": stats["all_pass"],
        "flaky": stats["flaky"],
        "errors": stats["errors"],
        "by_type": {t: {"questions": st["questions"], "attempts": st["attempts"],
                        "pass_rate": round(st["pass_rate"], 4),
                        "all_pass": st["all_pass"], "any_pass": st["any_pass"],
                        "failed": st["failed"], "flaky": st["flaky"]}
                    for t, st in stats["by_type"].items()},
        "slowest": [{"id": qid, "sec": el} for el, qid in stats["slowest"]],
        "duty": duty,
        "qa30_bank": len(qa30.QUESTIONS),
    }


# --------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="A/B the qa30 question bank against one endpoint/config.")
    ap.add_argument("base_url", help="e.g. http://127.0.0.1:8160 (or .../v1)")
    ap.add_argument("tag", help="short label for this arm, used in filenames")
    ap.add_argument("--repeat", type=int, default=1, metavar="N",
                    help="attempts per question (default 1); reports pass_rate / any_pass / all_pass")
    ap.add_argument("--max-tokens", type=int, default=96, metavar="N",
                    help="max_tokens per request (default 96; reasoning answers need more)")
    ap.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT, metavar="SEC",
                    help="per-request timeout (default %d s)" % int(REQUEST_TIMEOUT))
    ap.add_argument("--only", metavar="IDS",
                    help="comma-separated question ids to run (debugging; default all 30)")
    ap.add_argument("--jsonl", default=RESULTS_JSONL, help="summary jsonl to append to")
    ap.add_argument("--tmpdir", default="/tmp", help="where ab30_<tag>.json is written")
    ap.add_argument("--no-append", action="store_true", help="do not touch the jsonl log")
    ap.add_argument("--verbose", action="store_true", help="print every attempt as it happens")
    a = ap.parse_args(argv)

    if a.repeat < 1:
        ap.error("--repeat must be >= 1")

    questions = qa30.QUESTIONS
    if a.only:
        want = {int(x) for x in a.only.replace(" ", "").split(",") if x}
        questions = [q for q in questions if q["id"] in want]
        unknown = want - {q["id"] for q in questions}
        if unknown:
            ap.error("unknown question ids: %r" % sorted(unknown))
    if not questions:
        ap.error("no questions selected")

    started = time.time()
    records = []
    n_total = len(questions) * a.repeat
    done = 0
    print("ab30: %d questions x %d attempt(s) = %d requests against %s"
          % (len(questions), a.repeat, n_total, a.base_url), flush=True)

    for q in questions:
        rec = run_question(a.base_url, q, a.repeat, a.max_tokens, a.timeout, a.verbose)
        records.append(rec)
        done += rec["n"]
        # one progress line per question
        if rec["flaky"]:
            verdict = "FLAKY %d/%d" % (rec["n_ok"], rec["n"])
        elif rec["all_pass"]:
            verdict = "ok    %d/%d" % (rec["n_ok"], rec["n"])
        else:
            verdict = "FAIL  %d/%d" % (rec["n_ok"], rec["n"])
        secs = sum(x["elapsed"] for x in rec["attempts"])
        print("[%2d/%2d] q%-2d %-5s %-11s %5.0fs  (%d/%d requests)"
              % (records.index(rec) + 1, len(questions), q["id"], q["type"], verdict, secs,
                 done, n_total), flush=True)
        if not rec["all_pass"]:
            pick = next((x for x in rec["attempts"] if not x["ok"]), rec["attempts"][0])
            print("          expected: %s" % q["answer_desc"])
            print("          got: %s" % (pick["answer"] or pick["error"] or "").replace("\n", " ")[:200], flush=True)

    finished = time.time()
    stats = aggregate(records)
    duty = round(sum(x["elapsed"] for r in records for x in r["attempts"])
                 / max(1e-9, finished - started), 4)
    summary = _summary(a.tag, a.base_url, a.repeat, a.max_tokens, stats,
                       started, finished, duty)

    print_report(a.tag, a.base_url, a.repeat, records, stats)

    payload = {"summary": summary, "questions": records, "bank_size": len(qa30.QUESTIONS)}
    tmp_path = Path(a.tmpdir) / ("ab30_%s.json" % a.tag)
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    print("\nwrote %s" % tmp_path)

    if not a.no_append:
        jl = Path(a.jsonl)
        try:
            jl.parent.mkdir(parents=True, exist_ok=True)
            with open(jl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(summary, ensure_ascii=False) + "\n")
            print("appended summary to %s" % jl)
        except OSError as exc:
            print("WARNING: could not append to %s: %s" % (jl, exc), file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
