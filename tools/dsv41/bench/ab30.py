#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A/B quality runner: same 30-question quiz, different engine configs.

Run it once per configuration (e.g. before/after a quant or kernel change) and
compare the JSON/JSONL results. Judging is semantic-regex based (see qa30.py),
NOT string equality — temperature=0 output still drifts in wording.

Usage:
    python3 ab30.py <base_url> <tag> [--repeat N] [--max-tokens T] [--out DIR]

Examples:
    python3 ab30.py http://127.0.0.1:8160 base
    python3 ab30.py http://127.0.0.1:8160 iq2xxs-rc4 --repeat 3

Outputs:
    /tmp/ab30_<tag>.json                      full run (answers + judge + stats)
    /data/strata-new/docs/QA_AB_RESULTS.jsonl one summary line appended per run

Exit codes: 0 = run completed (regardless of accuracy), 2 = usage error,
            3 = every question failed to get any answer (engine likely down).
"""
import argparse
import datetime as _dt
import json
import os
import statistics
import sys
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qa30  # noqa: E402

DEFAULT_JSONL = "/data/strata-new/docs/QA_AB_RESULTS.jsonl"
TIMEOUT = 1800          # per single request, as specified
INTER_QUESTION_SLEEP = 0.0


# ------------------------------------------------------------------ asking ----
def ask_once(base_url, prompt, max_tokens, timeout=TIMEOUT):
    """One request. Never raises: returns (answer, elapsed_s, error_or_None)."""
    t0 = time.time()
    try:
        ans = qa30.ask(base_url, prompt, max_tokens=max_tokens, timeout=timeout)
        return ans, time.time() - t0, None
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        return "", time.time() - t0, "HTTP %s %s %s" % (exc.code, exc.reason, detail)
    except urllib.error.URLError as exc:
        return "", time.time() - t0, "URLError: %s" % exc.reason
    except Exception as exc:  # timeout, JSON, IndexError, ...
        return "", time.time() - t0, "%s: %s" % (type(exc).__name__, exc)


def run_question(base_url, q, repeat, max_tokens, timeout=TIMEOUT):
    """Run one question `repeat` times; return per-attempt records + verdicts."""
    attempts = []
    for i in range(repeat):
        ans, elapsed, err = ask_once(base_url, q["prompt"], max_tokens, timeout)
        ok, why = (False, "error") if err else qa30.judge_one(q["patterns"], ans)
        attempts.append({
            "attempt": i + 1,
            "answer": ans,
            "correct": bool(ok),
            "reason": why,
            "elapsed_s": round(elapsed, 3),
            "error": err,
        })
        if err:
            break  # a dead engine will not answer attempt 2 either
    n_ok = sum(1 for a in attempts if a["correct"])
    n_done = len(attempts)
    return {
        "id": q["id"],
        "type": q["type"],
        "prompt": q["prompt"],
        "answer_desc": q["answer_desc"],
        "attempts": attempts,
        "n_attempts": n_done,
        "n_requested": repeat,
        "pass@once": n_ok >= 1,          # at least one attempt correct
        "all_correct": n_done == repeat and n_ok == repeat,  # every attempt right
        "n_correct_attempts": n_ok,
        "first_answer": attempts[0]["answer"] if attempts else "",
        # first-attempt correctness is the fair apples-to-apples number when
        # repeat=1 vs repeat=3 runs are compared
        "first_correct": bool(attempts and attempts[0]["correct"]),
        "first_error": attempts[0]["error"] if attempts else "not run",
    }


# ------------------------------------------------------------------ report ----
def aggregate(rows, repeat):
    """Build the summary dict consumed by score_answers + reporting."""
    by_type = {}
    for r in rows:
        t = r["type"]
        d = by_type.setdefault(t, {"total": 0, "first_correct": 0,
                                   "pass@once": 0, "all_correct": 0,
                                   "repeated": 0})
        d["total"] += 1
        d["first_correct"] += int(r["first_correct"])
        d["pass@once"] += int(r["pass@once"])
        d["all_correct"] += int(r["all_correct"])
        if repeat > 1:
            d["repeated"] += 1
    for d in by_type.values():
        d["acc_first"] = round(d["first_correct"] / d["total"], 4) if d["total"] else None
        d["acc_pass@once"] = round(d["pass@once"] / d["total"], 4) if d["total"] else None
        d["acc_all"] = (round(d["all_correct"] / d["total"], 4)
                        if d["total"] else None)
    return by_type


def fmt_pct(x):
    return "n/a" if x is None else "%5.1f%%" % (100.0 * x)


def print_report(tag, base_url, rows, repeat, agg, elapsed_total):
    n = len(rows)
    first_ok = sum(r["first_correct"] for r in rows)
    pass_once = sum(r["pass@once"] for r in rows)
    all_ok = sum(r["all_correct"] for r in rows)
    timeouts = sum(1 for r in rows for a in r["attempts"] if a["error"])
    lat = [a["elapsed_s"] for r in rows for a in r["attempts"] if not a["error"]]

    print("\n" + "=" * 74)
    print("A/B QA SUMMARY   tag=%s   url=%s   repeat=%d" % (tag, base_url, repeat))
    print("=" * 74)
    print("  overall      : %d/%d correct on first attempt  (%s)"
          % (first_ok, n, fmt_pct(first_ok / n if n else None)))
    if repeat > 1:
        print("  at least 1 ok: %d/%d  (%s)" % (pass_once, n, fmt_pct(pass_once / n)))
        print("  all %-2d   ok : %s/%d" % (repeat, all_ok, n))
    print("  by type      :")
    print("    %-8s %5s %8s %10s %10s" % ("type", "n", "first", "pass@once", "all-correct"))
    for t in qa30.TYPES:
        d = agg.get(t)
        if not d:
            continue
        print("    %-8s %5d %9s %9s %9s"
              % (t, d["total"], fmt_pct(d["acc_first"]),
                 fmt_pct(d["acc_pass@once"]), fmt_pct(d["acc_all"])))
    if lat:
        print("  latency      : median %.1fs  max %.1fs  (n=%d)"
              % (statistics.median(lat), max(lat), len(lat)))
    if timeouts:
        print("  !! %d request(s) failed (timeouts/HTTP errors)" % timeouts)
    print("  wall clock   : %.1fs" % elapsed_total)

    fails = [r for r in rows if not r["first_correct"]]
    if fails:
        print("\n  FAILURES (%d):" % len(fails))
        for r in fails:
            a = r["attempts"][0] if r["attempts"] else {}
            got = (a.get("answer") or "<no answer>").replace("\n", " ")[:70]
            print("    Q%-2d %-8s want=%-26s got=%r"
                  % (r["id"], r["type"], r["answer_desc"][:26], got))
            if a.get("error"):
                print("        error: %s" % a["error"][:160])
    else:
        print("\n  no failures — every question answered correctly.")
    print("=" * 74)


# -------------------------------------------------------------------- main ----
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Run the 30-question quality quiz against one engine config.")
    ap.add_argument("base_url", help="e.g. http://127.0.0.1:8160 (no /v1 suffix)")
    ap.add_argument("tag", help="label for this config, e.g. base / iq2xxs-rc4")
    ap.add_argument("--repeat", type=int, default=1,
                    help="attempts per question (default 1); >1 records pass@once and all-correct")
    ap.add_argument("--max-tokens", type=int, default=64,
                    help="max_tokens per request (default 64)")
    ap.add_argument("--timeout", type=float, default=TIMEOUT,
                    help="per-request timeout in seconds (default %d)" % TIMEOUT)
    ap.add_argument("--out", default="/tmp",
                    help="directory for ab30_<tag>.json (default /tmp)")
    ap.add_argument("--jsonl", default=DEFAULT_JSONL,
                    help="append summary line here (default %s)" % DEFAULT_JSONL)
    ap.add_argument("--no-jsonl", action="store_true",
                    help="do not append to the shared JSONL log")
    ap.add_argument("--print-answers", action="store_true",
                    help="echo every raw answer (can be long)")
    ap.add_argument("--only", default=None,
                    help="comma separated question ids to run, e.g. 3,9,21 (smoke test)")
    args = ap.parse_args(argv)

    if args.repeat < 1:
        print("error: --repeat must be >= 1", file=sys.stderr)
        return 2

    questions = list(qa30.QUESTIONS)
    if args.only:
        try:
            keep = {int(x) for x in args.only.split(",") if x.strip()}
        except ValueError:
            print("error: --only expects comma separated integers", file=sys.stderr)
            return 2
        questions = [q for q in questions if q["id"] in keep]
        if not questions:
            print("error: --only selected no known question ids", file=sys.stderr)
            return 2

    base_url = args.base_url
    safe_tag = "".join(c if c.isalnum() or c in "-_." else "_" for c in args.tag)
    print("A/B run: tag=%s url=%s questions=%d repeat=%d max_tokens=%d"
          % (args.tag, base_url, len(questions), args.repeat, args.max_tokens))
    print("(temperature=0 fixed; judging is regex-based, not text equality)\n")

    t_start = time.time()
    rows = []
    for q in questions:
        row = run_question(base_url, q, args.repeat, args.max_tokens, args.timeout)
        rows.append(row)
        # one progress line per question
        flag = "PASS" if row["first_correct"] else "FAIL"
        extra = ""
        if args.repeat > 1:
            extra = "  [ok %d/%d]" % (row["n_correct_attempts"], row["n_attempts"])
        if not row["first_correct"]:
            a0 = row["attempts"][0] if row["attempts"] else {}
            snippet = (a0.get("answer") or a0.get("error") or "-")
            snippet = snippet.replace("\n", " ")[:48]
            extra += "  got=%r" % snippet if snippet != "-" else ""
        print("  Q%-2d %-8s %s  want=%-24s%s"
              % (q["id"], q["type"], flag, q["answer_desc"].split("(")[0].strip()[:24],
                 extra), flush=True)
        if args.print_answers:
            for a in row["attempts"]:
                print("        #%d %r" % (a["attempt"], a["answer"][:300]))
        if INTER_QUESTION_SLEEP:
            time.sleep(INTER_QUESTION_SLEEP)

    elapsed_total = time.time() - t_start
    agg = aggregate(rows, args.repeat)
    print_report(args.tag, base_url, rows, args.repeat, agg, elapsed_total)

    # score_answers() is fed the FIRST attempt per question: it is the frozen
    # single-shot view, and stays valid when repeat > 1.
    sa = qa30.score_answers(
        [{"id": r["id"], "answer": r["first_answer"], "error": r["first_error"]}
         for r in rows]
    )

    summary = {
        "first_correct": sum(r["first_correct"] for r in rows),
        "pass@once": sum(r["pass@once"] for r in rows),
        "all_correct": sum(r["all_correct"] for r in rows),
        "by_type": agg,
    }
    record = {
        "schema": 2,
        "tag": args.tag,
        "timestamp": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "base_url": base_url,
        "repeat": args.repeat,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "n_questions": len(rows),
        "elapsed_s": round(elapsed_total, 1),
        "summary": summary,
        "score_answers": {k: sa[k] for k in ("total", "correct", "accuracy",
                                             "by_type", "missing")},
        "failures": [{"id": f["id"], "type": f["type"],
                      "want": f["answer_desc"],
                      "got": f["answer"][:200], "reason": f["reason"]}
                     for f in sa["failures"]],
        "rows": rows,
    }

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "ab30_%s.json" % safe_tag)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    print("\nfull results -> %s" % out_path)

    if not args.no_jsonl:
        line = {
            "ts": record["timestamp"],
            "tag": args.tag,
            "url": base_url,
            "repeat": args.repeat,
            "n": len(rows),
            "first_correct": summary["first_correct"],
            "pass@once": summary["pass@once"],
            "all_correct": summary["all_correct"],
            "acc_first": round(summary["first_correct"] / len(rows), 4) if rows else 0,
            "acc_pass@once": round(summary["pass@once"] / len(rows), 4) if rows else 0,
            "by_type_first": {t: d["acc_first"] for t, d in agg.items()},
            "elapsed_s": record["elapsed_s"],
            "failed_ids": [f["id"] for f in sa["failures"]],
            "detail": out_path,
        }
        try:
            os.makedirs(os.path.dirname(args.jsonl), exist_ok=True)
            with open(args.jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
            print("summary appended -> %s" % args.jsonl)
        except OSError as exc:
            print("warning: could not append to %s: %s" % (args.jsonl, exc),
                  file=sys.stderr)

    if rows and all(not r["attempts"] or all(a["error"] for a in r["attempts"])
                    for r in rows):
        print("\nerror: every request failed — is the engine running?", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
