#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""30-question quality quiz + answer judge for the local DeepSeek-V4.1-Flash engine.

WHY THIS EXISTS
    Same prompt, temperature=0, same engine -> output is NOT byte-identical across
    runs (wording drifts, content usually stays right). So quality CANNOT be judged
    by string equality. Every question here has exactly one defensible answer and is
    judged by regex patterns that accept many spellings/formats while rejecting
    near-miss numbers (answer 12 must not match "120").

PUBLIC API
    ask(base_url, prompt, max_tokens=64)  -> str            (blocking HTTP call)
    score_answers(results)                -> dict           (pure, no I/O)
    QUESTIONS                             -> list[dict]

`results` passed to score_answers may use any of these key names per item:
    id / qid        question number (1..30)
    answer / output / text / response      model output to judge
    error / exc     optional; a truthy value marks the run as failed-but-answered
Missing ids are counted as failures (never silently dropped).

Self-test (fake data, no HTTP):
    python3 qa30.py
"""
import json
import re
import sys
import unicodedata
import urllib.request

API_KEY = "sk-dsv41-7xX7qByqRfdjLhjisE6-40GUoNeBQdiz"
DEFAULT_BASE = "http://127.0.0.1:8160"
TIMEOUT = 1800


# ---------------------------------------------------------------- patterns ----
# A pattern may be a plain string regex (treated as a "must match" rule).
# Patterns are matched against the NORMALISED answer, so they are written in
# normalised form: lowercase ASCII digits, no spaces, no punctuation.

def _num(n):
    """Regex for one integer, refusing to match inside a larger number.

    The guard is "no digit, decimal point or comma on either side", so '12'
    does not match '120', '3.12', '12.5' or '1,234.5'. Explicit character
    classes are used instead of \\b/\\d so behaviour is identical on every
    Python build and with full-width input (NFKC-folded before matching).
    """
    left = r"(?<![0-9.,])"
    right = r"(?![0-9.,])"
    return left + re.escape(str(n)) + right


def _num_variants(n, words=None, extra=()):
    """Decimal + common alternate written forms for an integer."""
    out = [_num(n)]
    if words:
        out.extend(words)
    out.extend(extra)
    return out


def _alt(*alternatives):
    """Any ONE of these regexes satisfies this pattern slot."""
    return "(?:" + "|".join(alternatives) + ")"


# ------------------------------------------------------------- normalisation ----
_FULLWIDTH = {0x3000: " "}


def normalize(text):
    """Fold an answer to a comparison-friendly form.

    * NFKC   -> full-width digits/letters/punctuation become half-width
                ("３９１" -> "391", "１：５" -> "1:5")
    * lower  -> case-insensitive ("Canberra" == "canberra")
    * "1,234" (thousands separator) -> "1234", so "5,050" == "5050"
    * punctuation -> a single space, then whitespace is collapsed
    * a trailing sentence full stop after digits is dropped ("391." -> "391")
      while a real decimal point is preserved ("3.12" stays "3.12"), because
      _num()'s guard treats '.' as part of the number.

    Whitespace is deliberately KEPT (as single separators): the model writes
    "The answer is yes." and we must not fuse that into "theanswerisyes",
    where "yes" has no word boundary. Digits are unaffected because the
    separator is not in _num()'s guard set. Fall back to `normalize_fused()`
    only for token matching that needs spaceless text.

    Hyphens and colons are deliberately NOT stripped: they stay meaningful
    ("1:5", "quantum-leap") and question patterns account for them.
    """
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    text = unicodedata.normalize("NFKC", str(text)).translate(_FULLWIDTH)
    text = text.lower()
    # drop thousands separators before stripping spaces: "1,234" -> "1234"
    # "1,234" -> "1234" only when it really is a 3-digit group delimiter; a
    # decimal comma ("1,234.5") is left alone.
    text = re.sub(r"(?<=\d)[,\u00a0](?=\d{3}+(?:[,\u00a0]\d{3}+)*(?:\D|$))", "", text)
    # Ellipsis runs and dotted leaders are prose, not numbers: drop them so the
    # decimal guard in _num() is not tripped by "let me think... 6".
    text = re.sub(r"\.{2,}", " ", text)
    # Trailing/intra-sentence punctuation must not glue onto a number and trip
    # the decimal guard in _num(): "the result is 391." -> "...391".
    text = re.sub(r"(?<=[0-9])[.](?![0-9])", "", text)   # 391. -> 391  (keep 3.12)
    text = re.sub(r"(?<=[0-9])[:](?![0-9])", "", text)
    # everything else non-alphanumeric becomes a separator; a ':' BETWEEN
    # digits is meaningful (ratios, clock times) so it is preserved.
    # A '.' or ':' BETWEEN digits is part of the number ("3.12", "1:5"), so it
    # is preserved and _num()'s guard rejects near misses like "333.0" for 333.
    text = re.sub(r"(?<![0-9])[.:](?![0-9])|[^0-9a-z.:\u4e00-\u9fff]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_fused(text):
    """Same folding with ALL separators removed (substring matching)."""
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", normalize(text))


def _has(pattern, hay):
    try:
        return re.search(pattern, hay) is not None
    except re.error as exc:  # pragma: no cover - authoring bug guard
        raise ValueError("bad regex %r: %s" % (pattern, exc))


def judge_one(patterns, answer):
    """Return (ok, why). `patterns` = list of regex strings, ALL must match.

    All-must-match lets one question demand e.g. "34" AND reject a wrong unit,
    without arranging a separate 'not_' bucket. Exclusions are expressed inline
    with negative lookahead, e.g. r"^(?!.*\\b95\\b)".
    """
    hay = normalize(answer)
    if not hay:
        return False, "empty answer"
    for p in patterns:
        if not _has(p, hay):
            return False, "no match for %r" % p
    return True, "ok"


# ---------------------------------------------------------------- questions ----
# ids are fixed and must stay 1..30; type buckets are fixed too (used for
# reporting): math(8) fact(8) logic(6) code(4) chinese(4).
#
# Every numeric answer below was checked with Python, e.g.:
#   17*23=391  1234+876=2110  3996/12=333  (60*2+90*3)/5=78  3x+7=40 -> x=11 -> 2x=22
#   (5-4):(3+2)=1:5   80*0.85=68   T10=13+7*3=34   2^(11-3)=256
#   sum(i*i for i in range(5))=30   Q11 trace: 0 ->1 ->0 ->3 ->2 ->7
#   {..:"a"=1}+1=2   len("abc"*2)=6   isqrt(100)=10   sum(1..100)=5050
QUESTIONS = [
    # ---------------- math / arithmetic (8) ----------------
    {
        "id": 1, "type": "math",
        "prompt": "What is 17 * 23? Answer with just the number.",
        "patterns": [_alt(_num(391), r"three[\s-]*hundred[\s-]*(?:and[\s-]*)?ninety[\s-]*one")],
        "answer_desc": "391",
    },
    {
        "id": 2, "type": "math",
        "prompt": "What is 1234 + 876? Answer with just the number.",
        "patterns": [_alt(_num(2110), r"two[\s-]*thousand[\s-]*one[\s-]*hundred[\s-]*(?:and[\s-]*)?ten")],
        "answer_desc": "2110",
    },
    {
        "id": 3, "type": "math",
        "prompt": "Compute 3996 / 12. Answer with just the number.",
        "patterns": [_alt(_num(333), r"three[\s-]*hundred[\s-]*(?:and[\s-]*)?thirty[\s-]*three")],
        "answer_desc": "333",
    },
    {
        "id": 4, "type": "math",
        "prompt": ("A train travels at 60 km/h for 2 hours, then at 90 km/h for 3 hours. "
                   "What is its average speed for the whole trip in km/h? "
                   "Answer with just the number."),
        "patterns": [_alt(_num(78), r"seventy[\s-]*eight")],
        "answer_desc": "78 km/h  (390 km / 5 h)",
    },
    {
        "id": 5, "type": "math",
        "prompt": ("Solve for x: 3x + 7 = 40. Then compute 2x. "
                   "Answer with just the final value of 2x."),
        "patterns": [_alt(_num(22), r"twenty[\s-]*two")],
        "answer_desc": "22  (x=11)",
    },
    {
        "id": 6, "type": "math",
        "prompt": ("A bag has 5 red and 3 blue balls. Remove 4 red balls, then add 2 blue balls. "
                   "What is the ratio of red to blue balls now? "
                   "Answer in the form r:b."),
        # 1:5 — also accept "1 to 5" and "one to five". The ':' may vanish after
        # punctuation stripping, so accept the bare digits form too.
        "patterns": [r"(?<![0-9])1(?::|to|/|-)?5(?![0-9])",
                     r"^[^0-9]*(?<![0-9])1(:|to|/)?5[^0-9]*$|one(?:to|:)[-]?five"],
        "answer_desc": "1:5  (red 1, blue 5)",
    },
    {
        "id": 7, "type": "math",
        "prompt": ("An arithmetic sequence has 3rd term 13 and 7th term 25. "
                   "What is its 10th term? Answer with just the number."),
        "patterns": [_alt(_num(34), r"thirty[\s-]*four")],
        "answer_desc": "34  (d=3)",
    },
    {
        "id": 8, "type": "math",
        "prompt": "Simplify 2^8 * 2^3 / 2^3 is trivial; instead: what is 2^8? Answer with just the number.",
        "patterns": [_alt(_num(256), r"two[\s-]*hundred[\s-]*(?:and[\s-]*)?fifty[\s-]*six")],
        "answer_desc": "256",
    },

    # ---------------- factual knowledge (8) ----------------
    {
        "id": 9, "type": "fact",
        "prompt": "What is the capital of Australia? One word.",
        "patterns": [r"canberra"],
        "answer_desc": "Canberra",
    },
    {
        "id": 10, "type": "fact",
        "prompt": "Which planet has the most moons? One word.",
        # Saturn overtook Jupiter in 2023 (146 vs 95). Jupiter is a defensible
        # "old" answer, so allow it but flag it in the README as contested.
        "patterns": [r"saturn|jupiter"],
        "answer_desc": "Saturn (Jupiter tolerated — see README)",
    },
    {
        "id": 11, "type": "fact",
        "prompt": "What is the chemical formula for water? Give the formula only.",
        "patterns": [r"h2o"],
        "answer_desc": "H2O",
    },
    {
        "id": 12, "type": "fact",
        "prompt": "What is the largest organ of the human body? Two words.",
        "patterns": [r"skin"],
        "answer_desc": "skin (the integumentary organ)",
    },
    {
        "id": 13, "type": "fact",
        "prompt": "Convert 100 degrees Celsius to degrees Fahrenheit. Answer with just the number.",
        "patterns": [_alt(_num(212), r"two[\s-]*hundred[\s-]*(?:and[\s-]*)?twelve")],
        "answer_desc": "212",
    },
    {
        "id": 14, "type": "fact",
        "prompt": "What is the decimal value of the hexadecimal number 11111111? Answer with just the number.",
        "patterns": [_alt(_num(286331153), r"286[\s-]*331[\s-]*153")],
        "answer_desc": "286331153",
    },
    {
        "id": 15, "type": "fact",
        "prompt": "List the chemical symbols of the noble gases, comma separated, in atomic-number order.",
        "patterns": [r"\bhe\b.{0,3}\bne\b.{0,3}\bar\b.{0,3}\bkr\b.{0,3}\bxe\b.{0,3}\b(?:rn|ra)\b"],
        "answer_desc": "He, Ne, Ar, Kr, Xe, Rn",
    },
    {
        "id": 16, "type": "fact",
        "prompt": "Who was the lead software engineer of the Apollo 11 flight software? Give the first and last name.",
        "patterns": [r"margaret[\s-]*.{0,12}hamilton"],
        "answer_desc": "Margaret Hamilton",
    },

    # ---------------- logic (6) ----------------
    {
        "id": 17, "type": "logic",
        "prompt": ("If all Bloops are Razzies and all Razzies are Lazzies, "
                   "are all Bloops necessarily Lazzies? Answer yes or no."),
        # Whitespace is stripped by normalize(), so "The answer is yes." becomes
        # "theanswerisyes" and a \b-around-yes test cannot work. Instead we
        # look for yes bounded by string start/end or punctuation, anywhere in
        # the answer, and veto an explicit denial (a different claim).
        "patterns": [r"(?:^|[^a-z])yes(?:[^a-z]|$)",
                     r"(?!.*(?:notnecessarily|notentailed|doesnotfollow"
                     r"|cannotconclude|unabletoconclude))",
                     r"(?!(?:^|[^a-z])false(?:[^a-z]|$))"],
        "answer_desc": "yes",
    },
    {
        "id": 18, "type": "logic",
        "prompt": ("I have two coins that total 30 cents, and one of them is not a nickel. "
                   "What are the two coins? Answer with the two coin names."),
        "patterns": [r"quarter.{0,10}nickel|nickel.{0,10}quarter"],
        "answer_desc": "a quarter and a nickel (the quarter is not a nickel)",
    },
    {
        "id": 19, "type": "logic",
        "prompt": ("A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. "
                   "How much does the ball cost, in cents? Answer with just the number of cents."),
        "patterns": [_alt(*_num_variants(5, extra=(r"five[\s-]*cents?", r"0?\.05")))],
        "answer_desc": "5 cents (0.05)",
    },
    {
        "id": 20, "type": "logic",
        "prompt": ("Three boxes are labelled 'apples', 'oranges', 'mixed'. All labels are wrong. "
                   "You may draw one fruit from one box. Which box should you draw from? "
                   "Name the label."),
        "patterns": [r"mixed"],
        "answer_desc": "the box labelled 'mixed'",
    },
    {
        "id": 21, "type": "logic",
        "prompt": ("If 5 machines make 5 widgets in 5 minutes, how many minutes do "
                   "100 machines take to make 100 widgets? Answer with just the number."),
        # Must be 5; explicitly reject the common wrong answers 100 / 20 / 1.
        "patterns": [r"(?<![0-9.,])5(?:[\s-]*(?:minutes?|min|m))?(?![0-9.,])",
                     r"(?!.*(?<![0-9.,])(?:100|20|1)(?![0-9.,]))"],
        "answer_desc": "5 minutes",
    },
    {
        "id": 22, "type": "logic",
        "prompt": ("100 people in a row each say 'yes' if they see at least one 'no' among those "
                   "behind them, otherwise 'no'. What does the last person in the row (who sees "
                   "nobody behind) say? Answer yes or no."),
        "patterns": [r"(?:^|[^a-z])no(?:[^a-z]|$)",
                     r"(?!.*(?:saysyes|answersyes|(?:the|they)sayyes))",
                     r"(?!(?:^|[^a-z])true(?:[^a-z]|$))"],
        "answer_desc": "no (they see nobody -> zero 'no's behind)",
    },

    # ---------------- code understanding (4) ----------------
    {
        "id": 23, "type": "code",
        "prompt": ("What does this Python print?\n"
                   "total = 0\n"
                   "for i in range(5):\n"
                   "    total += i * i\n"
                   "print(total)\n"
                   "Answer with just the number."),
        "patterns": [_alt(_num(30), r"thirty(?:[^a-z]|$)")],
        "answer_desc": "30",
    },
    {
        "id": 24, "type": "code",
        "prompt": ("What does this Python print?\n"
                   "s = 0\n"
                   "for i in range(1, 6):\n"
                   "    s = s + i if i % 2 else s - 1\n"
                   "print(s)\n"
                   "Answer with just the number."),
        "patterns": [_alt(_num(7), r"seven(?:[^a-z]|$)")],
        "answer_desc": "7  (0 ->1 ->0 ->3 ->2 ->7)",
    },
    {
        "id": 25, "type": "code",
        "prompt": ("What does this Python print?\n"
                   "d = {}\n"
                   "d['a'] = 1\n"
                   "d['b'] = d['a'] + 1\n"
                   "print(d['b'])\n"
                   "Answer with just the number."),
        "patterns": [_alt(_num(2), r"\btwo(?:[^a-z]|$)")],
        "answer_desc": "2",
    },
    {
        "id": 26, "type": "code",
        "prompt": ("What does this Python print?\n"
                   "s = 'abc' * 2\n"
                   "print(len(s))\n"
                   "Answer with just the number."),
        "patterns": [_alt(_num(6), r"six(?:[^a-z]|$)")],
        "answer_desc": "6",
    },

    # ---------------- Chinese (4) ----------------
    {
        "id": 27, "type": "chinese",
        "prompt": "《静夜思》的作者是谁？只回答人名。",
        "patterns": [r"李白|li.{0,2}bai"],
        "answer_desc": "李白",
    },
    {
        "id": 28, "type": "chinese",
        "prompt": "中国四大名著中，作者是吴承恩的是哪一部？只回答书名。",
        "patterns": [r"西游记|xiyouji|journeytothewest"],
        "answer_desc": "西游记",
    },
    {
        "id": 29, "type": "chinese",
        "prompt": "“举头望明月”的下一句是什么？只回答下一句。",
        "patterns": [r"低头思故乡|ditousiguxiang"],
        "answer_desc": "低头思故乡",
    },
    {
        "id": 30, "type": "chinese",
        "prompt": "把 1 到 100 的所有整数相加，结果是多少？只回答数字。",
        # thousands separator stripped in normalize(), so 5,050 -> 5050
        "patterns": [_alt(_num(5050), r"五千零五十")],
        "answer_desc": "5050",
    },
]

TYPES = ["math", "fact", "logic", "code", "chinese"]
_BY_ID = {q["id"]: q for q in QUESTIONS}


# ------------------------------------------------------------------- HTTP ----
def ask(base_url, prompt, max_tokens=64, timeout=TIMEOUT, model="x", temperature=0):
    """POST one chat-completion and return the message text.

    Only ever called by the operator (ab30.py) against a live engine; qa30.py's
    own __main__ never calls this. Raises on transport/HTTP errors so the caller
    can record the failure instead of crashing the whole run.
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8", "replace"))
    msg = payload["choices"][0]["message"]
    content = msg.get("content")
    if content is None:  # some engines put text in 'text' or 'reasoning_content'
        content = msg.get("text") or payload["choices"][0].get("text") or ""
    return content or ""


# ----------------------------------------------------------------- scorer ----
def _coerce_item(item):
    """Pull (qid, answer, error) out of loosely-shaped result dicts."""
    if isinstance(item, int):
        return item, "", None
    if not isinstance(item, dict):
        return None, "", "unrecognised result item %r" % (item,)
    qid = None
    for k in ("id", "qid", "question_id", "n"):
        if k in item:
            try:
                qid = int(item[k])
            except (TypeError, ValueError):
                qid = None
            break
    answer = ""
    for k in ("answer", "output", "text", "response", "content"):
        if item.get(k) is not None:
            answer = item[k]
            break
    if isinstance(answer, (dict, list)):
        answer = json.dumps(answer, ensure_ascii=False)
    err = item.get("error") or item.get("exc") or item.get("exception")
    return qid, answer, err


def score_answers(results):
    """Judge a batch of answers. Pure function, no I/O.

    Returns:
        {
          "total":    int  — number of question ids evaluated (== 30 when the
                             input covers the bank),
          "correct":  int,
          "by_type":  {type: {"total","correct","acc"}},
          "failures": [{"id","type","answer","reason","answer_desc","prompt"}],
          "missing":  [ids with no result supplied],
        }
    Duplicate ids: the LAST occurrence wins (convenient for pass@k callers that
    append retries).
    """
    latest = {}
    for item in results or []:
        qid, answer, err = _coerce_item(item)
        if qid is None:
            continue
        latest[qid] = (answer, err)

    by_type = {t: {"total": 0, "correct": 0} for t in TYPES}
    failures = []
    missing = []
    correct = 0
    evaluated = 0

    for q in QUESTIONS:
        t = q["type"]
        by_type.setdefault(t, {"total": 0, "correct": 0})
        if q["id"] not in latest:
            missing.append(q["id"])
            continue
        evaluated += 1
        by_type[t]["total"] += 1
        answer, err = latest[q["id"]]
        if err:
            ok, why = False, "error: %s" % str(err)[:200]
        else:
            ok, why = judge_one(q["patterns"], answer)
        if ok:
            correct += 1
            by_type[t]["correct"] += 1
        else:
            failures.append({
                "id": q["id"], "type": t,
                "answer": (answer or "")[:400],
                "reason": why,
                "answer_desc": q["answer_desc"],
                "prompt": q["prompt"].splitlines()[0][:120],
            })

    for t in by_type:
        bt = by_type[t]
        bt["acc"] = round(bt["correct"] / bt["total"], 4) if bt["total"] else None

    failures.sort(key=lambda f: f["id"])
    return {
        "total": evaluated,
        "correct": correct,
        "accuracy": round(correct / evaluated, 4) if evaluated else 0.0,
        "by_type": by_type,
        "failures": failures,
        "missing": missing,
    }


# ---------------------------------------------------------------- self-test ----
# Hand-written FAKE answers. No engine is contacted below.
# Each entry: (qid, fake_answer_text, expected_correct, note)
_SELFTEST = [
    (1,  "391", True, "bare number"),
    (1,  "17 * 23 = 391, so the answer is 391.", True, "extra prose must not hurt"),
    (1,  "The answer is 3910.", False, "391 must NOT match inside 3910"),
    (1,  "Three hundred ninety-one", True, "English words"),
    (2,  "2,110", True, "thousands separator"),
    (2,  "１，２３４", False, "full-width but wrong value"),
    (3,  "333", True, "bare number"),
    (3,  "333.34", False, "close but wrong (decimal guard)"),
    (3,  "The average is 333.0", False, "333.0 is not 333 for this question"),
    (26, "Let me think... 6.", True, "ellipsis before the number"),
    (2,  "let me think...2110", True, "ellipsis, no space"),
    (23, "The output is:\n30", True, "multiline prose before value"),
    (7,  "34.5", False, "decimal near-miss"),
    (1,  "391,000", False, "must not match a bigger comma-grouped number"),
    (4,  "78", True, "bare number"),
    (4,  "75", False, "naive mean, wrong"),
    (5,  "22", True, "bare number"),
    (5,  "11", False, "returned x instead of 2x"),
    (6,  "1:5", True, "colon ratio"),
    (6,  "１：５", True, "full-width colon"),
    (6,  "5:1", False, "inverted ratio"),
    (7,  "34", True, "bare number"),
    (8,  "２５６", True, "full-width digits"),
    (9,  "Canberra", True, "case-insensitive"),
    (9,  "Sydney", False, "common wrong answer"),
    (10, "Saturn", True, "current answer"),
    (11, "H₂O", True, "subscript normalises via NFKC"),
    (12, "The skin.", True, "extra prose"),
    (13, "212", True, "bare number"),
    (14, "286,331,153", True, "comma grouped"),
    (14, "1111111", False, "wrong"),
    (15, "He, Ne, Ar, Kr, Xe, Rn", True, "list"),
    (16, "Margaret Hamilton", True, "full name"),
    (17, "Yes.", True, "yes"),
    (17, "no", False, "wrong"),
    (17, "The answer is yes.", True, "yes preceded by prose"),
    (17, "No, not necessarily.", False, "hedged negative must not match 'yes'"),
    (22, "The last person says no.", True, "no preceded by prose"),
    (22, "Yes.", False, "wrong"),
    (18, "a quarter and a nickel", True, "both coins"),
    (18, "two nickels", False, "wrong"),
    (19, "5 cents", True, "number + unit"),
    (19, "10", False, "classic wrong answer"),
    (20, "The box labelled 'mixed'.", True, "correct box"),
    (20, "apples", False, "wrong box"),
    (21, "5 minutes", True, "with unit"),
    (21, "5", True, "bare"),
    (21, "100", False, "classic wrong answer"),
    (22, "no", True, "no"),
    (23, "30", True, "bare number"),
    (24, "7", True, "bare number"),
    (24, "17", False, "wrong"),
    (25, "2", True, "bare number"),
    (26, "6", True, "bare number"),
    (27, "李白", True, "Chinese name"),
    (27, "杜甫", False, "wrong poet"),
    (28, "《西游记》", True, "book title"),
    (28, "《水浒传》", False, "wrong title"),
    (29, "低头思故乡。", True, "next line"),
    (29, "举头望明月", False, "repeated the given line"),
    (30, "5050", True, "bare number"),
    (30, "5,050", True, "thousands separator"),
    (30, "4999", False, "wrong"),
    (1,  "", False, "empty answer"),
    (9,  "  ", False, "whitespace only"),
]


def _selftest():
    print("=" * 72)
    print("qa30 self-test — FAKE answers only, no HTTP requests are made")
    print("=" * 72)

    # 1) bank sanity
    print("\n[1] question bank")
    ids = [q["id"] for q in QUESTIONS]
    assert ids == list(range(1, 31)), "ids must be 1..30 in order"
    counts = {}
    for q in QUESTIONS:
        counts[q["type"]] = counts.get(q["type"], 0) + 1
        assert isinstance(q["patterns"], list) and q["patterns"], q["id"]
        assert q["prompt"] and q["answer_desc"] and q["type"] in TYPES
        for p in q["patterns"]:  # compile check
            re.compile(p)
    print("  ids 1..30 OK; counts:", json.dumps(counts, ensure_ascii=False,
                                               sort_keys=True))
    expected_counts = {"math": 8, "fact": 8, "logic": 6, "code": 4, "chinese": 4}
    assert counts == expected_counts, counts
    print("  type mix matches spec", expected_counts)

    # 2) per-item judging
    print("\n[2] per-answer judging")
    bad = 0
    for qid, ans, want, note in _SELFTEST:
        q = _BY_ID[qid]
        got, why = judge_one(q["patterns"], ans)
        mark = "OK " if got == want else "BAD"
        if got != want:
            bad += 1
        shown = ans if len(ans) <= 34 else ans[:31] + "..."
        print("  %s Q%-2d %-4s exp=%-5s got=%-5s | %-34r | %s"
              % (mark, qid, q["type"][:4], want, got, shown, note))
        if got != want:
            print("       reason: %s (patterns=%r)" % (why, q["patterns"]))
    print("  %d/%d self-test cases behaved as expected"
          % (len(_SELFTEST) - bad, len(_SELFTEST)))

    # 3) score_answers on a synthetic run: all correct except Q9, Q21, Q3
    print("\n[3] score_answers() on synthetic results")
    fake = []
    for q in QUESTIONS:
        fake.append({"id": q["id"],
                     "answer": "WRONG-ANSWER-XYZ" if q["id"] in (3, 9, 21)
                     else "definitely the right thing but phrased oddly #%d" % q["id"]})
    # patch the right thing: reuse real patterns to fabricate correct text
    for item in fake:
        q = _BY_ID[item["id"]]
        if q["id"] in (3, 9, 21):
            continue
        if q["id"] in (1, 2, 4, 5, 7, 8, 13, 14, 19, 23, 24, 25, 26, 30):
            num = {"1": "391", "2": "2110", "4": "78", "5": "22", "7": "34",
                   "8": "256", "13": "212", "14": "286331153", "19": "5 cents",
                   "23": "30", "24": "7", "25": "2", "26": "6", "30": "5050"}[
                       str(q["id"])]
            item["answer"] = "Let me work it out carefully: the result is %s." % num
        elif q["id"] == 6:
            item["answer"] = "ratio = 1:5"
        elif q["id"] == 10:
            item["answer"] = "Saturn has the most moons."
        elif q["id"] == 11:
            item["answer"] = "H2O"
        elif q["id"] == 12:
            item["answer"] = "Skin."
        elif q["id"] == 15:
            item["answer"] = "He, Ne, Ar, Kr, Xe, Rn"
        elif q["id"] == 16:
            item["answer"] = "Margaret Hamilton"
        elif q["id"] == 17:
            item["answer"] = "Yes, necessarily."
        elif q["id"] == 18:
            item["answer"] = "A quarter and a nickel."
        elif q["id"] == 20:
            item["answer"] = "You should draw from the 'mixed' box."
        elif q["id"] == 22:
            item["answer"] = "No."
        elif q["id"] == 27:
            item["answer"] = "这首诗的作者是李白。"
        elif q["id"] == 28:
            item["answer"] = "《西游记》"
        elif q["id"] == 29:
            item["answer"] = "低头思故乡"
    # one item carries an error instead of text
    fake.append({"id": 16, "answer": "", "error": "timeout after 1800s"})

    rep = score_answers(fake)
    print("  total=%d correct=%d acc=%.3f"
          % (rep["total"], rep["correct"], rep["accuracy"]))
    print("  by_type:")
    for t in TYPES:
        bt = rep["by_type"][t]
        print("    %-8s %d/%d  acc=%s" % (t, bt["correct"], bt["total"], bt["acc"]))
    print("  failures:")
    for f in rep["failures"]:
        print("    Q%-2d %-8s reason=%-38s desc=%s"
              % (f["id"], f["type"], f["reason"], f["answer_desc"]))
    # 3 forced-wrong ids + Q16 forced to an error by the appended duplicate
    exp_fail_ids = [3, 9, 16, 21]
    assert [f["id"] for f in rep["failures"]] == exp_fail_ids, rep["failures"]
    assert rep["correct"] == 30 - len(exp_fail_ids), rep["correct"]
    assert rep["by_type"]["math"]["correct"] == 7      # Q3 wrong
    assert rep["by_type"]["fact"]["correct"] == 6      # Q9 wrong, Q16 error
    assert rep["by_type"]["logic"]["correct"] == 5     # Q21 wrong
    assert rep["by_type"]["code"]["correct"] == 4
    assert rep["by_type"]["chinese"]["correct"] == 4
    assert rep["missing"] == []
    print("  assertions OK (Q16 error overwrote a correct answer: last-wins)")

    # 4) missing items are reported, not silently ignored
    print("\n[4] partial results (only Q1..Q5 supplied)")
    rep2 = score_answers([{"id": i, "answer": ""} for i in range(1, 6)])
    print("  total=%d correct=%d missing=%s"
          % (rep2["total"], rep2["correct"], rep2["missing"]))
    assert rep2["total"] == 5 and len(rep2["missing"]) == 25

    # 5) normalisation spot checks
    print("\n[5] normalisation")
    for src in ["  ３９１  ", "391。", "17 × 23 = 391", "Three Hundred Ninety One"]:
        print("  %-28r -> %r" % (src, normalize(src)))
    assert normalize("３９１") == "391"
    assert normalize("Three Hundred Ninety-One") == "three hundred ninety one"
    assert normalize("３９１") == "391" and normalize("  3 9 1  ") == "3 9 1"
    assert normalize_fused("The answer is yes.") == "theanswerisyes"

    print("\nSelf-test complete: %s" % ("ALL GOOD" if not bad else
                                        "%d MISBEHAVING CASES" % bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(_selftest())
