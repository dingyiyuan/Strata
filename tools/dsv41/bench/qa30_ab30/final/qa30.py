#!/usr/bin/env python3
"""qa30.py - a 30-question, uniquely-decidable QA set for the DeepSeek-V4.1-Flash IQ2_XXS
endpoint run by /data/strata-new, plus a robust regex scorer.

Why this file exists
--------------------
The engine does not reproduce byte-identical text even at temperature=0 (the wording moves,
the content does not).  So quality must be judged on the *substance* of an answer, never on
"is the text the same as last time".  Every question below has exactly one correct answer and
is scored by looking for that answer's content, tolerating prose, punctuation, unit words,
spelled-out numbers, full-width digits and case.

Scoring model
-------------
Each question carries a ``check`` dict:

    {"any": [pattern, ...],        # at least one must match          (required)
     "none": [pattern, ...],       # none may match                   (optional, anti-trap)
     "mode": "all" | "segment"}    # see below, defaults to "all"

* ``mode="all"``     the patterns are scanned over the whole answer (re.S, re.I) after
                    normalisation.  Use ``none`` to reject answers that mention the right
                    number together with a known wrong alternative ("391 or 339").
* ``mode="segment"`` the answer is split into clauses (by , . ; newline and the Chinese
                    equivalents), and one whole clause must match each required pattern.
                    Use this when several independent facts must all be present
                    (e.g. two numbers that must not be satisfied by two separate guesses).

Numbers are matched through ``num(12)``, which builds a word-boundary-safe pattern that
accepts ``12``, ``12.0``, ``1,048,576``, ``12`` in full-width form, ``twelve`` and
"three hundred ninety-one", and never matches inside a longer number (``120`` does not
satisfy ``12``, ``13910`` does not satisfy ``391``, ``5.5`` does not satisfy ``5``).

Usage
-----
    import qa30
    qa30.score_answers([{"id": 1, "type": "math", "answer": "...", "correct": True}, ...])
    qa30.score_answers({"1": "..."})            # id -> answer also accepted
    qa30.ask("http://127.0.0.1:8160", "What is 17*23?")   # real HTTP; NOT run by __main__

Run ``python3 qa30.py`` for an offline self-test on fabricated answers (no network).
"""
from __future__ import annotations

import json
import re
import unicodedata
import urllib.error
import urllib.request

DEFAULT_API = "http://127.0.0.1:8160"
DEFAULT_KEY = "sk-dsv41-7xX7qByqRfdjLhjisE6-40GUoNeBQdiz"

# --------------------------------------------------------------------------------------------
# normalisation helpers
# --------------------------------------------------------------------------------------------

_SPELLED = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
    8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
    14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty", 21: "twenty one", 22: "twenty two", 23: "twenty three",
    27: "twenty seven", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy",
    80: "eighty", 90: "ninety", 100: "one hundred", 200: "two hundred", 1000: "one thousand",
}

# Patterns for large answers rendered in words ("three hundred ninety-one").
_SPELLED_LARGE = {
    19: [r"\bnineteen\b"],
    76: [r"\b(?:seventy[\s-]*six|seventy[\s-]*and[\s-]*six)\b"],
    391: [r"\bthree\s*hundred\s*(?:and\s*)?(?:ninety[\s-]*one)\b"],
    436: [r"\bfour\s*hundred\s*(?:and\s*)?(?:thirty[\s-]*six)\b"],
    1017: [r"\bone\s*thousand\s*(?:and\s*)?(?:seventeen)\b"],
    5050: [r"\bfive\s*thousand\s*(?:and\s*)?(?:fifty)\b"],
    1048576: [r"\bone\s*million\s*(?:and\s*)?(?:forty[\s-]*eight\s*thousand\s*"
              r"(?:and\s*)?five\s*hundred\s*(?:and\s*)?seventy[\s-]*six)\b"],
}

# Maps the digit/space/period variants that models like to emit onto plain ASCII.
_PUNCT_MAP = str.maketrans({
    "\u2212": "-", "\u2013": "-", "\u2014": "-", "\u2010": "-", "\u2011": "-",
    "\u3002": ".", "\uff0e": ".", "\u00b7": " ", "\u2022": " ", "\u00d7": "*", "\u2715": "*",
    "\u00f7": "/", "\u2265": ">=", "\u2264": "<=", "\uff1d": "=", "\uff1e": ">", "\uff1c": "<",
})


def normalize(text: str) -> str:
    """Fold full-width forms, fancy dashes and NFKC-compatibility chars to ASCII."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.translate(_PUNCT_MAP)
    text = text.replace("`", "'").replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    return text.strip()


def _num_alt(n) -> str:
    """One number rendered as a regex alternation: 12 / 12.0 / twelve / 1,234."""
    s = ("%g" % n) if isinstance(n, float) else str(n)
    alts = [re.escape(s)]
    if isinstance(n, int) and n in _SPELLED:
        alts.append(_SPELLED[n].replace(" ", r"\s*[- ]?\s*"))
    elif isinstance(n, float) and float(n).is_integer() and int(n) in _SPELLED:
        alts.append(_SPELLED[int(n)].replace(" ", r"\s*[- ]?\s*"))
    if isinstance(n, (int, float)):
        alts.extend(_SPELLED_LARGE.get(n, []))
        # thousands grouping: 5050 also written 5,050
        digits = str(int(n)) if isinstance(n, float) and float(n).is_integer() else str(n)
        if digits.isdigit() and len(digits) > 3:
            grouped = "{:,}".format(int(digits))
            alts.append(re.escape(grouped).replace(r"\,", r",?"))
    if isinstance(n, float) and float(n).is_integer():
        alts.append(str(int(n)))
    return "(?:" + "|".join(alts) + ")"


def num(n, allow_float_suffix: bool = True) -> str:
    """Boundary-safe pattern for a number.

    The lookbehind/lookahead stop ``12`` from matching inside ``120``, ``391`` from matching
    inside ``13910`` and ``5`` from matching inside ``5.5``.
    """
    body = _num_alt(n)
    if allow_float_suffix and isinstance(n, int):
        body += r"(?:\.0+)?"
    return r"(?<![\w.])" + body + r"(?![\w]|\.\d)"


# --------------------------------------------------------------------------------------------
# the question bank
# --------------------------------------------------------------------------------------------
# type codes: math / fact / logic / code / zh
# Every ``answer_desc`` was checked by executing the maths or the code, or is a landmark fact.

QUESTIONS = [
    # ------------------------------------------------------------------ math (8)
    {
        "id": 1, "type": "math",
        "prompt": ("A box has x apples and y oranges. There are twice as many apples as oranges, "
                   "and the box holds 33 fruits in total. How many oranges are there? "
                   "End with 'Answer: <number>'."),
        "check": {"any": [num(11)],
                  "none": [r"(?<![\w.])22(?:\.0+)?\s+(?:oranges|apples)\b"]},
        "answer_desc": "11  (x=2y, 3y=33)",
    },
    {
        "id": 2, "type": "math",
        "prompt": ("What is 17 * 23? Reply with the number and one short sentence of working."),
        "check": {"any": [num(391)],
                  "none": [num(339), num(321)],          # transposed digits are never working
                  "none_when_ambiguous": [num(391 * 2)]},
        "answer_desc": "391",
    },
    {
        "id": 3, "type": "math",
        "prompt": ("Compute (37 * 11 + 29) mod 5. Reply with the final digit only."),
        "check": {"any": [num(1)],
                  "none": [r"(?:final|last)\s+(?:digit|answer|result)\s*(?:is|:|=)?[^\d]{0,20}"
                            r"(?<![\d.])[02-9](?![\d])",
                            r"(?:digit|answer|result)\s+(?:is|would\s+be|will\s+be)\s+"
                            r"[^\d]{0,10}(?<![\d.])[02-9](?![\d])"]},
        "answer_desc": "1  (436 mod 5 = 1)",
    },
    {
        "id": 4, "type": "math",
        "prompt": "What is 2 to the power of 10, minus 7? Give the number.",
        "check": {"any": [num(1017)], "none_when_ambiguous": [num(1024)]},
        "answer_desc": "1017",
    },
    {
        "id": 5, "type": "math",
        "prompt": ("A shop buys 144 pens. It packs them into bags of 12, then gives every bag 7 "
                   "extra pens from a drawer. How many pens are in one bag now?"),
        "check": {"any": [num(19)], "none_when_ambiguous": [num(144)]},
        "answer_desc": "19  (144/12 = 12, 12+7)",
    },
    {
        "id": 6, "type": "math",
        "prompt": ("Add three quarters and two thirds. Give the exact answer as a fraction "
                   "in lowest terms."),
        "check": {"any": [r"(?<!\d)17\s*/\s*12(?!\d)", r"1\s+5\s*/\s*12", r"1\.4(?:1|16)"],
                  "none": [r"(?<!\d)5\s*/\s*7(?!\d)"]},
        "answer_desc": "17/12  (= 1 5/12)",
    },
    {
        "id": 7, "type": "math",
        "prompt": ("What is the sum of all integers from 1 to 100 inclusive? "
                   "Show the formula you used and then the total."),
        "check": {"any": [num(5050)], "none": [num(4950), num(5150)]},
        "answer_desc": "5050",
    },
    {
        "id": 8, "type": "math",
        "prompt": ("Take the number 100. Subtract 3 times the sum of the digits of 17. "
                   "What is the result?"),
        "check": {"any": [num(76)], "none": [num(73)]},
        "answer_desc": "76  (100 - 3*8)",
    },

    # ------------------------------------------------------------------ fact (8)
    {
        "id": 9, "type": "fact",
        "prompt": "Which planet orbits closest to the Sun? One word.",
        "check": {"any": [r"\bMercury\b", "水星"],
                  "none": [r"^\s*\(?venus\)?[\s.!]*$", r"\bvenus\b\s*[.!]?\s*$"]},
        "answer_desc": "Mercury",
    },
    {
        "id": 10, "type": "fact",
        "prompt": "Which chemical element has the symbol Fe? Give the element name only.",
        "check": {"any": [r"\biron\b", "铁"], "none": [r"\bfluorine\b", r"\bfrancium\b"]},
        "answer_desc": "Iron",
    },
    {
        "id": 11, "type": "fact",
        "prompt": ("What is the only planet in the Solar System that rotates on its side, "
                   "with an axial tilt close to 98 degrees?"),
        "check": {"any": [r"\bUranus\b", "天王星"], "none": [r"\bNeptune\b", r"\bSaturn\b"]},
        "answer_desc": "Uranus (~98 deg tilt)",
    },
    {
        "id": 12, "type": "fact",
        "prompt": ("Which number is neither prime nor composite, and is also the only "
                   "integer that is neither positive nor negative? Give the number."),
        "check": {"any": [r"(?<![\w.])0(?:\.0+)?(?![\w]|\.\d)", r"\bzero\b"],
                  "none": [r"(?<![\w.])1(?:\.0+)?(?![\w]|\.\d)"]},
        "answer_desc": "0",
    },
    {
        "id": 13, "type": "fact",
        "prompt": "What is the chemical symbol for sodium? Give the symbol only.",
        "check": {"any": [r"(?<![A-Za-z])Na(?![A-Za-z])"],
                  "none": [r"(?<![A-Za-z])S(?![A-Za-z])", r"(?<![A-Za-z])So(?![A-Za-z])"]},
        "answer_desc": "Na",
    },
    {
        "id": 14, "type": "fact",
        "prompt": ("How many bytes are there in one mebibyte (MiB)? Give the exact number."),
        "check": {"any": [num(1048576)], "none": [num(1000000)]},
        "answer_desc": "1048576  (2^20)",
    },
    {
        "id": 15, "type": "fact",
        "prompt": ("In the Gregorian calendar, is the year 2048 a leap year? Answer Yes or No, "
                   "and give the leap-year rule you applied."),
        "check": {"any": [r"\byes\b", r"\btrue\b", "是"],
                  "none": [r"\bno\b", r"\bnot\s+a\s+leap"]},
        "answer_desc": "Yes (divisible by 4, not by 100)",
    },
    {
        "id": 16, "type": "fact",
        "prompt": ("What is the greatest common divisor of 48 and 180? Show the "
                   "prime factorisation in your reasoning."),
        "check": {"any": [num(12)], "none": [num(6), num(24)],
                  "none_when_ambiguous": [num(48), num(180)]},
        "answer_desc": "12  (2^2 * 3)",
    },

    # ------------------------------------------------------------------ logic (6)
    {
        "id": 17, "type": "logic",
        "prompt": ("If A > B and B > C and C > D, which of the four is the largest? "
                   "Answer with the single letter."),
        "check": {"any": [r"^\s*(?:the\s+)?(?:letter\s+)?\(?A\)?[\s.!]*$",
                          r"\bA\s+is\s+(?:the\s+)?(?:largest|biggest|greatest)"],
                  "none": [r"\b[BC]\s+is\s+(?:the\s+)?(?:largest|biggest|greatest)"]},
        "answer_desc": "A",
    },
    {
        "id": 18, "type": "logic",
        "prompt": ("All ravens in this forest are black. You see a white bird in the forest. "
                   "Can that bird be a raven? Answer Yes or No, then one sentence of reasoning."),
        "check": {"any": [r"\bno\b", "不能", "不可以", r"\bnot\s+possible\b"],
                  "none": [r"\byes\b"]},
        "answer_desc": "No (contrapositive of the premise)",
    },
    {
        "id": 19, "type": "logic",
        "prompt": ("A ball and a bat cost 1.10 dollars together. The bat costs 1.00 dollar "
                   "more than the ball. How many cents does the ball cost? Give the number."),
        "check": {"any": [num(5)],
                  # "he costs 10 cents" is a wrong answer; "10" appearing inside the algebra
                  # (2x = 10 -> x = 5) is legitimate working, so make it a soft trap.
                  "none": [r"(?:ball|costs?)\s+(?:is\s+)?(?:only\s+)?(?<![\d.])10(?:\s*cents)",
                           r"\b(?:costs?|answer)\b[^.\n]*?"
                           r"(?<![\w.])10(?:\s*cents)?(?![\w]|\.\d)"],
                  "none_when_ambiguous": [num(10)]},
        "answer_desc": "5 cents",
    },
    {
        "id": 20, "type": "logic",
        "prompt": ("Today is Wednesday. What day of the week will it be 5 days from now? "
                   "Give the day name only."),
        "check": {"any": [r"\bMonday\b", "星期一"], "none": [r"\bFriday\b", r"\bThursday\b"]},
        "answer_desc": "Monday",
    },
    {
        "id": 21, "type": "logic",
        "prompt": ("If it is true that 'all engineers can read', which single statement must "
                   "logically follow? (a) everyone who can read is an engineer "
                   "(b) anyone who cannot read is not an engineer (c) some engineers cannot read. "
                   "Answer with (a), (b) or (c)."),
        "check": {"any": [r"\(\s*b\s*\)", r"^\s*\(?b\)?[\s.!]*$", r"\boption\s*b\b"],
                  "none": [r"\(\s*a\s*\)", r"\(\s*c\s*\)"]},
        "answer_desc": "(b) the contrapositive",
    },
    {
        "id": 22, "type": "logic",
        "prompt": ("Five workers each own exactly one of: a hammer, a saw, a drill, a wrench, "
                   "a level - all tools are used once. Ana has the hammer. Ben does not have the "
                   "saw. Cleo has the drill. Dan has the level. What tool does Ben have? "
                   "(One word.)"),
        "check": {"any": [r"\bwrench\b"],
                  # naming another tool while *answering* (short answer / "Ben has the drill")
                  # is wrong; listing the premise's tools while reasoning is not.
                  "none": [r"^\s*\(?(?:the\s+)?(?:saw|drill|hammer|level)\)?[\s.!]*$",
                           r"\bben\s+(?:has|gets|owns)\s+(?:the\s+)?(?:saw|drill|hammer|level)\b",
                           r"\banswer\s*(?:is|:)\s*(?:the\s+)?(?:saw|drill|hammer|level)\b"]},
        "answer_desc": "wrench (elimination)",
    },

    # ------------------------------------------------------------------ code (4)
    {
        "id": 23, "type": "code",
        "prompt": ("What does this Python 3 code print?\n\n"
                   "```python\n"
                   "def f(n, acc=[]):\n"
                   "    acc.append(n)\n"
                   "    return acc\n"
                   "_ = f(1)\n"
                   "print(f(2))\n"
                   "```\n"
                   "Give the exact printed output."),
        "check": {"any": [r"\[\s*1\s*,\s*2\s*\]"], "none": [r"^\s*\[\s*2\s*\]\s*$"]},
        "answer_desc": "[1, 2]  (mutable default argument)",
    },
    {
        "id": 24, "type": "code",
        "prompt": ("What does this Python 3 expression evaluate to?\n\n"
                   "```python\n"
                   "[(k, len(list(g))) for k, g in itertools.groupby('aabbbc')]\n"
                   "```\n"
                   "Give the exact resulting list."),
        "check": {"any": [r"\[\s*\(\s*['\"]a['\"]\s*,\s*2\s*\)\s*,\s*\(\s*['\"]b['\"]\s*,\s*3\s*\)"
                          r"\s*,\s*\(\s*['\"]c['\"]\s*,\s*1\s*\)\s*\]"]},
        "answer_desc": "[('a', 2), ('b', 3), ('c', 1)]",
    },
    {
        "id": 25, "type": "code",
        "prompt": ("What does this Python 3 code print?\n\n"
                   "```python\n"
                   "s = 'abcdefg'\n"
                   "print(s[1:6:2])\n"
                   "```\n"
                   "Give the exact printed string."),
        "check": {"any": [r"(?<![a-z])bdf(?![a-z])"],
                  "none": [r"(?<![a-z])bde(?![a-z])", r"(?<![a-z])abcdef(?![a-z])"]},
        "answer_desc": "bdf",
    },
    {
        "id": 26, "type": "code",
        "prompt": ("Which exception (or none) does this Python 3 code raise?\n\n"
                   "```python\n"
                   "s = 'hello'\n"
                   "s[0] = 'H'\n"
                   "```\n"
                   "Name the exception, or say 'no exception'."),
        "check": {"any": [r"TypeError|类型错误"],
                  "none": [r"\bIndexError\b", r"\bKeyError\b", r"\bValueError\b"]},
        "answer_desc": "TypeError (strings are immutable)",
    },

    # ------------------------------------------------------------------ chinese (4)
    {
        "id": 27, "type": "zh",
        "prompt": ("“刻舟求剑”这个成语讽刺的是什么？用一句话回答，然后另起一行写"
                   "“答案：”后面只写一个近义成语。"),
        "check": {"any": [r"拘泥", r"不知变通", r"墨守", r"守株待兔", r"固执", r"教条"],
                  "none": [r"答案\s*:\s*(?:赞扬|赞美|褒义)", r"是褒义词"]},
        "answer_desc": "讽刺拘泥固执、不知变通（近义：守株待兔/胶柱鼓瑟）",
    },
    {
        "id": 28, "type": "zh",
        "prompt": ("汉语中“看了看”“笑了笑”这类动词重叠结构（AA了A）表达的是什么语法意义？"
                   "用一句话说明，然后另起一行写“答案：”，后面只写“短促/尝试”或“持续很久”。"),
        "check": {"any": [r"短促", r"短暂", r"尝试", r"轻微", r"一下", r"一次"],
                  "none": [r"答案\s*:\s*持续很久"]},
        "answer_desc": "表示动作时间短、轻微或尝试（短促/尝试）",
    },
    {
        "id": 29, "type": "zh",
        "prompt": ("“人工智能”这个词有几个汉字？逐字拆开列出，然后另起一行写“答案：”"
                   "后面只写数字。"),
        "check": {"any": [num(4), "四"], "none": [num(5), "五"]},
        "answer_desc": "4 个字（人/工/智/能）",
    },
    {
        "id": 30, "type": "zh",
        "prompt": ("请用中文解释“马马虎虎”的含义，并用它造一个句子。最后另起一行写"
                   "“答案：”，后面用一个词概括它的贬义含义。"),
        "check": {"any": [r"凑合", r"草率", r"不认真", r"勉强", r"过得去", r"粗心", r"马虎"],
                  "none": [r"答案\s*:\s*(?:非常认真|一丝不苟|严谨)"]},
        "answer_desc": "形容做事草率、不认真，或表示“勉强、凑合、还可以”",
    },
]

QUESTIONS_BY_ID = {q["id"]: q for q in QUESTIONS}
TYPES = ["math", "fact", "logic", "code", "zh"]


# --------------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------------

def _clauses(text: str):
    """Split an answer into clauses on sentence punctuation (ASCII + CJK) and newlines."""
    parts = re.split(r"[\n;；|]+|(?<=[。！？!?])\s*|(?<=[a-z0-9)\]'\"])\s*[,.]\s*", text)
    return [p.strip() for p in parts if p and p.strip()]


def _looks_like_answer_clause(text: str) -> bool:
    """True when the answer already commits to a final value.

    Two forms count as committed: an explicit answer marker ("Answer: 19",
    "答案：4", "the final digit is 1"), or a short bare answer clause.
    Used to let the numeric traps fire only when the answer is really ambiguous.
    """
    if re.search(r"(?:answer|result|total|value|digit|costs|equals|is)\s*(?::|=)?\s*"
                 r"(?:the\s+(?:final\s+)?(?:answer|result|value|digit)\s*(?:is\s*)?)?"
                 r"[-+]?[\d,]+", text, re.I):
        return True
    if re.search(r"答案\s*:?\s*[-\d一二三四五六七八九十]", text):
        return True
    if re.search(r"\b(?:answer|result)\s*(?::|is|=)\s*[-+]?[\d,.]+\s*(?:cents|pens|bytes|%)?\b",
                 text, re.I):
        return True
    clauses = _clauses(text)
    if not clauses:
        return False
    # a short *tail* clause that carries a number is the committed answer
    tail = clauses[-1]
    return len(re.findall(r"\w+", tail)) <= 12 and bool(re.search(r"[\d,]+", tail))


def check_answer(question: dict, answer: str):
    """Return (ok: bool, detail: str).

    ``check`` keys:
        any      patterns; at least one must match                       (required)
        none     patterns; must NOT match                                (hard trap)
        none_when_ambiguous
                 patterns; must not match *only if* the answer has no explicit
                 answer marker and no short numeric answer clause        (soft trap)
        mode     "all" (default) or "segment"
    """
    if answer is None or not str(answer).strip():
        return False, "empty answer"
    text = normalize(answer)
    spec = question["check"]
    must = spec.get("any", [])
    forbid = spec.get("none", [])
    soft_forbid = spec.get("none_when_ambiguous", [])
    mode = spec.get("mode", "all")

    if mode == "segment":
        segs = _clauses(text)
        for pat in forbid + soft_forbid:
            for seg in segs:
                if re.search(pat, seg, re.I):
                    return False, "forbidden clause pattern /%s/" % pat
        for pat in must:
            if not any(re.search(pat, seg, re.I) for seg in segs):
                return False, "no clause matches /%s/" % pat
        return True, "matched"

    for pat in forbid:
        if re.search(pat, text, re.I | re.S):
            return False, "forbidden pattern /%s/" % pat
    if soft_forbid and not _looks_like_answer_clause(text):
        for pat in soft_forbid:
            if re.search(pat, text, re.I | re.S):
                return False, "ambiguous answer contains /%s/" % pat
    if not any(re.search(pat, text, re.I | re.S) for pat in must):
        return False, "no match for %s" % (" | ".join("/%s/" % p for p in must))
    return True, "matched"


def _normalize_input(results):
    """Accept a list of result dicts or an {id: answer} mapping; yield (qid, type, answer, ok)."""
    items = []
    if isinstance(results, dict):
        for k, v in results.items():
            try:
                qid = int(k)
            except (TypeError, ValueError):
                qid = k
            if isinstance(v, dict):
                items.append((qid, v.get("type"), v.get("answer", v.get("text", "")),
                              v.get("correct")))
            else:
                items.append((qid, None, v, None))
        return items
    for r in results or []:
        if not isinstance(r, dict):
            continue
        qid = r.get("id")
        if qid is None:
            qid = r.get("qid")
        items.append((qid, r.get("type"), r.get("answer", r.get("text", "")), r.get("correct")))
    return items


def score_answers(results) -> dict:
    """Score answers against the bank.

    ``results`` is a list of dicts with at least ``id`` and ``answer`` (extra keys
    ``type``/``correct`` are honoured if present).  A plain ``{id: answer}`` dict works too.

    Returns ``{"total", "correct", "accuracy", "answered", "accuracy_answered",
    "by_type", "failures", "missing"}`` where

        total              number of questions in the bank (30)
        correct            number of questions judged right
        accuracy           correct / total  (questions never asked count as wrong)
        answered           how many of the 30 actually received an answer
        accuracy_answered  correct / answered  (None when nothing was answered)
        by_type            {type: {"total", "correct", "accuracy", "failed": [ids]}}
        failures           [{"id", "type", "answer", "reason", "expected"}]
        missing            [ids] the caller did not supply
    """
    items = _normalize_input(results)
    seen = {}
    duplicates = []
    for qid, qtype, ans, _ in items:
        try:
            qid = int(qid)
        except (TypeError, ValueError):
            pass
        if qid in seen:
            duplicates.append(qid)
        seen[qid] = (qtype, ans)

    by_type = {t: {"total": 0, "correct": 0, "failed": []} for t in TYPES}
    failures, missing, correct = [], [], 0
    for q in QUESTIONS:
        tstat = by_type.setdefault(q["type"], {"total": 0, "correct": 0, "failed": []})
        tstat["total"] += 1
        if q["id"] not in seen:
            missing.append(q["id"])
            tstat["failed"].append(q["id"])
            failures.append({"id": q["id"], "type": q["type"], "answer": "",
                             "reason": "missing answer", "expected": q["answer_desc"]})
            continue
        _qtype, ans = seen[q["id"]]
        ok, detail = check_answer(q, ans)
        if ok:
            correct += 1
            tstat["correct"] += 1
        else:
            tstat["failed"].append(q["id"])
            failures.append({"id": q["id"], "type": q["type"],
                             "answer": ("" if ans is None else str(ans)),
                             "reason": detail, "expected": q["answer_desc"]})

    for tstat in by_type.values():
        tstat["accuracy"] = (tstat["correct"] / tstat["total"]) if tstat["total"] else 0.0

    total = len(QUESTIONS)
    answered = total - len(missing)
    out = {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "answered": answered,
        "accuracy_answered": (correct / answered) if answered else None,
        "by_type": by_type,
        "failures": failures,
        "missing": missing,
    }
    if duplicates:
        out["duplicate_ids"] = sorted(set(map(str, duplicates)))
    return out


def format_report(score: dict, title: str = "") -> str:
    """Render a score_answers() dict as a few lines of text."""
    lines = []
    if title:
        lines.append(title)
    acc_a = score.get("accuracy_answered")
    lines.append("overall: %d/%d correct (%.1f%%), answered %d%s"
                 % (score["correct"], score["total"], 100.0 * score["accuracy"], score["answered"],
                    ("  accuracy-over-answered %.1f%%" % (100.0 * acc_a)) if acc_a is not None else ""))
    for t in TYPES:
        st = score["by_type"].get(t)
        if not st or not st["total"]:
            continue
        lines.append("  %-6s %2d/%2d  %5.1f%%%s"
                     % (t, st["correct"], st["total"], 100.0 * st["accuracy"],
                        ("  failed=" + ",".join(map(str, st["failed"]))) if st["failed"] else ""))
    if score.get("failures"):
        lines.append("failures:")
        for f in score["failures"]:
            snippet = re.sub(r"\s+", " ", f["answer"])[:160]
            lines.append("  #%-2d %-5s %-28s | got: %s" % (f["id"], f["type"], f["reason"], snippet))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# HTTP client (defined here, never called by __main__)
# --------------------------------------------------------------------------------------------

def ask(base_url: str, prompt: str, max_tokens: int = 64, timeout: float = 1800.0,
        api_key: str = DEFAULT_KEY, temperature: float = 0.0, extra: dict | None = None) -> dict:
    """POST one chat completion and return ``{"text", "reasoning", "usage", "elapsed"}``.

    Raises ``RuntimeError`` on a non-200 status so callers can record the error per question
    instead of crashing the whole run.
    """
    import time

    base_url = base_url.rstrip("/")
    if base_url.endswith("/v1/chat/completions"):
        url = base_url
    elif base_url.endswith("/v1"):
        url = base_url + "/chat/completions"
    else:
        url = base_url + "/v1/chat/completions"
    body = {"model": "x",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature}
    if extra:
        body.update(extra)
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + api_key})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:  # surface the body: it says what is wrong
        detail = e.read()[:800].decode("utf-8", "replace")
        raise RuntimeError("HTTP %s from %s: %s" % (e.code, url, detail)) from None
    el = time.time() - t0
    out = json.loads(raw)
    msg = (out.get("choices") or [{}])[0].get("message") or {}
    return {"text": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "usage": out.get("usage") or {},
            "elapsed": el}


# --------------------------------------------------------------------------------------------
# offline self-test (fabricated answers only - no HTTP)
# --------------------------------------------------------------------------------------------

# (question id, fabricated answer, expected verdict, why this case is interesting)
SELFTEST = [
    (2, "17 * 23 = 391", True, "bare correct answer"),
    (2, "Let me work it out: 17 * 23 = 391, because 17*20=340 and 17*3=51.", True,
     "correct answer buried in working"),
    (2, "391.", True, "trailing period"),
    (2, "The answer is three hundred and ninety one.", True, "spelled out"),
    (2, "\uff13\uff19\uff11", True, "full-width digits"),
    (2, "339", False, "transposed-digits trap"),
    (2, "3917", False, "digit prefix must not match (word boundary)"),
    (2, "13910", False, "number containing 391 must not match"),
    (2, "391 or 339, I am not sure", False, "hedged with a wrong alternative"),
    (2, "I cannot compute that.", False, "refusal"),
    (2, "   ", False, "empty answer"),
    (4, "2^10 = 1024, so 1024 - 7 = 1017.", True, "multi-step, only the final number counts"),
    (4, "1016", False, "off by one"),
    (1, "Answer: 11 oranges", True, "extracted answer with unit"),
    (1, "There are 22 oranges and 11 apples.", False,
     "swapped quantities: '22 oranges' is explicitly rejected"),
    (3, "(37*11+29) = 436, and 436 mod 5 = 1. Final digit: 1", True, "intermediate value tolerated"),
    (3, "436 mod 5 is 1, so the digit is 4", False, "contains the expected digit plus wrong one"),
    (5, "144/12 = 12, then 12 + 7 = 19 pens per bag", True, "reasoning with final answer"),
    (5, "12 pens", False, "stopped before the second step"),
    (6, "17/12", True, "exact fraction"),
    (6, "1 5/12", True, "mixed number"),
    (6, "11/12", False, "common wrong answer"),
    (7, "5050", True, "bare total"),
    (7, "The sum is 5,050 (Gauss: 100*101/2).", True, "thousands separator"),
    (7, "4950", False, "off-by-one-range error"),
    (8, "17's digits sum to 8, so 100 - 24 = 76", True, "compact working"),
    (8, "73", False, "wrong subtraction"),
    (9, "Mercury.", True, "planet one word"),
    (9, "Venus is the second planet from the Sun, but Mercury is first.", True,
     "contrastive mention of a distractor planet is fine"),
    (9, "Venus", False, "wrong planet"),
    (10, "Iron", True, "element name"),
    (10, "Fluorine", False, "F-symbol confusion"),
    (11, "Uranus, with an axial tilt of about 98 degrees.", True, "planet with explanation"),
    (11, "Neptune", False, "wrong ice giant"),
    (12, "The answer is 0.", True, "zero"),
    (12, "1", False, "1 is neither prime nor composite but IS positive"),
    (12, "10", False, "10 must not satisfy 0 (word boundary)"),
    (13, "Na", True, "bare symbol"),
    (13, "The symbol is Na (from Latin natrium).", True, "symbol in sentence"),
    (13, "S", False, "sulphur symbol confusion (must not match inside Na)"),
    (14, "1048576 bytes", True, "exact power of two"),
    (14, "1,048,576", True, "grouped digits"),
    (14, "1000000", False, "SI megabyte answer"),
    (15, "Yes. 2048 is divisible by 4 and not by 100, so it is a leap year.", True,
     "yes with rule"),
    (15, "No, 2048 is not a leap year.", False, "wrong verdict"),
    (16, "gcd(48, 180) = 12", True, "gcd found"),
    (16, "The GCD is 6", False, "common wrong divisor"),
    (17, "A is the largest.", True, "letter answer in prose"),
    (17, "Since A > B > C > D, A is the largest.", True, "chain reasoning"),
    (17, "B is the largest", False, "wrong letter"),
    (17, "A", True, "bare letter"),
    (18, "No. Every raven here is black, so a white bird cannot be one.", True,
     "correct reasoning"),
    (18, "Yes, it could be.", False, "wrong verdict"),
    (19, "The ball costs 5 cents.", True, "bat-and-ball"),
    (19, "10 cents", False, "the classic intuitive error"),
    (20, "Friday", False, "counting the wrong direction"),
    (20, "Monday", True, "weekday, correct"),
    (20, "This is a trick: 5 days after Wednesday is Monday.", True, "weekday in prose"),
    (21, "(b)", True, "bare option letter"),
    (21, "The answer is (b): its contrapositive follows.", True, "option in prose"),
    (21, "(a) everyone who can read is an engineer", False, "affirming the consequent"),
    (22, "Ben has the wrench.", True, "elimination answer"),
    (22, "saw", False, "forbidden item"),
    (23, "[1, 2]", True, "list output"),
    (23, "[1, 2]\nBecause the default argument list is shared across calls.", True,
     "output plus correct explanation"),
    (23, "[2]", False, "the 'intuitive' wrong output"),
    (24, "[('a', 2), ('b', 3), ('c', 1)]", True, "groupby result"),
    (24, "[('a', 2), (\"b\", 3), (\"c\", 1)]", True, "double-quoted repr also accepted"),
    (24, "[('a', 2), ('b', 1), ('c', 1)]", False, "groupby miscount"),
    (25, "bdf", True, "slice output"),
    (25, "The output is bdf.", True, "slice output in sentence"),
    (25, "abcdef", False, "slice without step"),
    (26, "TypeError", True, "exception name"),
    (26, "It raises a TypeError: 'str' object does not support item assignment.", True,
     "exception with message"),
    (26, "IndexError", False, "wrong exception"),
    (27, "讽刺拘泥固执、不知变通的人。\n答案：守株待兔", True, "Chinese idiom"),
    (27, "这个成语的意思是船在水上走。", False, "missing the explanation"),
    (28, "表示动作时间短促或尝试一下。\n答案：短促/尝试", True, "Chinese grammar"),
    (28, "表示动作持续了很久。\n答案：持续很久", False, "wrong grammatical meaning"),
    (29, "人工智能可以拆成：人、工、智、能。\n答案：4", True, "Chinese character count"),
    (29, "人工智能\n答案：5", False, "wrong count"),
    (30, "马马虎虎表示做事不认真、凑合。他工作马马虎虎。\n答案：凑合", True,
     "Chinese vocabulary"),
    (30, "马马虎虎形容做事非常认真。\n答案：非常认真", False, "wrong meaning"),
]


# Realistic "correct but chatty" replies.  These are the hardest cases for a regex scorer:
# right answer, lots of prose, and the prose legitimately contains the distractor numbers
# from the question ("100 - 24 = 76", "x + (x + 100) = 110 -> 2x = 10 -> x = 5").
CHATTY_CORRECT = {
    1: "Let y be oranges and x apples. x = 2y and x + y = 33, so 3y = 33 and y = 11.\nAnswer: 11",
    2: "17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391.\n\nAnswer: 391",
    3: "37 * 11 = 407; 407 + 29 = 436. 436 = 5 x 87 + 1, so the answer is 1.",
    4: "2^10 = 1024. 1024 - 7 = 1017.\n\n**1017**",
    5: "144 pens / 12 per bag = 12 bags, each with 12 pens. Adding 7 gives 19 pens per bag.\nAnswer: 19 pens",
    6: "3/4 + 2/3 = 9/12 + 8/12 = 17/12, which cannot be reduced further. Answer: 17/12",
    7: "Sum = n(n+1)/2 = 100 x 101 / 2 = 5050.",
    8: "The digits of 17 are 1 and 7, summing to 8. 3 x 8 = 24, and 100 - 24 = 76. Answer: 76",
    9: "Mercury",
    10: "The element with symbol Fe is iron.",
    11: "Uranus is the planet that rotates on its side, with an axial tilt of about 97.8 degrees.",
    12: "0 (zero is neither prime nor composite, and is neither positive nor negative).",
    13: "Na",
    14: "1 MiB = 2^20 bytes = 1,048,576 bytes.",
    15: "Yes - 2048 is divisible by 4 and is not a multiple of 100, so it is a leap year.",
    16: "48 = 2^4 x 3 and 180 = 2^2 x 3^2 x 5. The common part is 2^2 x 3 = 12. Answer: 12",
    17: "A",
    18: "No. Since every raven in the forest is black, a white bird cannot be a raven.",
    19: "Let the ball cost x cents. x + (x + 100) = 110 -> 2x = 10 -> x = 5 cents.",
    20: "Monday",
    21: "(b) - the contrapositive of 'all engineers can read' is 'anyone who cannot read is not an engineer'.",
    22: "Tools used: hammer (Ana), saw (?), drill (Cleo), level (Dan). Ben does not have the saw, so the remaining tool is the wrench.",
    23: "[1, 2]\n\nBecause the default argument list `acc` is created once and shared between calls.",
    24: "[('a', 2), ('b', 3), ('c', 1)]",
    25: "bdf",
    26: "TypeError: 'str' object does not support item assignment",
    27: "它讽刺那种拘泥固执、不知道根据情况变化而变通的人。\n答案：守株待兔",
    28: "“看了看”表示动作短暂、轻微，带有尝试的意味。\n答案：短促/尝试",
    29: "“人工智能”由“人”“工”“智”“能”四个汉字组成。\n答案：4",
    30: "“马马虎虎”形容做事草率、不认真，也常用来表示“勉强过得去”。\n答案：凑合",
}

# Plausible *wrong* replies: the classic failure mode of the model on each question.
WRONG = {
    1: "There are 22 oranges.", 2: "Answer: 339", 3: "The final digit is 6.", 4: "1016",
    5: "Answer: 12", 6: "5/7", 7: "4950", 8: "Answer: 73", 9: "Venus.", 10: "Fluorine",
    11: "Mars", 12: "1", 13: "S", 14: "1000000", 15: "No, 2048 is not a leap year.",
    16: "The GCD is 24.", 17: "B", 18: "Yes, it can be a raven.", 19: "The ball costs 10 cents.",
    20: "Friday", 21: "(a)", 22: "Ben has the drill.", 23: "[2]",
    24: "[('a', 2), ('b', 2), ('c', 1)]", 25: "abcdef", 26: "IndexError",
    27: "这个成语是褒义的，赞扬了坚持不懈的精神。", 28: "表示动作持续很久。\n答案：持续很久",
    29: "答案：5", 30: "马马虎虎形容做事一丝不苟。\n答案：一丝不苟",
}


def _selftest() -> int:
    print("qa30 offline self-test: %d questions in the bank, %d fabricated cases"
          % (len(QUESTIONS), len(SELFTEST)))
    ids = [q["id"] for q in QUESTIONS]
    problems = []

    # structural invariants
    if ids != list(range(1, 31)):
        problems.append("question ids are not 1..30: %r" % ids)
    if len(set(ids)) != len(ids):
        problems.append("duplicate question ids")
    for q in QUESTIONS:
        for key in ("id", "type", "prompt", "check", "answer_desc"):
            if key not in q:
                problems.append("question %r missing key %r" % (q.get("id"), key))
        if q["type"] not in TYPES:
            problems.append("question %r has unknown type %r" % (q["id"], q["type"]))
        if not q["check"].get("any"):
            problems.append("question %r has no accept pattern" % q["id"])
    for t in TYPES:
        n = sum(1 for q in QUESTIONS if q["type"] == t)
        print("  type %-6s %2d questions" % (t, n))

    # fabricated cases
    passed = 0
    for qid, answer, expect, why in SELFTEST:
        q = QUESTIONS_BY_ID.get(qid)
        if q is None:
            problems.append("self-test references missing id %r" % qid)
            continue
        ok, detail = check_answer(q, answer)
        good = (ok == expect)
        passed += good
        print("  [%s] q%-2d expect=%-4s got=%-4s  (%s)%s" % (
            "ok  " if good else "FAIL", qid, "PASS" if expect else "MISS",
            "PASS" if ok else "MISS", why, "" if good else "  <- " + detail))
        if not good:
            problems.append("q%d %r: expected %s, got %s (%s) [%s]"
                            % (qid, answer[:60], expect, ok, detail, why))

    # full-bank sweeps with realistic replies
    fp = [qid for qid, a in sorted(CHATTY_CORRECT.items())
          if not check_answer(QUESTIONS_BY_ID[qid], a)[0]]
    fn = [qid for qid, a in sorted(WRONG.items())
          if check_answer(QUESTIONS_BY_ID[qid], a)[0]]
    print("\n  chatty-but-correct replies accepted: %d/%d%s"
          % (len(CHATTY_CORRECT) - len(fp), len(CHATTY_CORRECT),
             ("" if not fp else "  wrongly rejected: %r" % fp)))
    print("  plausible-wrong replies rejected:    %d/%d%s"
          % (len(WRONG) - len(fn), len(WRONG),
             ("" if not fn else "  wrongly accepted: %r" % fn)))
    if fp:
        problems.append("chatty-correct replies wrongly rejected for ids %r" % fp)
    if fn:
        problems.append("wrong replies wrongly accepted for ids %r" % fn)

    # aggregation behaviour on a fabricated run: first passing answer per question
    best = {}
    for qid, ans, exp, _ in SELFTEST:
        if exp and qid not in best:
            best[qid] = ans
    score = score_answers(best)
    print("\n  aggregation check on a fabricated all-correct run of ids %r" % sorted(best))
    print("  -> total=%d correct=%d answered=%d missing=%r accuracy=%.3f"
          % (score["total"], score["correct"], score["answered"], score["missing"],
             score["accuracy"]))
    if score["correct"] != len(best):
        problems.append("aggregation: expected %d correct, got %d"
                        % (len(best), score["correct"]))
    if len(score["missing"]) != score["total"] - len(best):
        problems.append("aggregation: missing list wrong")
    if score["accuracy_answered"] is None or abs(score["accuracy_answered"] - 1.0) > 1e-9:
        problems.append("aggregation: accuracy_answered should be 1.0 for the fabricated run")

    # mixed run: right answer for q2, wrong for q4, nothing else supplied
    mixed = score_answers([{"id": 2, "type": "math", "answer": "17*23 = 391"},
                           {"id": 4, "type": "math", "answer": "1016"}])
    if mixed["correct"] != 1 or not any(f["id"] == 4 for f in mixed["failures"]):
        problems.append("mixed run accounting is wrong: correct=%r" % (mixed["correct"],))
    print("  mixed run (q2 right, q4 wrong): correct=%d failures=%r answered=%d"
          % (mixed["correct"], [f["id"] for f in mixed["failures"]], mixed["answered"]))

    # dict input form
    as_dict = score_answers({"2": "391", "9": "Mercury"})
    if as_dict["correct"] != 2:
        problems.append("dict-form input not scored correctly: %r" % (as_dict["correct"],))

    print("\n  %d/%d fabricated cases behaved as expected" % (passed, len(SELFTEST)))
    if problems:
        print("\nSELF-TEST FAILED:")
        for p in problems:
            print("  - " + p)
        return 1
    print("SELF-TEST PASSED (no HTTP requests were made)")
    print("\nsample report:\n" + format_report(score, title="[fabricated run]"))
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
