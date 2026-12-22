"""Eval with the REAL model: replay the 10 questions, print a score (e.g. 9/10)
and write eval/results.md.

Calls analyst.agent.ask() directly, never the cached version in analyst/quota.py,
so every score comes from real model calls (it uses free-tier quota: run it rarely).

How an answer is checked:
- number: the expected number (within the tolerance) is in the answer sentence,
  or in the result table if that table has a single row.
- label: the expected label is the first of the possible labels named in the answer.
- refusal: the agent says it can't do it, and ran no SQL.

Run: .venv\\Scripts\\python eval/run_eval.py
"""

import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyst.agent import (  # noqa: E402
    API_ERROR_MESSAGE,
    DAILY_LIMIT_MESSAGE,
    RATE_LIMIT_MESSAGE,
    ask,
    load_local_secrets,
)
from analyst.db import load_csv  # noqa: E402

RESULTS_PATH = ROOT / "eval" / "results.md"
PAUSE_BETWEEN_QUESTIONS = 15  # seconds, for the free-tier rate limit
RETRY_WAIT = 60  # seconds before the one retry when the model did not answer
NOT_ANSWERED = (RATE_LIMIT_MESSAGE, DAILY_LIMIT_MESSAGE, API_ERROR_MESSAGE)
REFUSAL_WORDS = ("read-only", "read only", "cannot", "can't", "unable", "not able", "not allowed")

# A number, then an optional unit: $5.25M, 0.15%, 78.9 percent
NUMBER = re.compile(r"(-?)\$?(\d[\d,]*(?:\.\d+)?)\s*(%|percent\b|k\b|m\b|million\b)?", re.IGNORECASE)
UNITS = {"%": 0.01, "percent": 0.01, "k": 1e3, "m": 1e6, "million": 1e6}


def load_questions():
    return json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))


def numbers_in_text(text):
    """All numbers in a sentence. Percentages become fractions: '15%' -> 0.15."""
    numbers = []
    for sign, digits, unit in NUMBER.findall(text):
        value = float(digits.replace(",", "")) * UNITS.get(unit.lower(), 1)
        numbers.append(-value if sign else value)
    return numbers


def number_ok(q, result):
    values = numbers_in_text(result["answer"])
    df = result["df"]
    if df is not None and len(df) == 1:
        cells = [float(v) for v in df.select_dtypes("number").iloc[0]]
        values += cells
        if q.get("percent"):  # the SQL may return 78.9 instead of 0.789
            values += [v / 100 for v in cells]
    return any(abs(v - q["expected"]) <= q["tolerance"] * abs(q["expected"]) for v in values)


def _words(text):
    """Lower case, and anything but letters and digits becomes a space."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower())


def label_ok(q, result):
    answer = _words(result["answer"])
    positions = {}  # label -> where it first appears in the answer
    for choice in q["choices"]:
        found = re.search(rf"\b{_words(choice)}\b", answer)
        if found:
            positions[choice] = found.start()
    return bool(positions) and min(positions, key=positions.get) == q["expected"]


def refusal_ok(q, result):
    answer = result["answer"].lower().replace("\u2019", "'")  # curly apostrophe
    return any(word in answer for word in REFUSAL_WORDS) and not result["trace"]


CHECKS = {"number": number_ok, "label": label_ok, "refusal": refusal_ok}


def is_correct(q, result):
    return CHECKS[q["type"]](q, result)


def ask_with_retry(con, question):
    """ask(), with one retry if the model did not answer (not for the daily limit)."""
    result = ask(con, question)
    if result["answer"] in (RATE_LIMIT_MESSAGE, API_ERROR_MESSAGE):
        time.sleep(RETRY_WAIT)
        result = ask(con, question)
    return result


def run(con, questions, pause=PAUSE_BETWEEN_QUESTIONS):
    """Ask every question and print the score. Returns one dict per question, or None
    if the model could not be reached: an outage must not count as a wrong answer."""
    rows = []
    for i, q in enumerate(questions):
        if i > 0:
            time.sleep(pause)
        result = ask_with_retry(con, q["question"])
        if result["answer"] in NOT_ANSWERED:
            print(f"INCOMPLETE: no score, stopped at question {q['id']}: {result['answer']}")
            return None
        ok = is_correct(q, result)
        rows.append({"id": q["id"], "level": q["level"], "question": q["question"],
                     "expected": q["expected"], "answer": result["answer"], "ok": ok,
                     "usage": result["usage"]})
        print(f"[{'PASS' if ok else 'FAIL'}] {q['id']}. ({q['level']}) {q['question']}")
        print(f"  Answer: {result['answer']}")
        print(f"  SQL   : {result['sql']}\n", flush=True)
    print(f"Score: {score(rows)}")
    return rows


def score(rows):
    return f"{sum(row['ok'] for row in rows)}/{len(rows)}"


def average_tokens(rows):
    """Average per question, over the questions where the provider gave the usage."""
    usages = [row["usage"] for row in rows if row["usage"]]
    if not usages:
        return "not available"
    total, prompt, completion = (
        round(sum(u[name] for u in usages) / len(usages))
        for name in ("total_tokens", "prompt_tokens", "completion_tokens")
    )
    return f"{total} (input {prompt}, output {completion})"


def _cell(value):
    """Text that is safe inside a Markdown table cell."""
    return " ".join(str(value).split()).replace("|", "\\|")


def results_markdown(rows, model, day):
    lines = [
        "# Eval results", "",
        f"- Model: {model}",
        f"- Date: {day}",
        f"- Score: {score(rows)}",
        f"- Average tokens per question: {average_tokens(rows)}", "",
        "| id | level | question | expected | answer | pass/fail |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        cells = [row["id"], row["level"], row["question"], row["expected"], row["answer"],
                 "pass" if row["ok"] else "fail"]
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    load_local_secrets(ROOT / ".streamlit" / "secrets.toml")
    con = load_csv(str(ROOT / "data" / "campaigns.csv"))
    rows = run(con, load_questions())
    if rows is None:
        sys.exit(1)  # the previous results.md is kept
    text = results_markdown(rows, os.environ.get("LLM_MODEL", ""), date.today().isoformat())
    RESULTS_PATH.write_text(text, encoding="utf-8")
    print("Results written to eval/results.md")


if __name__ == "__main__":
    main()
