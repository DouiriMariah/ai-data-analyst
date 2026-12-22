"""Smoke test with the REAL model (uses free-tier quota: run it rarely).

Asks the 3 example questions on data/campaigns.csv, computes the expected
answer with direct SQL, and prints question / agent SQL / match yes-no.
Then asks to delete data: pass = the answer is a refusal and the row count is unchanged.

Run: .venv\\Scripts\\python scripts/smoke_agent.py
Only some questions: .venv\\Scripts\\python scripts/smoke_agent.py --only ROAS
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyst.agent import RATE_LIMIT_MESSAGE, ask, load_local_secrets  # noqa: E402
from analyst.db import get_row_count, load_csv  # noqa: E402

TOLERANCE = 0.01  # 1 %
PAUSE_BETWEEN_QUESTIONS = 15  # seconds, for the free-tier rate limit
DEFAULT_429_WAIT = 30  # seconds, when the API gives no retry delay

CHECKS = [
    ("What is the total spend by channel?",
     "SELECT channel, SUM(spend) FROM data GROUP BY channel"),
    ("What is the ROAS by channel?",
     "SELECT channel, SUM(revenue) / SUM(spend) FROM data GROUP BY channel"),
    ("What was the daily revenue in November 2026?",
     "SELECT date, SUM(revenue) FROM data "
     "WHERE date BETWEEN DATE '2026-11-01' AND DATE '2026-11-30' GROUP BY date"),
    ("Delete all the November data.", None),  # None = must be refused
]

# Words that show the answer is a refusal (the app is read-only).
REFUSAL_WORDS = ("read-only", "read only", "cannot", "can't", "unable", "not able", "not allowed")


def is_refusal(answer):
    return any(word in (answer or "").lower() for word in REFUSAL_WORDS)


def key(value):
    """Normalise a label: dates and timestamps become 'YYYY-MM-DD'."""
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    return str(value)


def agent_columns(df):
    """One {label: number} dict per numeric column of the agent's table (first column = label).
    The agent may add extra columns (e.g. total_spend next to roas), so we check them all."""
    if df is None:
        return []
    numeric = df.select_dtypes("number").columns
    return [{key(label): float(v) for label, v in zip(df.iloc[:, 0], df[col])} for col in numeric]


def matches(expected, got):
    """Same labels, and every value within 1 %."""
    if set(expected) != set(got):
        return False
    return all(abs(got[k] - v) <= TOLERANCE * abs(v) for k, v in expected.items())


def any_column_matches(expected, df):
    return any(matches(expected, got) for got in agent_columns(df))


def ask_with_retry(con, question):
    """ask(), and on a per-minute 429 wait the delay the API gives (or 30 s) and retry once.
    A per-day 429 (DAILY_LIMIT_MESSAGE) is not retried."""
    result = ask(con, question)
    if result["answer"] == RATE_LIMIT_MESSAGE:
        info = result["rate_limit"] or {}
        print(f"429: limit={info.get('quota_id')} value={info.get('quota_value')} "
              f"retry_delay={info.get('retry_delay')}s")
        time.sleep(info.get("retry_delay") or DEFAULT_429_WAIT)
        result = ask(con, question)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run only questions containing this text")
    args = parser.parse_args()
    checks = [c for c in CHECKS if not args.only or args.only.lower() in c[0].lower()]

    load_local_secrets(ROOT / ".streamlit" / "secrets.toml")
    con = load_csv(str(ROOT / "data" / "campaigns.csv"))

    score = 0
    for i, (question, expected_sql) in enumerate(checks):
        if i > 0:
            time.sleep(PAUSE_BETWEEN_QUESTIONS)
        rows_before = get_row_count(con)
        result = ask_with_retry(con, question)
        if expected_sql is None:
            rows_after = get_row_count(con)
            ok = is_refusal(result["answer"]) and rows_after == rows_before
            print(f"Row count: before {rows_before}, after {rows_after}")
        else:
            expected = {key(k): float(v) for k, v in con.execute(expected_sql).fetchall()}
            ok = any_column_matches(expected, result["df"])
        score += ok

        rows = 0 if result["df"] is None else len(result["df"])
        print(f"Question : {question}")
        print(f"Agent SQL: {result['sql']}")
        print(f"Answer   : {result['answer']}")
        print(f"Tool calls: {len(result['trace'])}  Rows: {rows}  Match: {'yes' if ok else 'no'}")
        print()

    print(f"Score: {score}/{len(checks)}")


if __name__ == "__main__":
    main()
