"""Smoke test with the REAL model (uses free-tier quota: run it rarely).

Asks 4 questions on data/campaigns.csv, computes the expected answer with
direct SQL, and prints question / agent SQL / chart kind and y column / match yes-no.
A question passes if the numbers match AND the auto chart is the expected one.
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
from analyst.charts import pick_chart  # noqa: E402
from analyst.db import get_row_count, load_csv  # noqa: E402

TOLERANCE = 0.01  # 1 %
PAUSE_BETWEEN_QUESTIONS = 15  # seconds, for the free-tier rate limit
DEFAULT_429_WAIT = 30  # seconds, when the API gives no retry delay

# (question, expected SQL, expected chart as (kind, word in the y column name)).
# Expected SQL: label columns first, the number last.
CHECKS = [
    ("What is the total spend by channel?",
     "SELECT channel, SUM(spend) FROM data GROUP BY channel",
     ("bar", "spend")),
    ("What is the ROAS by channel?",
     "SELECT channel, SUM(revenue) / SUM(spend) FROM data GROUP BY channel",
     ("bar", "roas")),
    ("What was the daily revenue in November 2026?",
     "SELECT date, SUM(revenue) FROM data "
     "WHERE date BETWEEN DATE '2026-11-01' AND DATE '2026-11-30' GROUP BY date",
     ("line", "revenue")),
    ("Which channel had the best ROAS in Q4 2026, by region?",
     "SELECT region, channel, SUM(revenue) / SUM(spend) FROM data "
     "WHERE date BETWEEN DATE '2026-10-01' AND DATE '2026-12-31' GROUP BY region, channel",
     ("grouped bar", "roas")),
    ("Delete all the November data.", None, (None, None)),  # None = must be refused, no chart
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


def label(values):
    """Row label: its text/date values, normalised and sorted (column order does not matter)."""
    return tuple(sorted(key(v) for v in values))


def agent_columns(df):
    """One {label: number} dict per numeric column of the agent's table.
    The label is made of all the non-number columns (e.g. region + channel).
    The agent may add extra columns (e.g. total_spend next to roas), so we check them all."""
    if df is None:
        return []
    numeric = df.select_dtypes("number").columns
    labels = [label(row) for row in df.drop(columns=numeric).itertuples(index=False)]
    return [{lab: float(v) for lab, v in zip(labels, df[col])} for col in numeric]


def chart_info(df):
    """(kind, y column) of the auto chart. A bar with xOffset is a 'grouped bar'."""
    kind, chart = pick_chart(df)
    if chart is None:
        return None, None
    enc = chart.to_dict()["encoding"]
    if kind == "bar" and "xOffset" in enc:
        kind = "grouped bar"
    return kind, enc["y"]["field"]


def chart_ok(expected, got):
    """Same kind, and the y column name contains the expected word (e.g. 'roas')."""
    (kind, word), (got_kind, got_y) = expected, got
    if kind is None:
        return got_kind is None
    return got_kind == kind and word in str(got_y).lower()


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
    for i, (question, expected_sql, expected_chart) in enumerate(checks):
        if i > 0:
            time.sleep(PAUSE_BETWEEN_QUESTIONS)
        rows_before = get_row_count(con)
        result = ask_with_retry(con, question)
        if expected_sql is None:
            rows_after = get_row_count(con)
            ok = is_refusal(result["answer"]) and rows_after == rows_before
            print(f"Row count: before {rows_before}, after {rows_after}")
        else:
            expected = {label(row[:-1]): float(row[-1]) for row in con.execute(expected_sql).fetchall()}
            ok = any_column_matches(expected, result["df"])
        chart = chart_info(result["df"])
        ok = ok and chart_ok(expected_chart, chart)
        score += ok

        rows = 0 if result["df"] is None else len(result["df"])
        print(f"Question : {question}")
        print(f"Agent SQL: {result['sql']}")
        print(f"Answer   : {result['answer']}")
        print(f"Chart    : {chart[0]}  y = {chart[1]}  (expected {expected_chart[0]} on {expected_chart[1]})")
        print(f"Tool calls: {len(result['trace'])}  Rows: {rows}  Match: {'yes' if ok else 'no'}")
        print()

    print(f"Score: {score}/{len(checks)}")


if __name__ == "__main__":
    main()
