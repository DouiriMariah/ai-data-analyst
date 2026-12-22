"""Check the reference SQL (eval/reference_sql.json) against the expected answers.

Prints only "match", "different" or "empty" for each question, never the expected value.
Each query must return one single row that contains the answer (extra columns are fine).
- number: within the tolerance (1 %). For a percentage, 0.25 and 25 are both accepted.
- label: exactly the same text.
A query with an SQL error is "different": run it with scripts/sql.py to see the error.

Run: .venv\\Scripts\\python eval/check_answers.py
"""

import json
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyst.db import load_csv, run_sql  # noqa: E402
from eval.run_eval import load_questions  # noqa: E402


def load_answers():
    return json.loads((ROOT / "eval" / "reference_sql.json").read_text(encoding="utf-8-sig"))


def number_matches(q, row):
    values = [float(v) for v in row if isinstance(v, (int, float, Decimal))]
    if q.get("percent"):
        values += [v / 100 for v in values]
    return any(abs(v - q["expected"]) <= q["tolerance"] * abs(q["expected"]) for v in values)


def check(con, q, reference_sql):
    """Return "match", "different" or "empty"."""
    if not reference_sql.strip():
        return "empty"
    result = run_sql(con, reference_sql)
    if not result["ok"] or result["row_count"] != 1:
        return "different"
    row = result["rows"][0]
    ok = number_matches(q, row) if q["type"] == "number" else q["expected"] in row
    return "match" if ok else "different"


def check_all(con, questions, answers):
    reference_sql = {a["id"]: a["reference_sql"] for a in answers}
    for q in questions:
        if q["type"] != "refusal":
            print(f"{q['id']}: {check(con, q, reference_sql.get(q['id'], ''))}")


def main():
    con = load_csv(str(ROOT / "data" / "campaigns.csv"))
    check_all(con, load_questions(), load_answers())


if __name__ == "__main__":
    main()
