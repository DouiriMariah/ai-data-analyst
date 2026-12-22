"""Run one SELECT on data/campaigns.csv (table `data`) and print the result.

Run: .venv\\Scripts\\python scripts/sql.py "SELECT channel, SUM(spend) FROM data GROUP BY channel"
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from analyst.db import load_csv, run_sql  # noqa: E402


def main(args):
    if len(args) != 1:
        print('Usage: scripts/sql.py "SELECT ... FROM data"')
        sys.exit(1)
    con = load_csv(str(ROOT / "data" / "campaigns.csv"))
    result = run_sql(con, args[0])
    if not result["ok"]:
        print(f"Error: {result['error']}")
        sys.exit(1)
    df = pd.DataFrame(result["rows"], columns=result["columns"])
    print(df.to_string(index=False))
    if result["truncated"]:
        print(f"(first {len(df)} of {result['row_count']} rows)")


if __name__ == "__main__":
    main(sys.argv[1:])
