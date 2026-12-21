"""Tests for scripts/generate_data.py (Task 0).

The script is run with subprocess into a temporary folder,
then the CSV is checked with DuckDB SQL queries.
"""

import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "generate_data.py"

EXPECTED_COLUMNS = [
    "date", "region", "channel", "campaign",
    "spend", "impressions", "clicks", "conversions", "revenue",
]


def run_script(out_path, seed=42):
    """Run the generator and return the path of the CSV it wrote."""
    subprocess.run(
        [sys.executable, str(SCRIPT), "--seed", str(seed), "--out", str(out_path)],
        check=True,
    )
    return out_path


def query(csv_path, sql):
    """Load the CSV as table `data` and run one SQL query; return all rows."""
    con = duckdb.connect()
    con.execute(f"CREATE TABLE data AS SELECT * FROM read_csv_auto('{csv_path.as_posix()}')")
    return con.execute(sql).fetchall()


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    """Generate the dataset once for all tests in this file."""
    return run_script(tmp_path_factory.mktemp("data") / "campaigns.csv")


def test_row_count(csv_path):
    (count,) = query(csv_path, "SELECT COUNT(*) FROM data")[0]
    assert 4500 <= count <= 5500


def test_columns_and_order(csv_path):
    header = csv_path.read_text().splitlines()[0]
    assert header.split(",") == EXPECTED_COLUMNS


def test_date_range(csv_path):
    first, last = query(csv_path, "SELECT MIN(date)::VARCHAR, MAX(date)::VARCHAR FROM data")[0]
    assert (first, last) == ("2026-06-01", "2026-12-15")


def test_regions_and_channels(csv_path):
    regions = {r for (r,) in query(csv_path, "SELECT DISTINCT region FROM data")}
    channels = {c for (c,) in query(csv_path, "SELECT DISTINCT channel FROM data")}
    assert regions == {"Northeast", "South", "Midwest", "West"}
    assert channels == {"Meta", "Google", "Email", "Programmatic"}


def test_one_or_two_campaigns_per_channel_per_day(csv_path):
    counts = query(csv_path, """
        SELECT date, region, channel, COUNT(*) AS n
        FROM data GROUP BY ALL
    """)
    assert all(1 <= n <= 2 for (_, _, _, n) in counts)


def test_sanity_rules(csv_path):
    (bad,) = query(csv_path, """
        SELECT COUNT(*) FROM data
        WHERE clicks > impressions
           OR conversions > clicks
           OR spend < 0 OR impressions < 0 OR clicks < 0
           OR conversions < 0 OR revenue < 0
    """)[0]
    assert bad == 0


def test_money_rounded_to_2_decimals(csv_path):
    (bad,) = query(csv_path, """
        SELECT COUNT(*) FROM data
        WHERE ROUND(spend, 2) <> spend OR ROUND(revenue, 2) <> revenue
    """)[0]
    assert bad == 0


def test_some_zero_rows_for_division_by_zero(csv_path):
    (zero_clicks,) = query(csv_path, "SELECT COUNT(*) FROM data WHERE clicks = 0")[0]
    (zero_any,) = query(csv_path, "SELECT COUNT(*) FROM data WHERE clicks = 0 OR conversions = 0")[0]
    assert zero_clicks >= 1
    assert 5 <= zero_any <= 15


def test_same_seed_gives_identical_files(tmp_path):
    a = run_script(tmp_path / "a.csv", seed=42)
    b = run_script(tmp_path / "b.csv", seed=42)
    assert a.read_bytes() == b.read_bytes()


def test_different_seed_gives_different_files(tmp_path):
    a = run_script(tmp_path / "a.csv", seed=42)
    b = run_script(tmp_path / "b.csv", seed=7)
    assert a.read_bytes() != b.read_bytes()


def test_trend_1_email_best_roas_lowest_volume(csv_path):
    rows = query(csv_path, """
        SELECT channel,
               SUM(revenue) / SUM(spend) AS roas,
               SUM(spend) AS spend,
               SUM(conversions) AS conversions
        FROM data GROUP BY channel
    """)
    best_roas = max(rows, key=lambda r: r[1])[0]
    lowest_spend = min(rows, key=lambda r: r[2])[0]
    lowest_conversions = min(rows, key=lambda r: r[3])[0]
    assert (best_roas, lowest_spend, lowest_conversions) == ("Email", "Email", "Email")


def test_trend_2_meta_cpc_rises_in_november(csv_path):
    nov_cpc, before_cpc = query(csv_path, """
        SELECT
          SUM(spend) FILTER (WHERE month(date) = 11)
            / SUM(clicks) FILTER (WHERE month(date) = 11),
          SUM(spend) FILTER (WHERE month(date) BETWEEN 6 AND 10)
            / SUM(clicks) FILTER (WHERE month(date) BETWEEN 6 AND 10)
        FROM data WHERE channel = 'Meta'
    """)[0]
    assert nov_cpc >= 1.4 * before_cpc


def test_trend_3_west_top_revenue_midwest_top_cvr(csv_path):
    rows = query(csv_path, """
        SELECT region,
               SUM(revenue) AS revenue,
               SUM(conversions) / SUM(clicks) AS cvr
        FROM data GROUP BY region
    """)
    assert max(rows, key=lambda r: r[1])[0] == "West"
    assert max(rows, key=lambda r: r[2])[0] == "Midwest"


def test_trend_4_programmatic_most_impressions_lowest_ctr(csv_path):
    rows = query(csv_path, """
        SELECT channel,
               SUM(impressions) AS impressions,
               SUM(clicks) / SUM(impressions) AS ctr
        FROM data GROUP BY channel
    """)
    assert max(rows, key=lambda r: r[1])[0] == "Programmatic"
    assert min(rows, key=lambda r: r[2])[0] == "Programmatic"
