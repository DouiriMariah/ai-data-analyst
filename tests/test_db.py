"""Tests for analyst/db.py (Task 1): load a CSV into DuckDB and preview it."""

from pathlib import Path

import pandas as pd
import pytest

from analyst.db import get_row_count, get_sample_rows, get_schema, load_csv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "campaigns.csv"
OTHER_CSV = ROOT / "tests" / "fixtures" / "other.csv"

SPEC_COLUMNS = [
    "date", "region", "channel", "campaign",
    "spend", "impressions", "clicks", "conversions", "revenue",
]


def count_csv_lines(path):
    """Number of data rows in a CSV file (all lines minus the header)."""
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip()) - 1


def test_default_csv_loads_with_right_row_count():
    con = load_csv(str(DEFAULT_CSV))
    assert get_row_count(con) == count_csv_lines(DEFAULT_CSV)


def test_default_csv_has_the_9_spec_columns():
    con = load_csv(str(DEFAULT_CSV))
    names = [name for name, _ in get_schema(con)]
    assert names == SPEC_COLUMNS


def test_default_csv_types_are_auto_detected():
    con = load_csv(str(DEFAULT_CSV))
    types = dict(get_schema(con))
    assert types["date"] == "DATE"
    assert types["region"] == "VARCHAR"
    assert types["spend"] == "DOUBLE"


def test_other_csv_loads_with_its_own_columns():
    con = load_csv(str(OTHER_CSV))
    names = [name for name, _ in get_schema(con)]
    assert names == ["product", "price", "units"]
    assert get_row_count(con) == 10


def test_upload_as_bytes_loads():
    con = load_csv(OTHER_CSV.read_bytes())
    assert get_row_count(con) == 10


def test_sample_has_5_rows():
    con = load_csv(str(DEFAULT_CSV))
    sample = get_sample_rows(con)
    assert isinstance(sample, pd.DataFrame)
    assert len(sample) == 5
    assert list(sample.columns) == SPEC_COLUMNS


def test_empty_file_raises_value_error(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    with pytest.raises(ValueError):
        load_csv(str(empty))


def test_empty_bytes_raise_value_error():
    with pytest.raises(ValueError):
        load_csv(b"")


def test_not_a_csv_raises_value_error():
    with pytest.raises(ValueError):
        load_csv(bytes(range(256)) * 10)


# ---------- Task 3: guardrail and lockdown ----------

from analyst.db import run_sql  # noqa: E402
from test_guard import REFUSED  # noqa: E402  (same list as the guard tests)


def test_select_cannot_read_local_files():
    con = load_csv(str(OTHER_CSV))
    result = run_sql(con, "SELECT * FROM read_csv('data/campaigns.csv')")
    assert result["ok"] is False


def test_external_access_cannot_be_turned_back_on():
    con = load_csv(str(OTHER_CSV))
    with pytest.raises(Exception):
        con.execute("SET enable_external_access = true")


@pytest.mark.parametrize("query", REFUSED)
def test_refused_query_is_not_run_and_rows_unchanged(query):
    con = load_csv(str(OTHER_CSV))
    before = get_row_count(con)
    result = run_sql(con, query)
    assert result["ok"] is False
    assert result["error"].startswith("Refused: ")
    assert result["error"].endswith("Only one read-only SELECT statement is allowed.")
    assert get_row_count(con) == before


def test_spec_examples_are_refused():
    con = load_csv(str(OTHER_CSV))
    for query in ["DROP TABLE data", "DELETE FROM data", "SELECT 1; DROP TABLE data"]:
        assert run_sql(con, query)["ok"] is False
    assert get_row_count(con) == 10


# ---------- Shared connection: every read uses its own cursor ----------

class CursorOnly:
    """Wraps a connection but only allows cursor(), like a connection shared by all visitors."""

    def __init__(self, con):
        self._con = con

    def cursor(self):
        return self._con.cursor()


def test_preview_functions_use_their_own_cursor():
    shared = CursorOnly(load_csv(str(OTHER_CSV)))
    assert get_row_count(shared) == 10
    assert [name for name, _ in get_schema(shared)] == ["product", "price", "units"]
    assert len(get_sample_rows(shared, 3)) == 3
