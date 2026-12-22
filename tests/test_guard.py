"""Tests for analyst/guard.py (Task 3): only one read-only SELECT is allowed."""

import pytest

from analyst.guard import is_safe_select

REFUSED = [
    "DROP TABLE data",
    "DELETE FROM data",
    "SELECT 1; DROP TABLE data",
    "select 1;\n-- comment\ndrop table data",
    "UPDATE data SET spend = 0",
    "INSERT INTO data VALUES (1)",
    "CREATE TABLE x AS SELECT 1",
    "ATTACH 'x.db'",
    "COPY data TO 'out.csv'",
    "PRAGMA database_list",
    "SET enable_external_access = true",
    "",
    "not sql at all",
    # DuckDB's parser labels these as SELECT, so they need their own check.
    "SHOW TABLES",
    "DESCRIBE data",
    "SUMMARIZE data",
    "SELECT * FROM (DESCRIBE data)",
    # Other non-SELECT commands.
    "EXPLAIN SELECT 1",
    "CALL pragma_version()",
    "   ",
    "-- only a comment",
]

ALLOWED = [
    "SELECT * FROM data LIMIT 5",
    "WITH t AS (SELECT channel, SUM(spend) s FROM data GROUP BY 1) SELECT * FROM t",
    "SELECT 'a;b' AS x",
    "SELECT 1;",  # one trailing semicolon is still one statement
    "SELECT 'SHOW_REF' AS x",  # the word inside a string is just data
]


@pytest.mark.parametrize("query", REFUSED)
def test_refused(query):
    ok, reason = is_safe_select(query)
    assert ok is False
    assert reason  # a clear, non-empty reason


@pytest.mark.parametrize("query", ALLOWED)
def test_allowed(query):
    ok, reason = is_safe_select(query)
    assert ok is True
    assert reason == ""


def test_reasons_are_specific():
    assert "empty" in is_safe_select("")[1].lower()
    assert "2 statements" in is_safe_select("SELECT 1; DROP TABLE data")[1]
    assert "DROP" in is_safe_select("DROP TABLE data")[1]
    assert "PRAGMA" in is_safe_select("PRAGMA database_list")[1]
    assert "parse" in is_safe_select("not sql at all")[1].lower()
    assert "SHOW" in is_safe_select("SHOW TABLES")[1]
