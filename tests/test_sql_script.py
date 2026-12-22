"""Tests for scripts/sql.py."""

import pytest

from scripts import sql


def test_prints_the_result(capsys):
    sql.main(["SELECT 'hello' AS word, 42 AS n FROM data LIMIT 1"])
    out = capsys.readouterr().out
    assert "word" in out and "hello" in out and "42" in out


def test_says_when_the_result_is_cut(capsys):
    sql.main(["SELECT date FROM data"])
    assert "first 200 of" in capsys.readouterr().out


@pytest.mark.parametrize("query", ["DROP TABLE data", "SELECT oops FROM data"])
def test_error_is_printed_without_a_crash(query, capsys):
    with pytest.raises(SystemExit) as error:
        sql.main([query])
    assert error.value.code == 1
    assert "Error:" in capsys.readouterr().out
