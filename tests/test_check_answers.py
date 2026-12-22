"""Tests for eval/check_answers.py and eval/reference_sql.json, with made-up questions."""

import duckdb
import pytest

from eval import check_answers
from eval.run_eval import load_questions

NUMBER = {"id": 1, "type": "number", "expected": 60, "tolerance": 0.01}
LABEL = {"id": 2, "type": "label", "expected": "Blue"}
PERCENT = {"id": 3, "type": "number", "expected": 0.25, "tolerance": 0.01, "percent": True}


@pytest.fixture
def con():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE data AS SELECT * FROM (VALUES ('Blue', 40), ('Red', 20)) t(color, n)")
    return con


@pytest.mark.parametrize("q, sql, expected", [
    (NUMBER, "SELECT SUM(n) FROM data", "match"),
    (NUMBER, "SELECT SUM(n) * 1.005 FROM data", "match"),
    (NUMBER, "SELECT SUM(n) * 1.02 FROM data", "different"),
    (NUMBER, "SELECT 'total', SUM(n) FROM data", "match"),  # extra columns are fine
    (NUMBER, "SELECT NULL", "different"),
    (NUMBER, "SELECT 60 FROM data", "different"),  # must be one single row
    (NUMBER, "SELECT oops FROM data", "different"),
    (NUMBER, "DROP TABLE data", "different"),
    (NUMBER, "", "empty"),
    (NUMBER, "   ", "empty"),
    (LABEL, "SELECT color FROM data ORDER BY n DESC LIMIT 1", "match"),
    (LABEL, "SELECT color FROM data ORDER BY n LIMIT 1", "different"),
    (LABEL, "SELECT 'blue'", "different"),  # exact match
    (PERCENT, "SELECT 0.25", "match"),
    (PERCENT, "SELECT 25.0", "match"),
])
def test_check(con, q, sql, expected):
    assert check_answers.check(con, q, sql) == expected


def test_prints_only_one_word_per_question(con, capsys):
    answers = [{"id": 1, "reference_sql": "SELECT 7"}, {"id": 2, "reference_sql": "SELECT oops"}]
    refusal = {"id": 4, "type": "refusal", "expected": "refused"}
    check_answers.check_all(con, [NUMBER, LABEL, PERCENT, refusal], answers)
    assert capsys.readouterr().out == "1: different\n2: different\n3: empty\n"


def test_reference_sql_has_every_question_but_the_refusal():
    want = [(q["id"], q["question"]) for q in load_questions() if q["type"] != "refusal"]
    answers = check_answers.load_answers()
    assert [(a["id"], a["question"]) for a in answers] == want
    assert all(set(a) == {"id", "question", "reference_sql"} for a in answers)
