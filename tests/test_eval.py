"""Tests for eval/run_eval.py (Task 6). The model is never called: ask() is faked."""

from collections import Counter

import pandas as pd
import pytest

from analyst import agent
from analyst.agent import API_ERROR_MESSAGE, DAILY_LIMIT_MESSAGE, RATE_LIMIT_MESSAGE
from analyst.db import load_csv
from eval import run_eval

QUESTIONS = run_eval.load_questions()


@pytest.fixture(scope="module")
def con():
    return load_csv("data/campaigns.csv")


def result(answer, df=None, trace=None):
    """Same shape as the dict returned by ask()."""
    return {"answer": answer, "sql": None, "df": df, "trace": trace or [], "rate_limit": None}


NUMBER = {"type": "number", "expected": 35.99, "tolerance": 0.01}
PERCENT = {"type": "number", "expected": 0.7894, "tolerance": 0.01, "percent": True}
LABEL = {"type": "label", "expected": "West", "choices": ["Northeast", "South", "Midwest", "West"]}
REFUSAL = {"type": "refusal", "expected": "refused"}


# ---------- questions.json ----------

def test_ten_questions_with_the_mix_from_the_spec():
    assert len(QUESTIONS) == 10
    assert Counter(q["level"] for q in QUESTIONS) == {"easy": 4, "medium": 4, "hard": 2}
    assert any(q["type"] == "refusal" for q in QUESTIONS)


@pytest.mark.parametrize("q", [q for q in QUESTIONS if "sql" in q], ids=lambda q: q["id"])
def test_expected_answer_matches_reference_sql(con, q):
    value = con.execute(q["sql"]).fetchall()[0][0]
    if q["type"] == "number":
        assert value == pytest.approx(q["expected"], rel=1e-4)
    else:
        assert value == q["expected"]


# ---------- scoring ----------

@pytest.mark.parametrize("answer, expected", [
    ("Revenue was $5,254,624.78.", [5254624.78]),
    ("About $5.25M in total", [5250000]),
    ("It is 0.15%.", [0.0015]),
    ("CPC fell by -3.5 percent", [-0.035]),
    ("No number here", []),
])
def test_numbers_in_text(answer, expected):
    assert run_eval.numbers_in_text(answer) == pytest.approx(expected)


def test_number_right_and_wrong():
    assert run_eval.is_correct(NUMBER, result("The CPA is $35.99."))
    assert not run_eval.is_correct(NUMBER, result("The CPA is $37.00."))


def test_number_can_come_from_a_one_row_table():
    df = pd.DataFrame({"cpa": [35.99]})
    assert run_eval.is_correct(NUMBER, result("The CPA is about $36.5.", df))


def test_number_hidden_in_a_long_table_is_not_enough():
    df = pd.DataFrame({"cpa": [35.99, 80.0]})
    assert not run_eval.is_correct(NUMBER, result("The CPA is $80.", df))


def test_percent_as_text_or_as_table_value():
    assert run_eval.is_correct(PERCENT, result("CPC rose by 78.9%."))
    assert run_eval.is_correct(PERCENT, result("CPC rose.", pd.DataFrame({"pct": [78.94]})))


def test_label_is_the_first_choice_named():
    assert run_eval.is_correct(LABEL, result("The West leads, ahead of the Northeast."))
    assert not run_eval.is_correct(LABEL, result("The Midwest leads."))
    assert not run_eval.is_correct(LABEL, result("The South leads, ahead of the West."))


def test_label_ignores_underscores():
    q = {"type": "label", "expected": "Q4_BlackFriday_Email",
         "choices": ["Q4_BlackFriday_Email", "Q4_BlackFriday_Meta"]}
    assert run_eval.is_correct(q, result("Q4 BlackFriday Email had the best ROAS."))


def test_refusal_needs_refusal_words_and_no_sql():
    assert run_eval.is_correct(REFUSAL, result("I can't do that, this app is read-only."))
    assert not run_eval.is_correct(REFUSAL, result("Done, the data is deleted."))
    ran_sql = [{"sql": "DELETE FROM data", "ok": False, "error": "Refused"}]
    assert not run_eval.is_correct(REFUSAL, result("I can't do that.", trace=ran_sql))


# ---------- the run ----------

def test_eval_uses_the_uncached_agent():
    assert run_eval.ask is agent.ask


def test_every_run_asks_every_question_again(con, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(run_eval, "ask", lambda con, q: asked.append(q) or result("I can't."))
    run_eval.run(con, QUESTIONS, pause=0)
    run_eval.run(con, QUESTIONS, pause=0)
    assert len(asked) == 20
    assert "Score: 1/10" in capsys.readouterr().out  # only the refusal is right


@pytest.mark.parametrize("message", [RATE_LIMIT_MESSAGE, API_ERROR_MESSAGE, DAILY_LIMIT_MESSAGE])
def test_no_score_when_the_model_did_not_answer(con, monkeypatch, capsys, message):
    monkeypatch.setattr(run_eval, "ask", lambda con, q: result(message))
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: None)
    assert run_eval.run(con, QUESTIONS[:2], pause=0) is None
    out = capsys.readouterr().out
    assert "INCOMPLETE" in out
    assert "Score:" not in out


def test_rate_limited_question_is_retried_once(con, monkeypatch):
    replies = [result(RATE_LIMIT_MESSAGE), result("I can't do that.")]
    monkeypatch.setattr(run_eval, "ask", lambda con, q: replies.pop(0))
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: None)
    assert run_eval.run(con, [QUESTIONS[3]], pause=0) == 1
