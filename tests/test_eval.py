"""Tests for eval/run_eval.py (Task 6). The model is never called: ask() is faked.

The values below are made up on purpose: they are not the real expected answers."""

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


def result(answer, df=None, trace=None, usage=None):
    """Same shape as the dict returned by ask()."""
    return {"answer": answer, "sql": None, "df": df, "trace": trace or [],
            "rate_limit": None, "usage": usage}


NUMBER = {"type": "number", "expected": 50.0, "tolerance": 0.01}
PERCENT = {"type": "number", "expected": 0.25, "tolerance": 0.01, "percent": True}
LABEL = {"type": "label", "expected": "Blue", "choices": ["Red", "Darkblue", "Green", "Blue"]}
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
        same = abs(value - q["expected"]) <= 1e-4 * abs(q["expected"])
    else:
        same = value == q["expected"]
    assert same is True, "different"  # never print the expected value


# ---------- scoring ----------

@pytest.mark.parametrize("answer, expected", [
    ("Revenue was $1,234,567.89.", [1234567.89]),
    ("About $1.5M in total", [1500000]),
    ("It is 0.5%.", [0.005]),
    ("CPC fell by -3.5 percent", [-0.035]),
    ("No number here", []),
])
def test_numbers_in_text(answer, expected):
    assert run_eval.numbers_in_text(answer) == pytest.approx(expected)


def test_number_right_and_wrong():
    assert run_eval.is_correct(NUMBER, result("The value is $50.20."))
    assert not run_eval.is_correct(NUMBER, result("The value is $52.00."))


def test_number_can_come_from_a_one_row_table():
    df = pd.DataFrame({"x": [50.0]})
    assert run_eval.is_correct(NUMBER, result("The value is about $52.", df))


def test_number_hidden_in_a_long_table_is_not_enough():
    df = pd.DataFrame({"x": [50.0, 80.0]})
    assert not run_eval.is_correct(NUMBER, result("The value is $80.", df))


def test_percent_as_text_or_as_table_value():
    assert run_eval.is_correct(PERCENT, result("It rose by 25.1%."))
    assert run_eval.is_correct(PERCENT, result("It rose.", pd.DataFrame({"pct": [25.0]})))


def test_label_is_the_first_choice_named():
    assert run_eval.is_correct(LABEL, result("Blue leads, ahead of Red."))
    assert not run_eval.is_correct(LABEL, result("Darkblue leads."))
    assert not run_eval.is_correct(LABEL, result("Green leads, ahead of Blue."))


def test_label_ignores_underscores():
    q = {"type": "label", "expected": "Summer_Sale_A", "choices": ["Summer_Sale_A", "Summer_Sale_B"]}
    assert run_eval.is_correct(q, result("Summer Sale A had the best result."))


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
    out = capsys.readouterr().out
    assert "Score: 1/10" in out  # only the refusal is right
    assert "Expected" not in out  # expected values go to results.md only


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
    rows = run_eval.run(con, [QUESTIONS[3]], pause=0)
    assert [row["ok"] for row in rows] == [True]


# ---------- results.md ----------

def usage(prompt, completion, total):
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


def make_row(id, answer, ok, tokens):
    return {"id": id, "level": "easy", "question": f"Question {id}?", "expected": 50.0,
            "answer": answer, "ok": ok, "usage": tokens}


def test_results_file_has_model_date_score_table_and_tokens():
    rows = [make_row(1, "It is\n50 | ok", True, usage(100, 20, 130)),
            make_row(2, "No idea", False, usage(300, 40, 350))]
    text = run_eval.results_markdown(rows, "fake-model", "2026-01-02")
    assert "fake-model" in text
    assert "2026-01-02" in text
    assert "1/2" in text
    assert "| 1 | easy | Question 1? | 50.0 | It is 50 \\| ok | pass |" in text
    assert "| 2 | easy | Question 2? | 50.0 | No idea | fail |" in text
    assert "240 (input 200, output 30)" in text


def test_results_file_when_the_provider_gives_no_usage():
    text = run_eval.results_markdown([make_row(1, "50", True, None)], "m", "2026-01-02")
    assert "Average tokens per question: not available" in text


def run_main(monkeypatch, tmp_path, answer):
    monkeypatch.setattr(run_eval, "RESULTS_PATH", tmp_path / "results.md")
    monkeypatch.setattr(run_eval, "load_local_secrets", lambda path: None)
    monkeypatch.setattr(run_eval, "ask", lambda con, q: result(answer))
    monkeypatch.setattr(run_eval.time, "sleep", lambda s: None)
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    run_eval.main()


def test_main_writes_the_results_file(monkeypatch, tmp_path):
    run_main(monkeypatch, tmp_path, "I can't.")
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "fake-model" in text and "1/10" in text


def test_incomplete_run_keeps_the_old_results_file(monkeypatch, tmp_path):
    (tmp_path / "results.md").write_text("old", encoding="utf-8")
    with pytest.raises(SystemExit):
        run_main(monkeypatch, tmp_path, DAILY_LIMIT_MESSAGE)
    assert (tmp_path / "results.md").read_text(encoding="utf-8") == "old"
