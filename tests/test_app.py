"""Smoke test for app.py the app runs, answers and shows the data."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
DEFAULT_CSV = ROOT / "data" / "campaigns.csv"


def test_app_runs_and_shows_row_count():
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception

    with open(DEFAULT_CSV, encoding="utf-8") as f:
        expected_rows = sum(1 for line in f if line.strip()) - 1

    # The row count is shown in a st.metric widget.
    values = [m.value for m in at.metric]
    assert f"{expected_rows:,}" in values


EXAMPLES = {
    "Best ROAS by region": "Which channel had the best ROAS in Q4 2026, by region?",
    "Daily revenue in Nov.": "What was the daily revenue in November 2026?",
    "Meta CPC by month": "How did Meta's CPC change by month in 2026?",
}


def fake_agent(monkeypatch, df=None):
    """Replace the agent (no LLM call). Returns the list of (row count, question) it receives."""
    import analyst.agent
    from analyst.db import get_row_count

    calls = []

    def ask(con, question):
        calls.append((get_row_count(con), question))
        return {"answer": "Fake answer.", "sql": None, "df": df, "trace": []}

    monkeypatch.setattr(analyst.agent, "ask", ask)
    return calls


@pytest.mark.parametrize("label, question", EXAMPLES.items())
def test_example_button_sends_the_full_question(monkeypatch, label, question):
    calls = fake_agent(monkeypatch)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert [b.label for b in at.button if b.label != "Ask"] == list(EXAMPLES)

    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception
    assert [q for _, q in calls] == [question]
    assert at.text_input[0].value == question


def test_question_first_and_data_in_collapsed_expander_at_the_bottom(monkeypatch):
    fake_agent(monkeypatch)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    next(b for b in at.button if b.label == "Meta CPC by month").click().run()

    assert at.title[0].value == "AI Data Analyst"
    assert any("Using sample dataset (synthetic)" in c.value for c in at.caption)

    about = at.expander[-1]
    assert about.label == "About the data"
    assert about.proto.expanded is False
    assert len(about.metric) == 1
    assert len(about.dataframe) == 2  # columns, first 5 rows
    assert len(about.get("file_uploader")) == 1

    # Order on the page: note, question box, answer, then the data expander.
    items = list(at.main)
    note = next(i for i, el in enumerate(items) if el.type == "caption")
    box = next(i for i, el in enumerate(items) if el.type == "text_input")
    answer = next(i for i, el in enumerate(items) if el.type == "markdown" and "Fake answer" in el.value)
    uploader = next(i for i, el in enumerate(items) if el.type == "file_uploader")
    assert note < box < answer < uploader


def test_uploaded_file_is_used_for_questions(monkeypatch):
    calls = fake_agent(monkeypatch)
    content = (ROOT / "tests" / "fixtures" / "other.csv").read_bytes()

    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.file_uploader[0].upload("other.csv", content, "text/csv").run()
    at.text_input[0].set_value("How many units?").run()
    next(b for b in at.button if b.label == "Ask").click().run()

    assert not at.exception
    assert calls == [(10, "How many units?")]  # other.csv has 10 rows
    assert at.metric[0].value == "10"
    assert all("sample dataset" not in c.value for c in at.caption)


def test_bad_upload_shows_error_and_keeps_the_uploader():
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.file_uploader[0].upload("bad.csv", b" ", "text/csv").run()
    assert not at.exception
    assert at.error[0].value == "The file is empty."
    assert len(at.file_uploader) == 1  # so the visitor can choose another file


def test_result_table_shows_clean_dates_and_2_decimals(monkeypatch):
    df = pd.DataFrame({"date": pd.to_datetime(["2026-11-01", "2026-11-02"]),
                       "revenue": [10.12345, 20.0]})
    fake_agent(monkeypatch, df)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    next(b for b in at.button if b.label == "Daily revenue in Nov.").click().run()

    shown = at.dataframe[0].value
    assert [str(d) for d in shown["date"]] == ["2026-11-01", "2026-11-02"]
    assert shown["revenue"].tolist() == [10.12, 20.0]
    assert df["revenue"].tolist() == [10.12345, 20.0]  # agent's data is untouched


def test_example_click_shows_sql_table_and_trace(monkeypatch):
    """Clicking an example runs the agent (mocked here: no LLM call) and shows the answer."""
    import analyst.agent

    fake = {
        "answer": "Email has the best ROAS at 9.1.",
        "sql": "SELECT channel FROM data",
        "df": pd.DataFrame({"channel": ["Email"], "roas": [9.1]}),
        "trace": [{"sql": "SELECT channel FROM data", "ok": True, "error": None}],
    }
    monkeypatch.setattr(analyst.agent, "ask", lambda con, question: fake)

    at = AppTest.from_file(str(APP), default_timeout=30).run()
    next(b for b in at.button if b.label == "Best ROAS by region").click().run()

    assert not at.exception
    assert at.text_input[0].value == "Which channel had the best ROAS in Q4 2026, by region?"
    assert any("best ROAS" in m.value for m in at.markdown)
    assert any(c.value == "SELECT channel FROM data" for c in at.code)
    assert len(at.dataframe) == 3  # schema, first 5 rows, result
    assert at.expander[0].label == "How the agent worked"


def test_answer_shows_insight_chart_table_sql_in_order(monkeypatch):
    """With a 2-row result the app draws a chart, in this order:
    insight, chart, table, SQL, then the "How the agent worked" expander."""
    import analyst.agent

    fake = {
        "answer": "Email has the best ROAS at 9.1.",
        "sql": "SELECT channel, roas FROM data",
        "df": pd.DataFrame({"channel": ["Email", "Meta"], "roas": [9.1, 2.3]}),
        "trace": [{"sql": "SELECT channel, roas FROM data", "ok": True, "error": None}],
    }
    monkeypatch.setattr(analyst.agent, "ask", lambda con, question: fake)

    at = AppTest.from_file(str(APP), default_timeout=30).run()
    next(b for b in at.button if b.label == "Best ROAS by region").click().run()
    assert not at.exception

    charts = at.get("vega_lite_chart")
    assert len(charts) == 1

    # Order of the elements drawn after the "Ask" button.
    types = [el.type for el in at.main]
    start = max(i for i, el in enumerate(at.main) if el.type == "markdown" and "best ROAS" in el.value)
    after = [t for t in types[start:] if t in ("markdown", "vega_lite_chart", "dataframe",
                                               "code", "expander")]
    assert after[:5] == ["markdown", "vega_lite_chart", "dataframe", "code", "expander"]


def test_session_limit_shows_demo_message(monkeypatch):
    """After 10 new questions in a session, the app shows the demo limit and does not call the agent."""
    import analyst.agent
    from analyst import quota

    calls = []
    monkeypatch.setattr(analyst.agent, "ask", lambda con, question: calls.append(question))

    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state[quota.COUNTER_KEY] = quota.MAX_NEW_QUESTIONS
    at.run()
    next(b for b in at.button if b.label == "Best ROAS by region").click().run()

    assert not at.exception
    assert calls == []
    assert any(quota.DEMO_LIMIT_MESSAGE in w.value for w in at.warning)
