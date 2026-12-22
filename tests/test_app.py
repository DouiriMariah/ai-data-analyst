"""Smoke test for app.py (Task 1): the app runs and shows the row count."""

from pathlib import Path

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


def test_question_ui_shows_3_examples_and_input():
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    labels = [b.label for b in at.button]
    assert "What is the ROAS by channel?" in labels
    assert len(at.text_input) == 1


def test_example_click_shows_sql_table_and_trace(monkeypatch):
    """Clicking an example runs the agent (mocked here: no LLM call) and shows the answer."""
    import pandas as pd

    import analyst.agent

    fake = {
        "answer": "Email has the best ROAS at 9.1.",
        "sql": "SELECT channel FROM data",
        "df": pd.DataFrame({"channel": ["Email"], "roas": [9.1]}),
        "trace": [{"sql": "SELECT channel FROM data", "ok": True, "error": None}],
    }
    monkeypatch.setattr(analyst.agent, "ask", lambda con, question: fake)

    at = AppTest.from_file(str(APP), default_timeout=30).run()
    next(b for b in at.button if b.label == "What is the ROAS by channel?").click().run()

    assert not at.exception
    assert at.text_input[0].value == "What is the ROAS by channel?"
    assert any("best ROAS" in m.value for m in at.markdown)
    assert any(c.value == "SELECT channel FROM data" for c in at.code)
    assert len(at.dataframe) == 3  # schema, first 5 rows, result
    assert at.expander[0].label == "How the agent worked"


def test_answer_shows_insight_chart_table_sql_in_order(monkeypatch):
    """With a 2-row result the app draws a chart, in this order:
    insight, chart, table, SQL, then the "How the agent worked" expander."""
    import pandas as pd

    import analyst.agent

    fake = {
        "answer": "Email has the best ROAS at 9.1.",
        "sql": "SELECT channel, roas FROM data",
        "df": pd.DataFrame({"channel": ["Email", "Meta"], "roas": [9.1, 2.3]}),
        "trace": [{"sql": "SELECT channel, roas FROM data", "ok": True, "error": None}],
    }
    monkeypatch.setattr(analyst.agent, "ask", lambda con, question: fake)

    at = AppTest.from_file(str(APP), default_timeout=30).run()
    next(b for b in at.button if b.label == "What is the ROAS by channel?").click().run()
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
    next(b for b in at.button if b.label == "What is the ROAS by channel?").click().run()

    assert not at.exception
    assert calls == []
    assert any(quota.DEMO_LIMIT_MESSAGE in w.value for w in at.warning)
