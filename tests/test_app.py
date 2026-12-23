"""Smoke test for app.py the app runs, answers and shows the data."""

import tomllib
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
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


# ---------- CSV upload: bad files, limits, dataset change ----------

OTHER_BYTES = (ROOT / "tests" / "fixtures" / "other.csv").read_bytes()
NOT_CSV_MESSAGE = "This file is not a CSV. Remove it or upload a .csv file."
FALLBACK_WARNING = "Your file could not be read. Using the sample dataset instead."
PRIVACY_NOTE = ("Demo app: do not upload confidential data. Column names, sample rows and "
                "query results are sent to the LLM provider.")
SAMPLE_ROWS = 4892

# (file name, content, text expected in the error)
BAD_FILES = [
    ("notes.txt", OTHER_BYTES, NOT_CSV_MESSAGE),  # valid content, wrong extension
    ("broken.csv", bytes(range(256)) * 10, "This file is not a valid CSV"),
    ("empty.csv", b"", "The file is empty."),
    ("blank.csv", b" ", "The file is empty."),
]


def open_app():
    return AppTest.from_file(str(APP), default_timeout=30).run()


def upload(at, name, content):
    return at.file_uploader[0].upload(name, content, "text/csv").run()


def click(at, label):
    return next(b for b in at.button if b.label == label).click().run()


def answer_is_shown(at):
    return any("Fake answer" in m.value for m in at.markdown)


@pytest.mark.parametrize("name, content, message", BAD_FILES)
def test_bad_file_shows_error_below_uploader_and_warning_on_top(name, content, message):
    at = upload(open_app(), name, content)
    assert not at.exception

    # The error is in "About the data", below the uploader (so the X stays visible).
    about = at.expander[-1]
    assert about.label == "About the data"
    types = [el.type for el in about]
    assert types.index("file_uploader") < types.index("error")
    assert message in about.error[0].value

    # The short warning is near the top, above the question box.
    page = list(at.main)
    warning = next(i for i, el in enumerate(page) if el.type == "warning")
    box = next(i for i, el in enumerate(page) if el.type == "text_input")
    assert page[warning].value == FALLBACK_WARNING
    assert warning < box


@pytest.mark.parametrize("name, content, message", BAD_FILES)
def test_sample_dataset_still_answers_after_a_bad_file(monkeypatch, name, content, message):
    calls = fake_agent(monkeypatch)
    at = upload(open_app(), name, content)
    assert [b.label for b in at.button if b.label != "Ask"] == list(EXAMPLES)

    at.text_input[0].set_value("Total spend?").run()
    click(at, "Ask")
    assert not at.exception
    assert calls == [(SAMPLE_ROWS, "Total spend?")]
    assert answer_is_shown(at)


def test_uppercase_csv_extension_is_accepted():
    at = upload(open_app(), "OTHER.CSV", OTHER_BYTES)
    assert not at.exception
    assert len(at.error) == 0
    assert len(at.warning) == 0
    assert at.metric[0].value == "10"


def test_old_answer_is_cleared_when_the_dataset_changes(monkeypatch):
    fake_agent(monkeypatch)
    at = click(open_app(), "Meta CPC by month")
    assert answer_is_shown(at)

    upload(at, "other.csv", OTHER_BYTES)  # new file
    assert not answer_is_shown(at)

    at.text_input[0].set_value("How many units?").run()
    click(at, "Ask")
    assert answer_is_shown(at)

    at.file_uploader[0].set_value(None).run()  # file removed: back to the sample
    assert at.metric[0].value == f"{SAMPLE_ROWS:,}"
    assert not answer_is_shown(at)


def test_answer_is_kept_when_the_dataset_does_not_change(monkeypatch):
    fake_agent(monkeypatch)
    at = click(open_app(), "Meta CPC by month")
    upload(at, "notes.txt", b"hello")  # bad file: still the sample dataset
    assert answer_is_shown(at)


def test_example_buttons_only_with_the_sample_dataset():
    hint = "Ask a question about your file"
    at = open_app()
    assert [b.label for b in at.button if b.label != "Ask"] == list(EXAMPLES)
    assert all(hint not in c.value for c in at.caption)

    upload(at, "other.csv", OTHER_BYTES)
    assert [b.label for b in at.button] == ["Ask"]
    assert any(hint in c.value for c in at.caption)


def test_privacy_note_is_below_the_uploader():
    about = open_app().expander[-1]
    items = list(about)
    uploader = next(i for i, el in enumerate(items) if el.type == "file_uploader")
    note = next(i for i, el in enumerate(items) if el.type == "caption" and el.value == PRIVACY_NOTE)
    assert uploader < note


def test_upload_size_is_limited_to_10_mb():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["server"]["maxUploadSize"] == 10


def test_only_5_datasets_stay_in_memory(monkeypatch):
    import analyst.db

    loaded = []
    real_load = analyst.db.load_csv

    def counting_load(source):
        loaded.append(source)
        return real_load(source)

    monkeypatch.setattr(analyst.db, "load_csv", counting_load)
    st.cache_resource.clear()
    files = [b"a,b\n1,%d\n" % i for i in range(6)]
    at = open_app()
    for content in files:
        upload(at, "f.csv", content)
    upload(at, "f.csv", files[-1])  # recent: still in memory
    assert loaded.count(files[-1]) == 1
    upload(at, "f.csv", files[0])  # oldest: was dropped, so it is loaded again
    assert loaded.count(files[0]) == 2
    st.cache_resource.clear()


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


def show_answer(monkeypatch, answer):
    """Ask one question; the fake agent gives `answer`. Returns (app, result dict)."""
    import analyst.agent

    fake = {"answer": answer, "sql": None, "df": None, "trace": []}
    monkeypatch.setattr(analyst.agent, "ask", lambda con, question: fake)
    return click(open_app(), "Meta CPC by month"), fake


def test_dollar_amounts_are_shown_and_stored_answer_is_unchanged(monkeypatch):
    answer = "CPC was **between** $0.83 and $0.85."
    at, fake = show_answer(monkeypatch, answer)
    assert r"**CPC was between \$0.83 and \$0.85.**" in [m.value.strip() for m in at.markdown]
    assert at.session_state.result["answer"] == answer
    assert fake["answer"] == answer  # same dict as in the cache


def test_only_the_first_line_is_bold(monkeypatch):
    """If the model adds a table after the sentence, no stray ** is shown."""
    at, _ = show_answer(monkeypatch, "Paris sold 198.\n\n| store |\n|---|\n| Paris |")
    assert "**Paris sold 198.**\n\n| store |\n|---|\n| Paris |" in [m.value.strip() for m in at.markdown]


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
