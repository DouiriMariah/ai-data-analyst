"""Streamlit UI for the AI Data Analyst. UI only: data logic lives in analyst/."""

from pathlib import Path

import pandas as pd
import streamlit as st

import analyst.agent
from analyst import quota
from analyst.charts import pick_chart
from analyst.db import get_row_count, get_sample_rows, get_schema, load_csv
from analyst.display import answer_for_markdown, for_display

DEFAULT_CSV = Path(__file__).parent / "data" / "campaigns.csv"

# Short button label -> full question sent to the agent.
EXAMPLES = {
    "Best ROAS by region": "Which channel had the best ROAS in Q4 2026, by region?",
    "Daily revenue in Nov.": "What was the daily revenue in November 2026?",
    "Meta CPC by month": "How did Meta's CPC change by month in 2026?",
}

NOT_CSV_MESSAGE = "This file is not a CSV. Remove it or upload a .csv file."
FALLBACK_WARNING = "Your file could not be read. Using the sample dataset instead."
PRIVACY_NOTE = ("Demo app: do not upload confidential data. Column names, sample rows and "
                "query results are sent to the LLM provider.")

st.set_page_config(page_title="AI Data Analyst")


@st.cache_resource(show_spinner="Loading data...", max_entries=5)
def load_data(source):
    """Load the CSV once per distinct file (path or uploaded bytes).
    Only the 5 latest datasets are kept, so old uploads leave memory."""
    return load_csv(source)


def use_example(text):
    """Button callback: runs before the page is redrawn, so it can fill the question box."""
    st.session_state.question = text
    st.session_state.example_clicked = True


st.title("AI Data Analyst")
st.write("Ask questions about your marketing data.")

# The data section sits at the bottom of the page, but its code runs first because
# the question needs the uploaded file. Containers fix the order on screen.
page = st.container()
about = st.expander("About the data", expanded=False)

# ---------- About the data (bottom) ----------

# No type="csv" here: Streamlit's own error message would cover the remove (X) button.
# We check the file ourselves and show the error below the uploader.
uploaded = about.file_uploader("Upload a CSV file")
con = None
if uploaded is not None:
    try:
        if not uploaded.name.lower().endswith(".csv"):
            raise ValueError(NOT_CSV_MESSAGE)
        source = uploaded.getvalue()
        con = load_data(source)
        dataset = quota.dataset_id(source)
    except ValueError as e:
        about.error(str(e))
        page.warning(FALLBACK_WARNING)
about.caption(PRIVACY_NOTE)

# No upload, or a bad one: use the sample dataset.
using_sample = con is None
if using_sample:
    con = load_data(str(DEFAULT_CSV))
    dataset = quota.dataset_id(DEFAULT_CSV.read_bytes())
    page.caption("Using sample dataset (synthetic)")

# The previous answer was about the previous dataset: forget it.
if st.session_state.get("dataset") != dataset:
    st.session_state.dataset = dataset
    st.session_state.result = None

with about:
    st.metric("Rows", f"{get_row_count(con):,}")
    st.write("Columns")
    schema = pd.DataFrame(get_schema(con), columns=["column", "type"])
    st.dataframe(schema, hide_index=True)
    st.write("First 5 rows")
    st.dataframe(for_display(get_sample_rows(con, 5)), hide_index=True)

# ---------- Ask a question (top) ----------

# Touch st.secrets so Streamlit loads it and copies root-level keys into
# os.environ, which is where the agent reads its config. Values are never shown.
try:
    _ = "LLM_API_KEY" in st.secrets
except Exception:
    pass  # no secrets file: the agent will report what is missing

with page:
    question = st.text_input("Your question", key="question")
    # A horizontal row wraps on small screens, so labels are never cut off.
    with st.container(horizontal=True):
        ask_clicked = st.button("Ask", type="primary")
        if using_sample:  # the examples are about the sample dataset only
            for label, text in EXAMPLES.items():
                st.button(label, on_click=use_example, args=(text,))
    if not using_sample:
        st.caption("Ask a question about your file")
    example_clicked = st.session_state.pop("example_clicked", False)

    if (ask_clicked or example_clicked) and question.strip():
        with st.spinner("The agent is working..."):
            try:
                # Cached answers are shared by all visitors; new questions count toward
                # this session's demo limit (protects the free-tier quota).
                st.session_state.result = quota.answer_question(
                    con, dataset, question, quota.SHARED_CACHE, st.session_state, analyst.agent.ask,
                )
            except RuntimeError as e:  # LLM not configured
                st.session_state.result = None
                st.error(str(e))

    # Kept in session_state so a rerun (e.g. a click elsewhere) does not call the LLM again.
    result = st.session_state.get("result")
    if result and result.get("limit_reached"):
        st.warning(result["answer"])
    elif result:
        # Order: insight, chart (if any), table, SQL, then how the agent worked.
        # Only the first line is bold: bold does not work across several paragraphs.
        sentence, _, rest = answer_for_markdown(result["answer"]).strip().partition("\n")
        st.markdown(f"**{sentence.strip()}**\n{rest}")
        _, chart = pick_chart(result["df"])
        if chart is not None:
            st.altair_chart(chart, width="stretch")
        if result["df"] is not None:
            st.dataframe(for_display(result["df"]), hide_index=True)
        if result["sql"]:
            st.code(result["sql"], language="sql")
        with st.expander("How the agent worked"):
            if not result["trace"]:
                st.write("No SQL was run.")
            for i, step in enumerate(result["trace"], start=1):
                status = "success" if step["ok"] else f"error: {step['error']}"
                st.write(f"Tool call {i}: {status}")
                st.code(step["sql"], language="sql")
