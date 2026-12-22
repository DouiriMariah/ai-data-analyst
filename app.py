"""Streamlit UI for the AI Data Analyst. UI only: data logic lives in analyst/."""

from pathlib import Path

import pandas as pd
import streamlit as st

import analyst.agent
from analyst import quota
from analyst.charts import pick_chart
from analyst.db import get_row_count, get_sample_rows, get_schema, load_csv

DEFAULT_CSV = Path(__file__).parent / "data" / "campaigns.csv"


@st.cache_resource(show_spinner="Loading data...")
def load_data(source):
    """Load the CSV once per distinct file (path or uploaded bytes)."""
    return load_csv(source)


st.title("AI Data Analyst")
st.write("Ask questions about your marketing data.")

uploaded = st.file_uploader("Upload a CSV file", type="csv")
if uploaded is not None:
    source = uploaded.getvalue()
    dataset = quota.dataset_id(source)
else:
    source = str(DEFAULT_CSV)
    dataset = quota.dataset_id(DEFAULT_CSV.read_bytes())
    st.info("Using sample dataset (synthetic)")

try:
    con = load_data(source)
except ValueError as e:
    st.error(str(e))
    st.stop()

st.metric("Rows", f"{get_row_count(con):,}")

st.subheader("Columns")
schema = pd.DataFrame(get_schema(con), columns=["column", "type"])
st.dataframe(schema, hide_index=True)

st.subheader("First 5 rows")
st.dataframe(get_sample_rows(con, 5), hide_index=True)

# ---------- Ask a question ----------

EXAMPLES = [
    "What is the total spend by channel?",
    "What is the ROAS by channel?",
    "What was the daily revenue in November 2026?",
]

# Touch st.secrets so Streamlit loads it and copies root-level keys into
# os.environ, which is where the agent reads its config. Values are never shown.
try:
    _ = "LLM_API_KEY" in st.secrets
except Exception:
    pass  # no secrets file: the agent will report what is missing

st.subheader("Ask a question")
example_clicked = False
for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    if col.button(example, use_container_width=True):
        st.session_state.question = example  # set before the text input is drawn
        example_clicked = True

question = st.text_input("Your question", key="question")
if (st.button("Ask", type="primary") or example_clicked) and question.strip():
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
    st.markdown(f"**{result['answer']}**")
    _, chart = pick_chart(result["df"])
    if chart is not None:
        st.altair_chart(chart, width="stretch")
    if result["df"] is not None:
        st.dataframe(result["df"], hide_index=True)
    if result["sql"]:
        st.code(result["sql"], language="sql")
    with st.expander("How the agent worked"):
        if not result["trace"]:
            st.write("No SQL was run.")
        for i, step in enumerate(result["trace"], start=1):
            status = "success" if step["ok"] else f"error: {step['error']}"
            st.write(f"Tool call {i}: {status}")
            st.code(step["sql"], language="sql")
