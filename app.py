"""Streamlit UI for the AI Data Analyst. UI only: data logic lives in analyst/."""

from pathlib import Path

import pandas as pd
import streamlit as st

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
else:
    source = str(DEFAULT_CSV)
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
