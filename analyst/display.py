"""Make a table or an answer easy to read on screen. Display only: always works on a copy."""

from decimal import Decimal

import pandas as pd

DECIMALS = 2


def _clean_column(column):
    """Drop "00:00:00" from a date column, or round a decimal column."""
    if pd.api.types.is_datetime64_any_dtype(column):
        times = column.dropna()
        # Only when every time is midnight: a real time such as 08:30 is kept.
        if (times == times.dt.normalize()).all():
            return column.dt.date
        return column
    if pd.api.types.is_float_dtype(column):
        return column.round(DECIMALS)
    if column.dtype == object:  # DuckDB DECIMAL values arrive as Python Decimal objects
        return column.map(lambda v: round(v, DECIMALS) if isinstance(v, Decimal) else v)
    return column


def answer_for_markdown(answer):
    """Copy of the answer that is safe for st.markdown: no "**", and "$" escaped
    (Streamlit shows the text between two "$" as a LaTeX formula)."""
    text = answer.replace("**", "").replace("\\$", "$")  # undo existing escapes first
    return text.replace("$", "\\$")


def for_display(df):
    """Copy of df with plain dates and decimals rounded to 2 places."""
    columns = [_clean_column(df.iloc[:, i]) for i in range(df.shape[1])]
    return pd.concat(columns, axis=1) if columns else df.copy()
