"""Pick and build an automatic chart (Altair) from the agent's result table.

pick_chart(df) -> (kind, chart), kind is "bar", "line" or None.
The y axis is always the first number column (the agent is told to put the
metric the question asks about first).
"""

import altair as alt
import pandas as pd

MAX_BARS = 50  # more categories than this: a chart is unreadable, show the table only
MAX_COLORS = 10  # more colors than this: the legend is unreadable
ACRONYMS = {"roas", "ctr", "cpc", "cvr", "cpa", "usd", "id"}
NO_CHART = (None, None)


def nice_title(name):
    """Column name -> axis title in plain words: total_spend -> 'Total spend', roas -> 'ROAS'."""
    words = str(name).replace("_", " ").split()
    words = [w.upper() if w.lower() in ACRONYMS else w.lower() for w in words]
    if words and words[0].islower():
        words[0] = words[0].capitalize()
    return " ".join(words)


def is_number_column(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def is_date_column(series):
    """True for a date dtype, or text / date objects whose values all parse as dates."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if is_number_column(series) or pd.api.types.is_bool_dtype(series):
        return False
    values = series.dropna()
    if values.empty:
        return False
    if all(hasattr(v, "year") and hasattr(v, "month") for v in values):  # datetime.date objects
        return True
    parsed = pd.to_datetime(values.astype(str), format="ISO8601", errors="coerce")
    return bool(parsed.notna().all())


def split_columns(df):
    """Sort the columns into dates, numbers and text (in table order)."""
    dates, numbers, texts = [], [], []
    for col in df.columns:
        if is_number_column(df[col]):
            numbers.append(col)
        elif is_date_column(df[col]):
            dates.append(col)
        else:
            texts.append(col)
    return dates, numbers, texts


def tooltips(df):
    """One tooltip line per column, with a readable title. Decimals show 2 places."""
    lines = []
    for col in df.columns:
        options = {"format": ",.2f"} if pd.api.types.is_float_dtype(df[col]) else {}
        lines.append(alt.Tooltip(col, title=nice_title(col), **options))
    return lines


def line_chart(df, date_col, y, color_col=None):
    """Line over time, x ascending. One colored line per value of color_col, if given."""
    data = df.copy()
    data[date_col] = pd.to_datetime(data[date_col].astype(str), format="ISO8601")
    data = data.sort_values(date_col).reset_index(drop=True)
    enc = {
        "x": alt.X(date_col, type="temporal", title=nice_title(date_col)),
        "y": alt.Y(y, type="quantitative", title=nice_title(y)),
        "tooltip": tooltips(data),
    }
    if color_col:
        enc["color"] = alt.Color(color_col, type="nominal", title=nice_title(color_col))
    return alt.Chart(data).mark_line(point=True).encode(**enc)


def bar_chart(df, x, y):
    """Simple bar chart, bars sorted from highest to lowest."""
    data = df.sort_values(y, ascending=False).reset_index(drop=True)
    return alt.Chart(data).mark_bar().encode(
        x=alt.X(x, type="nominal", sort="-y", title=nice_title(x)),
        y=alt.Y(y, type="quantitative", title=nice_title(y)),
        tooltip=tooltips(data),
    )


def grouped_bar_chart(df, x, group, y):
    """Bars side by side (not stacked): x = first text column, one color per group."""
    data = df.sort_values(y, ascending=False).reset_index(drop=True)
    return alt.Chart(data).mark_bar().encode(
        x=alt.X(x, type="nominal", title=nice_title(x)),
        xOffset=alt.XOffset(group, type="nominal"),
        y=alt.Y(y, type="quantitative", title=nice_title(y)),
        color=alt.Color(group, type="nominal", title=nice_title(group)),
        tooltip=tooltips(data),
    )


def pick_chart(df):
    """Choose the chart from the shape of the table. Returns (kind, chart) or (None, None)."""
    # Nothing to compare: no data, or a single row (the sentence says it all).
    if df is None or len(df) < 2:
        return NO_CHART
    dates, numbers, texts = split_columns(df)
    if not numbers:
        return NO_CHART
    y = numbers[0]  # the metric the question asks about

    # Line: one date column, plus at most one text column for the colors.
    if dates:
        if len(dates) > 1 or len(texts) > 1:
            return NO_CHART
        color = texts[0] if texts else None
        if color and df[color].nunique() > MAX_COLORS:
            return NO_CHART
        return "line", line_chart(df, dates[0], y, color)

    # Bar: one text column.
    if len(texts) == 1:
        if df[texts[0]].nunique() > MAX_BARS:
            return NO_CHART
        return "bar", bar_chart(df, texts[0], y)

    # Grouped bar: two text columns.
    if len(texts) == 2:
        x, group = texts
        if df[x].nunique() > MAX_BARS or df[group].nunique() > MAX_COLORS:
            return NO_CHART
        return "bar", grouped_bar_chart(df, x, group, y)

    # Only numbers, or 3+ text columns: too complex, table only.
    return NO_CHART
