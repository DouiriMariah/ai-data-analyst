"""Tests for analyst/charts.py (Task 4): pick the right chart from a result table."""

import datetime

import pandas as pd

from analyst.charts import nice_title, pick_chart


def encoding(chart):
    """The chart's encoding as a plain dict (x, y, color, ...)."""
    return chart.to_dict()["encoding"]


# ---------- bar ----------

def test_text_and_number_gives_bar_sorted_descending():
    df = pd.DataFrame({"channel": ["Meta", "Email", "Google"], "roas": [2.0, 9.0, 4.0]})
    kind, chart = pick_chart(df)
    assert kind == "bar"
    enc = encoding(chart)
    assert enc["x"]["field"] == "channel"
    assert enc["x"]["sort"] == "-y"  # bars drawn from highest to lowest
    assert enc["y"]["field"] == "roas"
    assert list(chart.data["roas"]) == [9.0, 4.0, 2.0]  # data sorted descending too


def test_y_is_the_first_number_column():
    df = pd.DataFrame({"channel": ["Meta", "Email"], "roas": [2.0, 9.0], "total_spend": [500.0, 50.0]})
    kind, chart = pick_chart(df)
    assert kind == "bar"
    assert encoding(chart)["y"]["field"] == "roas"


def test_axis_titles_and_tooltips():
    df = pd.DataFrame({"channel": ["Meta", "Email"], "total_spend": [500.0, 50.0]})
    _, chart = pick_chart(df)
    enc = encoding(chart)
    assert enc["x"]["title"] == "Channel"
    assert enc["y"]["title"] == "Total spend"
    assert {t["field"] for t in enc["tooltip"]} == {"channel", "total_spend"}


def test_nice_title():
    assert nice_title("total_spend") == "Total spend"
    assert nice_title("roas") == "ROAS"
    assert nice_title("avg_cpc") == "Avg CPC"


def test_two_text_columns_give_grouped_bar():
    df = pd.DataFrame({
        "region": ["West", "West", "South", "South"],
        "channel": ["Meta", "Email", "Meta", "Email"],
        "roas": [2.0, 9.0, 3.0, 8.0],
    })
    kind, chart = pick_chart(df)
    assert kind == "bar"
    enc = encoding(chart)
    assert enc["x"]["field"] == "region"
    assert enc["color"]["field"] == "channel"
    assert enc["xOffset"]["field"] == "channel"  # side by side, not stacked
    assert enc["y"]["field"] == "roas"


# ---------- line ----------

def test_date_and_number_gives_line_ascending():
    df = pd.DataFrame({
        "date": [datetime.date(2026, 11, 3), datetime.date(2026, 11, 1), datetime.date(2026, 11, 2)],
        "revenue": [30.0, 10.0, 20.0],
    })
    kind, chart = pick_chart(df)
    assert kind == "line"
    enc = encoding(chart)
    assert enc["x"]["field"] == "date"
    assert enc["x"]["type"] == "temporal"
    assert enc["y"]["field"] == "revenue"
    assert chart.data["date"].is_monotonic_increasing
    assert list(chart.data["revenue"]) == [10.0, 20.0, 30.0]


def test_month_as_text_gives_line():
    df = pd.DataFrame({"month": ["2026-11-01", "2026-10-01", "2026-12-01"], "revenue": [2.0, 1.0, 3.0]})
    kind, chart = pick_chart(df)
    assert kind == "line"
    assert encoding(chart)["x"]["field"] == "month"
    assert chart.data["month"].is_monotonic_increasing


def test_date_text_and_number_gives_one_line_per_value():
    df = pd.DataFrame({
        "date": ["2026-11-01", "2026-11-01", "2026-11-02", "2026-11-02"],
        "channel": ["Meta", "Email", "Meta", "Email"],
        "revenue": [10.0, 5.0, 12.0, 6.0],
    })
    kind, chart = pick_chart(df)
    assert kind == "line"
    assert encoding(chart)["color"]["field"] == "channel"


# ---------- no chart ----------

def test_single_row_gives_no_chart():
    assert pick_chart(pd.DataFrame({"channel": ["Email"], "roas": [9.0]})) == (None, None)


def test_empty_df_gives_no_chart():
    assert pick_chart(pd.DataFrame({"channel": [], "roas": []})) == (None, None)
    assert pick_chart(None) == (None, None)


def test_only_text_columns_gives_no_chart():
    assert pick_chart(pd.DataFrame({"channel": ["Meta", "Email"], "region": ["West", "South"]})) == (None, None)


def test_more_than_50_bars_gives_no_chart():
    df = pd.DataFrame({"campaign": [f"c{i}" for i in range(60)], "spend": range(60)})
    assert pick_chart(df) == (None, None)


def test_three_text_columns_give_no_chart():
    df = pd.DataFrame({"a": ["x", "y"], "b": ["x", "y"], "c": ["x", "y"], "n": [1, 2]})
    assert pick_chart(df) == (None, None)


def test_more_than_10_colors_gives_no_chart():
    df = pd.DataFrame({
        "region": ["West"] * 12,
        "campaign": [f"c{i}" for i in range(12)],
        "spend": range(12),
    })
    assert pick_chart(df) == (None, None)


def test_tooltip_rounds_decimals_to_2_places():
    df = pd.DataFrame({"channel": ["Email", "Meta"], "roas": [9.12345, 2.3], "clicks": [3, 4]})
    _, chart = pick_chart(df)
    formats = {t["field"]: t.get("format") for t in chart.to_dict()["encoding"]["tooltip"]}
    assert formats == {"channel": None, "roas": ",.2f", "clicks": None}
