"""Tests for analyst/display.py: clean dates and 2 decimals, on a copy of the data."""

import datetime as dt
from decimal import Decimal

import pandas as pd

from analyst.db import get_sample_rows, load_csv
from analyst.display import answer_for_markdown, for_display


def test_midnight_timestamps_become_plain_dates():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-11-01", "2026-11-02"])})
    assert for_display(df)["date"].tolist() == [dt.date(2026, 11, 1), dt.date(2026, 11, 2)]


def test_real_times_are_kept():
    df = pd.DataFrame({"at": pd.to_datetime(["2026-11-01 08:30", "2026-11-02 00:00"])})
    assert for_display(df)["at"].tolist() == df["at"].tolist()


def test_decimals_are_rounded_to_2_places():
    df = pd.DataFrame({"roas": [9.12345, 2.0], "cost": [Decimal("1.239"), None], "clicks": [3, 4]})
    shown = for_display(df)
    assert shown["roas"].tolist() == [9.12, 2.0]
    assert shown["cost"].tolist()[0] == Decimal("1.24")
    assert shown["clicks"].tolist() == [3, 4]


def test_original_table_is_not_changed():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-11-01"]), "roas": [9.12345]})
    before = df.copy(deep=True)
    for_display(df)
    pd.testing.assert_frame_equal(df, before)


def test_duplicate_column_names_do_not_crash():
    df = pd.DataFrame([[1.234, 5.678]], columns=["x", "x"])
    assert for_display(df).values.tolist() == [[1.23, 5.68]]


def test_sample_rows_show_no_time():
    shown = for_display(get_sample_rows(load_csv("data/campaigns.csv")))
    assert str(shown["date"].iloc[0]) == "2026-06-01"


# ---------- Answer sentence ----------

def test_two_dollar_amounts_are_escaped_so_they_are_not_latex():
    shown = answer_for_markdown("CPC was between $0.83 and $0.85.")
    assert shown == r"CPC was between \$0.83 and \$0.85."


def test_already_escaped_dollar_is_not_escaped_twice():
    assert answer_for_markdown(r"CPC was \$0.83.") == r"CPC was \$0.83."


def test_bold_marks_are_removed():
    assert answer_for_markdown("**Email** has the best ROAS.") == "Email has the best ROAS."


def test_campaign_name_is_unchanged():
    assert answer_for_markdown("Q4_BlackFriday_Email") == "Q4_BlackFriday_Email"
