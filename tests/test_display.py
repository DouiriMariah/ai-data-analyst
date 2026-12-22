"""Tests for analyst/display.py: clean dates and 2 decimals, on a copy of the data."""

import datetime as dt
from decimal import Decimal

import pandas as pd

from analyst.db import get_sample_rows, load_csv
from analyst.display import for_display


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
