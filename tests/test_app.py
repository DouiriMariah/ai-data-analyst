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
