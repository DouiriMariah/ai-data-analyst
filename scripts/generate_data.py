"""Generate the synthetic marketing dataset (SPEC.md section 4).

One row per date x region x campaign, from 2026-06-01 to 2026-12-15.
The numbers are fake but realistic, with 4 built-in trends (see comments).

Usage:
    .venv\\Scripts\\python scripts/generate_data.py [--seed 42] [--out data/campaigns.csv]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

START_DATE = "2026-06-01"
END_DATE = "2026-12-15"

COLUMNS = [
    "date", "region", "channel", "campaign",
    "spend", "impressions", "clicks", "conversions", "revenue",
]

# Region settings.
# volume: how many impressions a region gets (West is the biggest market -> trend 3).
# cvr_boost: conversion rate multiplier (Midwest converts best -> trend 3).
REGIONS = {
    "Northeast": {"volume": 1.1, "cvr_boost": 1.0},
    "South": {"volume": 1.0, "cvr_boost": 1.0},
    "Midwest": {"volume": 0.8, "cvr_boost": 1.3},
    "West": {"volume": 1.4, "cvr_boost": 1.0},
}

# Channel settings (average values for one row = one campaign, one region, one day).
# impressions: daily impressions; Programmatic is huge (trend 4), Email is small (trend 1).
# cpm: cost per 1,000 impressions in USD; Email is very cheap (trend 1).
# ctr: click-through rate; Programmatic is very low (trend 4).
# cvr: conversion rate (conversions / clicks).
CHANNELS = {
    "Meta": {"impressions": 40_000, "cpm": 10.0, "ctr": 0.012, "cvr": 0.025},
    "Google": {"impressions": 25_000, "cpm": 45.0, "ctr": 0.030, "cvr": 0.040},
    "Email": {"impressions": 6_000, "cpm": 6.0, "ctr": 0.020, "cvr": 0.030},
    "Programmatic": {"impressions": 200_000, "cpm": 2.5, "ctr": 0.0015, "cvr": 0.020},
}

# Campaigns: (name, channel, first day, last day, volume multiplier).
# Each channel has one always-on campaign plus at most one seasonal campaign at a time.
CAMPAIGNS = [
    ("AlwaysOn_Meta_Prospecting", "Meta", START_DATE, END_DATE, 1.0),
    ("Q3_BackToSchool_Meta", "Meta", "2026-07-15", "2026-09-15", 0.7),
    ("Q4_BlackFriday_Meta", "Meta", "2026-11-01", END_DATE, 0.9),
    ("AlwaysOn_Google_Search", "Google", START_DATE, END_DATE, 1.0),
    ("Q3_BackToSchool_Google", "Google", "2026-08-01", "2026-09-15", 0.7),
    ("Q4_Holiday_Google", "Google", "2026-11-15", END_DATE, 0.9),
    ("AlwaysOn_Email_Newsletter", "Email", START_DATE, END_DATE, 1.0),
    ("Q3_Summer_Email", "Email", START_DATE, "2026-08-31", 0.6),
    ("Q4_BlackFriday_Email", "Email", "2026-11-15", "2026-12-01", 0.9),
    ("AlwaysOn_Programmatic_Display", "Programmatic", START_DATE, END_DATE, 1.0),
    ("Q3_Summer_Programmatic", "Programmatic", START_DATE, "2026-07-31", 0.6),
    ("Q4_Holiday_Programmatic", "Programmatic", "2026-10-01", END_DATE, 0.8),
]

AVERAGE_ORDER_VALUE = 80.0  # USD revenue per conversion, on average


def build_grid():
    """Return one row per date x region x active campaign (no metrics yet)."""
    rows = []
    for date in pd.date_range(START_DATE, END_DATE, freq="D"):
        for region in REGIONS:
            for name, channel, first, last, volume in CAMPAIGNS:
                if pd.Timestamp(first) <= date <= pd.Timestamp(last):
                    rows.append((date, region, channel, name, volume))
    return pd.DataFrame(rows, columns=["date", "region", "channel", "campaign", "campaign_volume"])


def meta_price_boost(dates, channels):
    """Trend 2: Meta auctions get expensive around Black Friday.

    Meta CPM is x1.8 in November and x1.3 in December, so Meta CPC rises sharply.
    """
    boost = np.ones(len(dates))
    is_meta = channels == "Meta"
    boost[is_meta & (dates.dt.month == 11)] = 1.8
    boost[is_meta & (dates.dt.month == 12)] = 1.3
    return boost


def add_metrics(grid, rng):
    """Fill spend, impressions, clicks, conversions and revenue with random values."""
    n = len(grid)
    channel = grid["channel"]
    region = grid["region"]

    def channel_value(key):
        return channel.map(lambda c: CHANNELS[c][key]).to_numpy()

    def region_value(key):
        return region.map(lambda r: REGIONS[r][key]).to_numpy()

    # Impressions: channel size x region size x campaign size, with daily noise.
    mean_impressions = (
        channel_value("impressions") * region_value("volume") * grid["campaign_volume"].to_numpy()
    )
    impressions = np.round(mean_impressions * rng.lognormal(0, 0.25, n)).astype(int)

    # Clicks and conversions: random draws, so clicks <= impressions and conversions <= clicks.
    # At least 1 of each, so the only zero rows are the few added on purpose (add_zero_rows).
    clicks = np.maximum(rng.binomial(impressions, channel_value("ctr")), 1)
    cvr = channel_value("cvr") * region_value("cvr_boost")
    conversions = np.maximum(rng.binomial(clicks, np.minimum(cvr, 1.0)), 1)

    # Spend: pay per 1,000 impressions, more expensive for Meta in Nov/Dec (trend 2).
    cpm = channel_value("cpm") * meta_price_boost(grid["date"], channel) * rng.lognormal(0, 0.1, n)
    spend = impressions / 1000 * cpm

    # Revenue: each conversion brings about $80, with some noise.
    revenue = conversions * AVERAGE_ORDER_VALUE * rng.lognormal(0, 0.2, n)

    data = grid.copy()
    data["spend"] = spend
    data["impressions"] = impressions
    data["clicks"] = clicks
    data["conversions"] = conversions
    data["revenue"] = revenue
    return data


def add_zero_rows(data, rng):
    """Force a few rows with 0 clicks or 0 conversions (tests division by zero later).

    6 rows: ads shown but nobody clicked (clicks, conversions and revenue = 0).
    4 rows: clicks but no sale (conversions and revenue = 0).
    """
    picked = rng.choice(len(data), size=10, replace=False)
    no_clicks, no_sales = picked[:6], picked[6:]
    data.loc[no_clicks, ["clicks", "conversions", "revenue"]] = 0
    data.loc[no_sales, ["conversions", "revenue"]] = 0
    return data


def generate(seed):
    """Build the full dataset as a DataFrame with the SPEC columns."""
    rng = np.random.default_rng(seed)
    data = add_metrics(build_grid(), rng)
    data = add_zero_rows(data, rng)
    data["spend"] = data["spend"].round(2)
    data["revenue"] = data["revenue"].round(2)
    data["date"] = data["date"].dt.strftime("%Y-%m-%d")
    return data[COLUMNS]


def main():
    parser = argparse.ArgumentParser(description="Generate the synthetic campaigns dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/campaigns.csv")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = generate(args.seed)
    data.to_csv(out, index=False, lineterminator="\n")
    print(f"Wrote {len(data)} rows to {out}")


if __name__ == "__main__":
    main()
