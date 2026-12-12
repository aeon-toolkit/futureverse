"""Slide figure: SCUM on M4 with the known seasonal period, aeon's estimate and the best estimate.

A plain shaded table (OWA vs Naive2 by frequency and overall), in the style of
``plot_randf_tables.py``: blue better than Naive2, red worse; the best of the three
per column in bold with an outline. Values from ``scum_period_score.py``.

    python scripts/plot_scum_period_simple.py --owa results/aeon-8585c7bf/scum-period/owa.csv --out <dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from plot_randf_tables import table  # noqa: E402

ROWS = [("SCUM", "Known period (M4)", "Known period (M4 nominal)"),
        ("SCUM", "aeon estimate", "Estimated: aeon calc_seasonal_period"),
        ("SCUM", "Best estimate", "Estimated: ACF of differences (refined)")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--owa", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    owa = pd.read_csv(args.owa, index_col=0)
    table(owa, [("yearly", "Yearly"), ("quarterly", "Quarterly"), ("monthly", "Monthly"),
                ("weekly", "Weekly"), ("daily", "Daily"), ("hourly", "Hourly"), ("all", "All")],
          "SCUM on M4 when the seasonal period must be estimated (OWA vs Naive2)",
          "100,000 series. M4 fixes the period by data type (yearly, weekly, daily = 1; quarterly 4; monthly 12; hourly 24).\n"
          "aeon estimate: calc_seasonal_period (never returns lag 24, so hourly gets 1). Best estimate: strongest\n"
          "significant ACF peak of the differenced series, lags up to min(n/3, 400), preferring a divisor peak.",
          0.45, 1.6, args.out / "scum_period_simple", rows=ROWS, decimals=3)


if __name__ == "__main__":
    main()
