"""Slide figure: the importance of the seasonal period, SCUM on M4.

Left: SCUM OWA vs Naive2 by frequency with the M4 period (fixed per data type),
no seasonality, aeon ``calc_seasonal_period``, and the ACF-of-differences
estimator (``scum_period.py``). Values off the axis are marked with an arrow.
Right: how often each estimator returns the known period
(``period_estimators.py``; M4 nominal periods, yearly and daily 1).

    python scripts/plot_seasonal_period.py --scum results/aeon-8585c7bf/scum-period/owa.csv \\
        --recovery results/aeon-8585c7bf/period-estimators/recovery.csv --out <dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#8f8e88"
SETTINGS = [("Known period (M4 nominal)", "M4 period (fixed by data type)", "#2a78d6", "o"),
            ("No seasonality (period 1)", "No seasonality", NEUTRAL, "s"),
            ("Estimated: aeon calc_seasonal_period", "Estimated: aeon calc_seasonal_period", "#eb6834", "v"),
            ("Estimated: ACF of differences", "Estimated: ACF of differences", "#1baf7a", "D")]
FREQS = ["yearly", "quarterly", "monthly", "weekly", "daily", "hourly"]
XMAX = 1.25


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scum", type=Path, required=True)
    ap.add_argument("--recovery", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    owa = pd.read_csv(args.scum, index_col=0)
    rec = pd.read_csv(args.recovery, index_col=0)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.5, 6.4), facecolor=SURFACE,
                                 gridspec_kw=dict(width_ratios=[1.45, 1]))
    for a in (ax, bx):
        a.set_facecolor(SURFACE)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.tick_params(axis="y", length=0)
    # left: SCUM OWA
    rows = FREQS + ["all"]
    ys = np.arange(len(rows))[::-1]
    ax.axvline(1, color=INK2, lw=1)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    offs = np.linspace(0.27, -0.27, len(SETTINGS))
    off: dict = {}
    for (key, label, colour, marker), dy in zip(SETTINGS, offs):
        for y, f in zip(ys, rows):
            v = owa.loc[key, f]
            if v > XMAX:
                ax.scatter([XMAX], [y + dy], marker=">", s=60, color=colour, zorder=3, clip_on=False)
                off.setdefault(y, []).append((dy, f"{label.split(':')[-1].strip()}: {v:.2f}"))
            else:
                ax.scatter([v], [y + dy], marker=marker, s=58, color=colour, edgecolor=SURFACE,
                           linewidth=1, zorder=3)
    for y, items in off.items():  # values off the axis, one stacked label per row
        ax.text(XMAX - 0.012, y + np.mean([d for d, _ in items]), "off scale →\n" + "\n".join(t for _, t in items),
                ha="right", va="center", fontsize=10, color=INK2)
    ax.set_xlim(0.55, XMAX)
    ax.set_yticks(ys, [r.capitalize() if r != "all" else "All M4" for r in rows], fontsize=12.5, color=INK)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlabel("SCUM OWA vs Naive2 (lower is better)")
    ax.set_title("SCUM on M4 (100,000 series) with different seasonal periods", loc="left", fontsize=13.5,
                 pad=10)
    for y, f in zip(ys, rows):  # gain of the ACF estimator over the fixed period, where notable
        k, e = owa.loc[SETTINGS[0][0], f], owa.loc[SETTINGS[3][0], f]
        if k - e > 0.01:
            ax.annotate(f"{e:.3f} vs {k:.3f}", (e, y + offs[3]), xytext=(-8, -2), textcoords="offset points",
                        ha="right", va="top", fontsize=10, color=INK2)
    handles = [plt.Line2D([], [], marker=m, color=c, lw=0, markersize=8, label=lbl) for _, lbl, c, m in SETTINGS]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False,
              fontsize=11)
    # right: recovery of the known period
    groups = [("M4 hourly", "Hourly (24)"), ("M4 monthly", "Monthly (12)"), ("M4 quarterly", "Quarterly (4)"),
              ("M4 yearly", "Yearly (1)"), ("M4 daily", "Daily (1)")]
    est = [("aeon", "aeon calc_seasonal_period", "#eb6834"), ("acf_diff", "ACF of differences", "#1baf7a")]
    yb = np.arange(len(groups))[::-1]
    h = 0.36
    for j, (k, lbl, c) in enumerate(est):
        vals = [rec.loc[g, k] for g, _ in groups]
        pos = yb + (h / 2 if j == 0 else -h / 2)
        bx.barh(pos, vals, height=h - 0.04, color=c, label=lbl)
        for p, v in zip(pos, vals):
            bx.text(v + 0.015, p, f"{v:.0%}", va="center", ha="left", fontsize=10.5, color=INK)
    bx.set_xlim(0, 1.12)
    bx.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    bx.grid(axis="x", color=GRID, lw=0.8)
    bx.set_axisbelow(True)
    bx.set_yticks(yb, [g[1] for g in groups], fontsize=12, color=INK)
    bx.set_xlabel("Series where the estimate equals the M4 period")
    bx.set_title("How often the period is recovered", loc="left", fontsize=13.5, pad=10)
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=1, frameon=False, fontsize=11)
    fig.suptitle("The seasonal period matters: a poor estimator costs SCUM 4%, a good one costs ~1%",
                 x=0.01, ha="left", fontsize=15.5, color=INK)
    fig.text(0.01, 0.005,
             "M4 does not estimate the period: it is fixed by data type (weekly and daily = 1) and a 90% ACF test "
             "at that lag decides whether to deseasonalise.\naeon's estimator searches lags 1-24 but never returns "
             "the last lag, so hourly series get 1. ACF of differences: strongest significant peak, lags up to "
             "min(n/3, 400).\nRecovery for yearly and daily: returning 1 counts as correct, so an estimator that "
             "always says 1 scores 100%.",
             fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"scum_seasonal_period.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {args.out}/scum_seasonal_period.png/.pdf")


if __name__ == "__main__":
    main()
