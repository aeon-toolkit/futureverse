"""Slide figures introducing LSSH-99 and our research on it.

1. ``lssh99_collection``: the 100 series by source (99 used, since wind_farms T2 is
   constant), with seasonal period and length, coloured sub-daily versus daily or
   slower; protocol summary.
2. ``lssh99_results``: one-step relative MAE (vs naive, geometric mean) on the sub-daily
   and daily-or-slower series for selected forecasters, from the aeon paper's LSSH-99
   league (horizon ``paper/lssh99_league.md``, aeon 8585c7bf) and the window paper
   (``results/aeon-8585c7bf/lssh99-window-all/summary.csv``).

    python scripts/plot_lssh99_intro.py --composition <lssh99_composition.csv> --out results/slides/lssh99
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SUB, SLOW = "#2a78d6", "#eb6834"   # validated categorical slots 1-2
NAMES = {"australian_electricity_demand": "Australian electricity demand", "elecdemand": "Electricity demand (Victoria)",
         "electricity_hourly": "Electricity (UCI clients)", "kdd_cup_2018": "KDD Cup 2018 air quality",
         "london_smart_meters": "London smart meters", "m4_daily": "M4 daily", "m4_hourly": "M4 hourly",
         "m4_monthly": "M4 monthly", "m4_weekly": "M4 weekly", "oikolab_weather": "Oikolab weather",
         "pedestrian_counts": "Melbourne pedestrian counts", "saugeenday": "Saugeen river flow",
         "solar_10_minutes": "Solar power (10-minute)", "sunspot": "Sunspots", "traffic_hourly": "Traffic (PeMS)",
         "us_births": "US births", "weather": "Australian weather", "wind_farms_minutely": "Wind farms (minutely)"}
FREQ = {1440: "minutely", 144: "10-min", 48: "half-hourly", 24: "hourly", 7: "daily", 52: "weekly", 12: "monthly"}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def save(fig, path):
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}.png/.pdf")


def collection(comp: Path, out: Path):
    d = pd.read_csv(comp)
    g = d.groupby(["source", "period"]).agg(series=("n", "size"), lo=("n", "min"), hi=("n", "max")).reset_index()
    g["sub"] = ~g.period.isin([7, 12, 52])
    g = g.sort_values(["sub", "series"], ascending=[True, True])
    fig, (ax, tx) = plt.subplots(1, 2, figsize=(15, 7.6), facecolor=SURFACE, gridspec_kw=dict(width_ratios=[1.75, 1]))
    for a in (ax, tx):
        a.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ys = np.arange(len(g))
    for y, r in zip(ys, g.itertuples()):
        ax.barh(y, r.series, height=0.62, color=SUB if r.sub else SLOW)
        length = f"{r.lo:,}" if r.lo == r.hi else f"{r.lo:,}–{r.hi:,}"
        ax.text(r.series + 0.3, y, f"{FREQ[r.period]} (m = {r.period}),  {length} points", va="center",
                fontsize=10, color=INK2)
    ax.set_yticks(ys, [NAMES.get(s, s) for s in g.source], fontsize=11.5, color=INK)
    ax.set_xlim(0, 32)
    ax.set_xlabel("Number of series")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SUB, label="sub-daily (36 used)"),
                       plt.Rectangle((0, 0), 1, 1, color=SLOW, label="daily or slower (62 used)")],
              loc="lower right", frameon=False, fontsize=11)
    ax.set_title("100 long series from the Monash archive and M4", loc="left", fontsize=13.5, pad=10)
    tx.axis("off")
    lines = [("What", "long series, short horizon: forecast\none step ahead from a long history"),
             ("Length", "1,008 to 10,000 points (median 3,428);\nseries capped at the last 10,000"),
             ("Seasonality", "7 periods, from 7 (daily) to 1,440\n(minutely); 36 sub-daily series"),
             ("Protocol", "refit at each of the last 30 points,\nforecast 1 step ahead (3,000 fits\nper forecaster); "
                          "first 30 for\nvalidation in the window study"),
             ("Score", "MAE relative to naive (last value),\ngeometric mean; mean rank; Wilcoxon"),
             ("Contrast", "M4: median 97 points, 6–48 steps,\none origin")]
    y = 0.98
    for k, v in lines:
        tx.text(0.0, y, k, fontsize=12.5, fontweight="bold", va="top", transform=tx.transAxes)
        tx.text(0.3, y, v, fontsize=11.3, va="top", linespacing=1.25, transform=tx.transAxes)
        y -= 0.068 * (v.count("\n") + 1) + 0.045
    fig.suptitle("LSSH-99: long time series, short horizon", x=0.01, ha="left", fontsize=16, color=INK)
    fig.text(0.01, 0.0, "wind_farms T2 is constant and left out (99 series); on one more series the naive forecast is "
             "exact, so relative MAE uses 98.\nSource: Banwell & Bagnall, AALTD 2025 (LNCS, 2026); aeon-toolkit/horizon.",
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, out / "lssh99_collection")


def results(out: Path, window_summary: Path):
    w = pd.read_csv(window_summary)
    pick = lambda f, m: w[(w.forecaster == f) & (w.method == m)].iloc[0]  # noqa: E731
    rows = [  # name, sub-daily, daily or slower, group
        ("AutoETS", 0.868, 0.964, "stat"),
        ("AutoARIMA", 0.828, 0.975, "stat"),
        ("SCUM", 0.729, 0.918, "stat"),
        ("TCN (deep learning)", 0.660, 0.901, "ml"),
        ("Random forest (Δy)", 0.494, 1.039, "ml"),
        ("DrCIF (Δy)", 0.549, 0.958, "ml"),
        ("AutoETS, windowed", pick("AutoETS", "median_best_half").sub_daily,
         pick("AutoETS", "median_best_half").daily_or_slower, "win"),
        ("SCUM, windowed", pick("SCUM", "median_best_half").sub_daily,
         pick("SCUM", "median_best_half").daily_or_slower, "win"),
    ]
    col = {"stat": "#8f8e88", "ml": "#2a78d6", "win": "#1baf7a"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), facecolor=SURFACE, sharey=True)
    ys = np.arange(len(rows))[::-1]
    for ax, j, title in [(axes[0], 1, "Sub-daily series (36)"), (axes[1], 2, "Daily or slower (62)")]:
        ax.set_facecolor(SURFACE)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.axvline(1, color=INK2, lw=1)
        vals = [r[j] for r in rows]
        best = int(np.argmin(vals))
        for k, (y, r) in enumerate(zip(ys, rows)):
            ax.plot([1, r[j]], [y, y], color=GRID, lw=6, solid_capstyle="round", zorder=1)
            ax.scatter([r[j]], [y], s=110 if k == best else 75, color=col[r[3]], zorder=3, edgecolor=SURFACE,
                       linewidth=1.5)
            ax.text(r[j] - 0.012, y + 0.28, f"{r[j]:.3f}", ha="center", fontsize=10,
                    color=INK if k == best else INK2, fontweight="bold" if k == best else "normal")
        ax.set_title(title, loc="left", fontsize=13.5, pad=10)
        ax.set_xlabel("MAE relative to naive, one step ahead (lower is better)")
    axes[0].set_xlim(0.42, 1.08)
    axes[1].set_xlim(0.84, 1.06)
    axes[0].set_yticks(ys, [r[0] for r in rows], fontsize=12, color=INK)
    handles = [plt.Line2D([], [], marker="o", lw=0, color=col[k], markersize=9, label=lab)
               for k, lab in [("stat", "statistical (whole series)"), ("ml", "machine and deep learning"),
                              ("win", "statistical, windowed (ours)")]]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=11.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("On long series, regression forecasters win on sub-daily data; windowed statistics win on slower data",
                 x=0.01, ha="left", fontsize=15, color=INK)
    fig.text(0.01, 0.055, "Whole-series and ML results: aeon paper LSSH-99 league (aeon 8585c7bf, 30 one-step origins). "
             "Δy: a time series regressor on windows of 100 values predicting the next change.\nWindowed: median of the "
             "better half of forecasts fitted to the last 50 to 7,500 points and the whole series (window paper, same test origins). "
             "Numbers are from these runs, not from the AALTD chapter.", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    save(fig, out / "lssh99_results")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--composition", type=Path, required=True)
    ap.add_argument("--window-summary", type=Path, default=Path("results/aeon-8585c7bf/lssh99-window-all/summary.csv"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    collection(args.composition, args.out)
    results(args.out, args.window_summary)


if __name__ == "__main__":
    main()
