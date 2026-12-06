"""Two slides on the training-window experiments (window paper).

1. ``windows_method``: left, the method on one series (nested training windows of
   50 ... 7,500 points plus the whole series, each fitted separately, forecasts
   combined by the median, or the median of the better half on recent one-step
   errors); right, the implied weight the combination puts on each past
   observation (``paper/make_figures.implied_weights``), log-log, against an
   exponential with the same weight on the last 1,000 points.
2. ``windows_results_lssh99`` and ``windows_results_m4long``: one-step relative
   MAE, whole series → median of the better half of windows, for the whole-series
   statistical forecasters on LSSH-99 and on long M4 series (>= 1,000 points,
   LSSH-99 protocol).

    python scripts/plot_window_slides.py --out results/slides/windows
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
from make_figures import GRID, implied_weights  # noqa: E402

SURFACE, INK, INK2, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, NEUTRAL = "#2a78d6", "#eb6834", "#1baf7a", "#8f8e88"
R = Path("results/aeon-8585c7bf")


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                         "axes.edgecolor": GRIDC, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def save(fig, path):
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}.png/.pdf")


def method(out: Path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.4), facecolor=SURFACE, gridspec_kw=dict(width_ratios=[1.15, 1]))
    for a in (ax, bx):
        a.set_facecolor(SURFACE)
    # left: schematic of nested windows on a log-length axis
    ax.axis("off")
    n = 10_000
    wins = GRID + [n]
    ys = np.arange(len(wins))[::-1]
    x0 = 0.0
    scale = lambda w: np.log10(w) / np.log10(n)  # noqa: E731
    for y, w in zip(ys, wins):
        a = 1 - scale(w)
        ax.add_patch(plt.Rectangle((x0 + a, y - 0.32), scale(w), 0.64, facecolor=BLUE if w != n else NEUTRAL,
                                   alpha=0.85, lw=0))
        ax.text(x0 + a - 0.015, y, "whole series" if w == n else f"last {w:,}", ha="right", va="center", fontsize=10.5,
                color=INK2)
    ax.add_patch(plt.Rectangle((1.0, -0.6), 0.06, len(wins) + 0.2, facecolor=ORANGE, alpha=0.9, lw=0))
    ax.text(1.03, len(wins) - 0.15, "forecast", ha="center", va="bottom", fontsize=10.5, color=INK2)
    ax.annotate("", xy=(1.22, len(wins) / 2 - 0.5), xytext=(1.08, len(wins) / 2 - 0.5),
                arrowprops=dict(arrowstyle="->", lw=1.6, color=INK2))
    ax.text(1.24, len(wins) / 2 + 1.3, "combine the 13\nforecasts:", ha="left", va="center", fontsize=11.5)
    ax.text(1.24, len(wins) / 2 - 1.6, "• median\n• median of the better\n  half on the last 30\n  one-step errors",
            ha="left", va="center", fontsize=11, color=INK2, linespacing=1.3)
    ax.text(-0.42, len(wins) + 0.55, "Fit the same forecaster to nested windows of recent history",
            fontsize=13.5, color=INK)
    ax.text(-0.42, -1.4, "Window lengths on a log scale; windows longer than the series are skipped.", fontsize=10,
            color=INK2)
    ax.set_xlim(-0.42, 1.9)
    ax.set_ylim(-1.6, len(wins) + 1.0)
    # right: experimental set-up
    bx.axis("off")
    rows = [("Data", "LSSH-99: 98 long series (1,008–10,000 points),\n36 sub-daily, 62 daily or slower\n"
                     "Long M4: 761 series with ≥ 1,000 points\n(hourly 245, daily 300 sampled, weekly 168, monthly 48)"),
            ("Forecasters", "the whole-series statistical forecasters in aeon:\nAutoETS, AutoARIMA, AutoCES, DOTM, ARIMA,\n"
                            "Theta, CES, ETS; SCUM = median of AutoETS,\nAutoCES, AutoARIMA and DOTM"),
            ("Windows", "last 50, 100, 200, 300, 500, 750, 1,000, 1,500,\n2,000, 3,000, 5,000, 7,500 points and the whole series"),
            ("Combination", "median of the window forecasts, or the median of\nthe better half by MSE on the previous 30 origins"),
            ("Protocol", "refit at each of the last 60 points, 1 step ahead:\nfirst 30 for choosing / weighting, last 30 to test"),
            ("Score", "MAE relative to naive (last value), geometric mean\nover series; Wilcoxon signed-rank, Holm-corrected")]
    y = 0.97
    for k_, v in rows:
        bx.text(0.0, y, k_, fontsize=12.5, fontweight="bold", va="top", transform=bx.transAxes)
        bx.text(0.27, y, v, fontsize=11.2, va="top", linespacing=1.3, transform=bx.transAxes)
        y -= 0.06 * (v.count("\n") + 1) + 0.05
    bx.set_title("Experimental set-up", loc="left", fontsize=13.5, pad=10)
    fig.suptitle("Training windows: fit each forecaster to recent history at several lengths, then combine", x=0.01, ha="left",
                 fontsize=16, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out / "windows_method")


def results(out: Path):
    order = ["AutoETS", "AutoARIMA", "AutoCES", "DOTM", "ARIMA", "Theta", "CES"]
    specs = [("windows_results_lssh99", R / "lssh99-window-all/summary.csv", (0.77, 1.05),
              "LSSH-99: combining training windows improves every whole-series statistical forecaster",
              "98 long series, 30 one-step test origins each (after 30 validation origins)."),
             ("windows_results_m4long", R / "m4long-window/summary.csv", (0.5, 0.78),
              "Long M4 series: combining training windows improves every whole-series statistical forecaster",
              "761 M4 series with ≥ 1,000 points, 30 one-step test origins each (after 30 validation origins).")]
    ys = np.arange(len(order))[::-1]
    for name, p, xlim, title, note in specs:
        d = pd.read_csv(p)
        d = d[d.method.isin(["full", "median_best_half"]) & d.forecaster.isin(order)]
        t = d.pivot(index="forecaster", columns="method", values="all").loc[order]
        fig, ax = plt.subplots(figsize=(12, 6.6), facecolor=SURFACE)
        ax.set_facecolor(SURFACE)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRIDC, lw=0.8)
        ax.set_axisbelow(True)
        for y, f in zip(ys, order):
            w, bh = t.loc[f, "full"], t.loc[f, "median_best_half"]
            hi = False
            ax.annotate("", xy=(bh, y), xytext=(w, y), arrowprops=dict(arrowstyle="->", lw=2.2 if hi else 1.4,
                                                                      color=AQUA if hi else NEUTRAL))
            ax.scatter([w], [y], s=70, color=NEUTRAL, zorder=3, edgecolor=SURFACE)
            ax.scatter([bh], [y], s=90 if hi else 60, color=AQUA if hi else BLUE, zorder=4, edgecolor=SURFACE)
            ax.text(bh - 0.006, y + 0.25, f"{bh:.3f}", ha="right", fontsize=10.5, color=INK if hi else INK2,
                    fontweight="bold" if hi else "normal")
            ax.text(w + 0.006, y + 0.25, f"{w:.3f}", ha="left", fontsize=10.5, color=INK2)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, len(order) - 0.3)
        ax.set_xlabel("MAE relative to naive, one step ahead (lower is better)")
        ax.set_yticks(ys, order, fontsize=12.5, color=INK)
        handles = [plt.Line2D([], [], marker="o", lw=0, color=NEUTRAL, markersize=9, label="whole series"),
                   plt.Line2D([], [], marker="o", lw=0, color=BLUE, markersize=9, label="windowed (median of better half)")]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.005))
        fig.suptitle(title, x=0.01, ha="left", fontsize=14.5, color=INK)
        fig.text(0.01, 0.065, note, fontsize=9.5, color=INK2)
        fig.tight_layout(rect=(0, 0.12, 1, 0.95))
        save(fig, out / name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    method(args.out)
    results(args.out)


if __name__ == "__main__":
    main()
