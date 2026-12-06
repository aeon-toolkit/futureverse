"""Slide figures on evaluation protocols: GIFT-Eval versus M4 and TS-Arena.

1. ``protocol_timelines``: a schematic (not to scale) of where each benchmark
   places its test origins and horizons on one series.
2. ``protocol_table``: horizon by frequency and number of test windows per
   benchmark, from the GIFT-Eval source (``src/gift_eval/data.py``: M4_PRED_LENGTH_MAP,
   PRED_LENGTH_MAP, Term multipliers 1/10/15, windows = clamp(ceil(0.1 * shortest
   series / horizon), 1, 20), M4 forced to 1 window), the M4 guidelines, our
   and TS-Arena's challenge definitions.
3. ``strategy_confound``: the same random forest on M4 with six multi-step
   strategy/representation choices (``m4-randf-s2s/owa.csv``): GIFT-Eval leaves this
   choice to each model.

    python scripts/plot_gifteval_slides.py --rf results/aeon-8585c7bf/m4-randf-s2s/owa.csv --out <dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, GRID, RULE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#d6d5d0"
HIST, TEST, CTX = "#d9d8d3", "#2a78d6", "#eb6834"


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2})


def save(fig, path: Path):
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}.png/.pdf")


def timelines(out: Path):
    n = 100  # schematic series length
    rows = [
        ("M4 (official)", "1 origin, horizon 18 (monthly)", [(82, 18)], None, None),
        ("GIFT-Eval, M4 datasets", "1 window forced; M4 horizons", [(82, 18)], None, None),
        ("GIFT-Eval, other datasets\n(short term)", "1–20 consecutive windows of 12 (monthly)\n≈ last 10%; count set by the shortest series",
         [(88, 3), (91, 3), (94, 3), (97, 3)], None, None),
        ("GIFT-Eval, medium / long term", "horizon ×10 / ×15, only some datasets", [(70, 15), (85, 15)], None, None),
        ("TS-Arena", "only the last 1,000 points as context;\n72–96 steps, live future data", [(100, 9)], None, (55, 100)),
    ]
    fig, ax = plt.subplots(figsize=(14, 6.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    ys = np.arange(len(rows))[::-1] * 1.0
    for y, (name, note, wins, roll, ctx) in zip(ys, rows):
        end = 100 if name != "TS-Arena" else 100
        ax.add_patch(plt.Rectangle((0, y - 0.18), end, 0.36, facecolor=HIST, lw=0))
        if ctx:
            ax.add_patch(plt.Rectangle((ctx[0], y - 0.18), ctx[1] - ctx[0], 0.36, facecolor=CTX, alpha=0.35, lw=0))
            ax.text(ctx[0] + 1, y + 0.27, "context (1,000 pts)", fontsize=9.5, color=INK2, va="bottom")
        if wins:
            for s, w in wins:
                ax.add_patch(plt.Rectangle((s + 0.15, y - 0.24), w - 0.3, 0.48, facecolor=TEST, lw=0))
            first = wins[0][0]
            ax.plot([first, first], [y - 0.36, y + 0.36], color=INK, lw=1.4)
        if roll:
            for k in np.linspace(roll[0], roll[1] - 1, 30):
                ax.plot([k, k], [y - 0.24, y + 0.24], color=TEST, lw=1.6)
        ax.text(-2, y, name, ha="right", va="center", fontsize=12.5, color=INK)
        ax.text(112, y, note, ha="left", va="center", fontsize=11, color=INK2)
    ax.set_xlim(-38, 150)
    ax.set_ylim(-0.8, ys[0] + 0.9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=HIST, label="history available to the model"),
               plt.Rectangle((0, 0), 1, 1, color=TEST, label="forecast / test window"),
               plt.Rectangle((0, 0), 1, 1, color=CTX, alpha=0.35, label="context window (TS-Arena)"),
               plt.Line2D([], [], color=INK, lw=1.4, label="first forecast origin")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, -0.12), ncol=4, frameon=False,
              fontsize=11)
    ax.text(-38, ys[0] + 0.85, "Where the test lies: one series, five protocols (schematic, not to scale)",
            fontsize=15.5, color=INK, va="bottom")
    save(fig, out / "protocol_timelines")


def table(out: Path):
    cols = ["Yearly", "Quarterly", "Monthly", "Weekly", "Daily", "Hourly", "Test windows", "Seasonal period"]
    rows = [
        ("M4 (official)", ["6", "8", "18", "13", "14", "48", "1", "fixed by type\n(W, D = 1)"]),
        ("GIFT-Eval, M4 data", ["6", "8", "18", "13", "14", "48", "1 (forced)", "GluonTS map\nby frequency"]),
        ("GIFT-Eval, other data\n(short / ×10 / ×15)", ["—", "—", "12", "8", "30", "48", "1–20\n(shortest series)",
                                                       "GluonTS map\nby frequency"]),
        ("TS-Arena", ["—", "—", "—", "—", "—", "72 / 96*", "daily live\nrounds", "not\nprescribed"]),
    ]
    fig, ax = plt.subplots(figsize=(14.5, 5.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    x0, cw = 3.3, 1.35
    widths = [1.0] * 6 + [1.45, 1.45]
    xs = x0 + np.r_[0, np.cumsum(widths[:-1])] * cw
    for x, w, c in zip(xs, widths, cols):
        ax.text(x + w * cw / 2, -0.55, c, ha="center", va="center", fontsize=12.5, color=INK2,
                fontweight="bold" if c == "Monthly" else "normal")
    ax.add_patch(plt.Rectangle((xs[2], -0.95), cw, len(rows) + 0.8, facecolor="#e6eef9", lw=0, zorder=0))
    for i, (name, vals) in enumerate(rows):
        y = i + 0.5
        ax.text(0, y, name, ha="left", va="center", fontsize=12.5, color=INK)
        for x, w, v in zip(xs, widths, vals):
            ax.text(x + w * cw / 2, y, v, ha="center", va="center", fontsize=12 if "\n" not in v else 10.5,
                    color=INK, fontweight="bold" if x == xs[2] and v not in ("—",) else "normal")
        ax.plot([0, xs[-1] + widths[-1] * cw], [i + 1, i + 1], color=RULE, lw=1)
    ax.plot([0, xs[-1] + widths[-1] * cw], [0, 0], color=INK2, lw=1)
    ax.set_xlim(-0.1, xs[-1] + widths[-1] * cw + 0.1)
    ax.set_ylim(len(rows) + 0.9, -1.35)
    ax.text(0, -1.3, "Horizon (steps ahead) by frequency, number of test windows and seasonal convention",
            fontsize=15.5, color=INK, va="bottom")
    ax.text(0, len(rows) + 0.15,
            "Monthly highlighted: the same kind of data is forecast 18, 12, 120 or 180 steps ahead depending on the benchmark.\n"
            "GIFT-Eval: src/gift_eval/data.py (M4_PRED_LENGTH_MAP, PRED_LENGTH_MAP; medium/long = ×10/×15 on a subset; "
            "windows = clamp(⌈0.1·min length / h⌉, 1, 20)).\n*TS-Arena: 15-minute (96) and hourly (72) challenges.",
            fontsize=10, color=INK2, va="top")
    save(fig, out / "protocol_table")


def confound(rf: Path, out: Path):
    owa = pd.read_csv(rf, index_col=0)
    choices = [("RF iterative", "Iterative, levels"), ("RF direct", "Direct, levels"),
               ("RF series-to-series", "Series-to-series, levels"), ("RF iterative (diff)", "Iterative, diffs"),
               ("RF direct (diff)", "Direct, diffs"), ("RF series-to-series (diff)", "Series-to-series, diffs")]
    freqs = ["yearly", "quarterly", "monthly", "weekly", "daily", "hourly"]
    fig, ax = plt.subplots(figsize=(13, 5.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axvline(1, color=INK2, lw=1)
    ys = np.arange(len(freqs))[::-1]
    for y, f in zip(ys, freqs):
        vals = owa.loc[[c for c, _ in choices], f]
        best, worst = vals.idxmin(), vals.idxmax()
        ax.plot([vals.min(), vals.max()], [y, y], color=GRID, lw=8, solid_capstyle="round", zorder=1)
        for c, _ in choices:
            v = vals[c]
            top = c in (best, worst)
            ax.scatter([v], [y], s=70 if top else 55, zorder=3 if top else 2,
                       color=TEST if c == best else ("#b52b2a" if c == worst else "#8f8e88"),
                       edgecolor=SURFACE, linewidth=1.2)
        ax.annotate(dict(choices)[best], (vals[best], y), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=9.5, color=TEST)
        ax.annotate(dict(choices)[worst], (vals[worst], y), xytext=(0, -16), textcoords="offset points",
                    ha="center", fontsize=9.5, color="#b52b2a")
        ax.text(1.79, y, f"×{vals.max() / vals.min():.2f}", va="center", ha="left", fontsize=12, color=INK)
    ax.text(1.79, ys[0] + 0.62, "worst / best", fontsize=10.5, color=INK2, ha="left")
    ax.set_yticks(ys, [f.capitalize() for f in freqs], fontsize=12.5, color=INK)
    ax.set_xlim(0.4, 1.95)
    ax.set_ylim(-0.7, ys[0] + 0.8)
    ax.set_xlabel("OWA vs Naive2 (lower is better)")
    ax.set_title("Same model, same data: strategy and input choice change the error by up to ×1.9",
                 loc="left", fontsize=15, pad=14)
    fig.text(0.01, -0.02, "Random forest (100 trees, up to 100 lags) on M4; six choices of strategy (iterative, direct, "
             "series-to-series) and input (levels, differences).\nGIFT-Eval only asks for h steps: each model's own "
             "strategy is part of its score. Monthly/daily on samples of 2,000/500 series.",
             fontsize=10, color=INK2)
    fig.tight_layout()
    save(fig, out / "strategy_confound")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    timelines(args.out)
    table(args.out)
    confound(args.rf, args.out)


if __name__ == "__main__":
    main()
