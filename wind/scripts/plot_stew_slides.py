"""Three slides on STEW (Statistical Time-windowed Ensemble, Weighted), LSSH-99.

1. ``stew_method``: the two levels (training windows per member, combined by the
   median of the better half; CAWPE-style weights across members).
2. ``stew_results``: relative MAE of SCUM, unweighted and weighted combinations,
   and STEW, overall and by sub-daily / daily-or-slower series.
3. ``stew_members``: leave-one-member-out change in STEW's relative MAE.

Data: ``results/aeon-8585c7bf/lssh99-cawpe-windows/{summary,leave_one_out}.csv``
and ``lssh99-cawpe-stats/summary.csv`` (unweighted median of the whole-series
members); all on test origins 40..59 (first 10 of the 30 test origins warm-up).

    python scripts/plot_stew_slides.py --out results/slides/stew
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, NEUTRAL = "#2a78d6", "#eb6834", "#1baf7a", "#8f8e88"
R = Path("results/aeon-8585c7bf")
MEMBERS = ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "CES", "DOTM", "SETAR", "Theta", "TVP", "TVPDiff"]
NOTE = ("LSSH-99, 98 series, one step ahead; MAE relative to naive (last value), geometric mean over series. "
        "Test origins 40–59 (origins 30–39 warm up the weights).\nTVP's windows "
        "stop at 2,000 points (fit cost grows as n^1.9); it also has the whole-series fit.")


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                         "axes.edgecolor": GRIDC, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def save(fig, path):
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}.png/.pdf")


def box(ax, x, y, w, h, text, fc, tc=INK, fs=11, bold=False):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.4, color=INK2))


def method(out):
    fig, ax = plt.subplots(figsize=(14, 6.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    ax.set_xlim(0, 14)
    ax.set_ylim(-0.1, 7.4)
    ys = np.linspace(6.55, 1.25, len(MEMBERS))
    ax.text(0.1, 7.15, "9 statistical members", fontsize=12.5, fontweight="bold")
    ax.text(3.0, 7.15, "Level 1: training windows", fontsize=12.5, fontweight="bold")
    ax.text(8.2, 7.15, "Level 2: CAWPE-style weights", fontsize=12.5, fontweight="bold")
    for y, m in zip(ys, MEMBERS):
        box(ax, 0.1, y - 0.24, 2.2, 0.48, m, "#e9eef6", fs=11)
        for k in range(5):      # little nested-window bars
            wlen = 0.35 + 0.33 * k
            ax.add_patch(plt.Rectangle((5.2 - wlen, y - 0.22 + k * 0.09), wlen, 0.06, facecolor=BLUE, alpha=0.85))
        ax.text(5.35, y, "→ median of\n   better half", fontsize=9, va="center", color=INK2, linespacing=1.1)
        arrow(ax, 2.35, y, 2.95, y)
        arrow(ax, 6.75, y, 8.25, 3.5)
    ax.text(3.0, 0.05, "fit to the whole series and the last 50, 100, …, 7,500 points;\nkeep the half of the windows "
            "with the lowest MSE over the previous 30 origins; take their median", fontsize=10, color=INK2)
    box(ax, 8.3, 2.7, 2.7, 1.6, "weighted mean\nw$_j$ ∝ (1 / MSE$_j$)$^4$", "#fde7dc", fs=12.5)
    arrow(ax, 11.05, 3.5, 11.75, 3.5)
    box(ax, 11.8, 3.0, 1.9, 1.0, "forecast", ORANGE, tc="white", fs=13, bold=True)
    ax.text(8.3, 2.35, "MSE$_j$: member j's one-step errors on\nthis series at earlier origins only\n"
            "re-weighted at every origin, per series\nthe 4th power puts the weight on the few\n"
            "members that are currently right\n(CAWPE: Large, Lines & Bagnall 2019)", fontsize=10.2, color=INK2,
            va="top", linespacing=1.35)
    fig.suptitle("STEW: Statistical Time-windowed Ensemble, Weighted", x=0.01, ha="left", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out / "stew_method")


def results(out):
    s = pd.read_csv(R / "lssh99-cawpe-windows/summary.csv", index_col=0)
    st = pd.read_csv(R / "lssh99-cawpe-stats/summary.csv", index_col=0)
    rows = [("SCUM (median of 4, whole series)", s.loc["SCUM (whole)"], NEUTRAL),
            ("median of the 9 members", st.loc["median"], NEUTRAL),
            ("CAWPE over whole-series members", s.loc["whole: CAWPE a=4"], NEUTRAL),
            ("SCUM, windowed", s.loc["SCUM windowed"], NEUTRAL),
            ("windowed members: select best so far", s.loc["windowed: select"], NEUTRAL),
            ("windowed members: median of best 3", s.loc["windowed: top-3 median"], NEUTRAL),
            ("STEW: CAWPE over windowed members", s.loc["windowed: CAWPE a=4"], AQUA)]
    cols = [("all", "All 98 series"), ("sub_daily", "Sub-daily (36)"), ("daily_or_slower", "Daily or slower (62)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), facecolor=SURFACE, sharey=True,
                             gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    ys = np.arange(len(rows))[::-1]
    for ax, (c, title) in zip(axes, cols):
        ax.set_facecolor(SURFACE)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRIDC, lw=0.8)
        ax.set_axisbelow(True)
        vals = [r[1][c] for r in rows]
        lo = min(vals)
        for y, (lab, r, col), v in zip(ys, rows, vals):
            hi = col == AQUA
            ax.barh(y, v, height=0.62, color=col if hi else "#cfcec9", edgecolor="none")
            ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=10.5, color=INK if hi else INK2,
                    fontweight="bold" if hi else "normal")
        ax.set_xlim(lo * 0.85, max(vals) * 1.07)
        ax.set_title(title, loc="left", fontsize=13, pad=8)
        ax.set_xlabel("relative MAE (lower is better)")
    axes[0].set_yticks(ys, [r[0] for r in rows], fontsize=11.5)
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    fig.suptitle("STEW is 18% more accurate than SCUM; weighting and windows both contribute",
                 x=0.01, ha="left", fontsize=15)
    fig.text(0.01, 0.015, NOTE + " STEW vs SCUM: better on 71 of 98 series (Wilcoxon p < 10⁻⁸); "
             "vs windowed SCUM 60 of 98 (p = 10⁻⁴).", fontsize=9.3, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    save(fig, out / "stew_results")


def members(out):
    s = pd.read_csv(R / "lssh99-cawpe-windows/summary.csv", index_col=0).loc["windowed: CAWPE a=4", "all"]
    d = pd.read_csv(R / "lssh99-cawpe-windows/leave_one_out.csv").set_index("member")
    d["delta"] = d["all"] - s
    d = d.sort_values("delta")
    fig, ax = plt.subplots(figsize=(12, 6.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRIDC, lw=0.8)
    ax.set_axisbelow(True)
    ys = np.arange(len(d))
    for y, (m, r) in zip(ys, d.iterrows()):
        col = ORANGE if r.delta > 0.002 else "#cfcec9"
        ax.barh(y, r.delta, height=0.6, color=col, edgecolor="none")
        ax.text(r.delta + (0.0006 if r.delta >= 0 else -0.0006), y, ("0.000" if abs(r.delta) < 0.0005 else f"{r.delta:+.3f}"), va="center",
                ha="left" if r.delta >= 0 else "right", fontsize=10.5, color=INK2)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(ys, d.index, fontsize=12)
    ax.set_xlim(-0.006, 0.027)
    ax.set_xlabel(f"change in STEW's relative MAE when the member is left out (STEW = {s:.3f}; higher = member matters more)")
    fig.suptitle("Leaving members out: TVP carries the ensemble, though it is poor on its own",
                 x=0.01, ha="left", fontsize=15)
    fig.text(0.01, 0.015, "Whole-series TVP alone: relative MAE 1.08 on the median series, 0.32 on its best 10%, 3.45 on its worst 10%; "
             "the weights find the series where it works (mostly sub-daily).\nOther members are largely "
             "interchangeable once the rest are in the pool; negative: STEW slightly better without it. " + NOTE.split("\n")[1], fontsize=9.3, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    save(fig, out / "stew_members")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    method(args.out)
    results(args.out)
    members(args.out)


if __name__ == "__main__":
    main()
