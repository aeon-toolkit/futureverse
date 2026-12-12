"""Slide figure: hourly M4 random forests with a 100-lag versus a one-week (168) window.

Table: OWA vs Naive2 at both windows (shaded on the diverging scale centred on 1),
the change, series better/worse with 168, and the Wilcoxon p on per-series MASE
(bold where p < 0.05). SCUM and FFORMA's official hourly OWA as reference rows.
Values from ``randf_hourly_window_score.py`` (``summary.csv``).

    python scripts/plot_randf_hourly_window.py --summary results/aeon-8585c7bf/randf-hourly-w168/summary.csv --out <dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb  # noqa: E402

SURFACE, INK, INK2, RULE = "#fcfcfb", "#0b0b0b", "#52514e", "#d6d5d0"
CMAP = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#f19c9b", "#b52b2a"])
ROWS = [("Levels", "Iterative", "iterative"), ("Levels", "Direct", "direct"),
        ("Levels", "Series-to-series", "s2s"), ("Differences", "Iterative", "iterative_diff"),
        ("Differences", "Direct", "direct_diff"), ("Differences", "Series-to-series", "s2s_diff"),
        ("Ensemble", "Median of the 6", "median of 6")]
FFORMA_HOURLY = 0.4838  # official submission 245, hourly OWA (fforma/score_wide.py)


def lum(c):
    r, g, b = (x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in to_rgb(c))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t = pd.read_csv(args.summary, index_col=0)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    refs = [("Reference", "SCUM", t.loc["SCUM (reference)", "owa_100"]),
            ("Reference", "FFORMA (entry 245)", FFORMA_HOURLY)]
    n = len(ROWS) + len(refs)
    fig, ax = plt.subplots(figsize=(13.5, 0.6 * n + 2.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    cols = [("100 lags\n(~4 days)", 1.0), ("168 lags\n(1 week)", 1.0), ("Change", 1.0),
            ("Series better /\nworse with 168", 1.5), ("p (Wilcoxon)", 1.1)]
    x0 = 3.2
    xs = x0 + np.r_[0, np.cumsum([w for _, w in cols[:-1]])]
    norm = TwoSlopeNorm(vcenter=1.0, vmin=0.4, vmax=1.6)
    for (c, w), x in zip(cols, xs):
        ax.text(x + w / 2, -0.55, c, ha="center", va="center", fontsize=12, color=INK2)
    best = t.loc[[r[2] for r in ROWS], "owa_168"].idxmin()

    def cell(x, y, v, bold=False, outline=False):
        colour = CMAP(norm(np.clip(v, 0.4, 1.6)))
        ax.add_patch(plt.Rectangle((x + 0.04, y + 0.07), 0.92, 0.86, facecolor=colour, lw=0))
        if outline:
            ax.add_patch(plt.Rectangle((x + 0.06, y + 0.09), 0.88, 0.82, fill=False, edgecolor=INK, lw=1.8))
        ax.text(x + 0.5, y + 0.5, f"{v:.3f}", ha="center", va="center", fontsize=12.5,
                color="#ffffff" if lum(colour) < 0.3 else INK, fontweight="bold" if bold else "normal")

    last, y = None, 0.0
    for group, name, key in ROWS:
        if group != last:
            if last is not None:
                ax.plot([0, xs[-1] + cols[-1][1]], [y, y], color=RULE, lw=1)
            ax.text(0, y + 0.5, group, ha="left", va="center", fontsize=12.5, fontweight="bold")
            last = group
        ax.text(1.45, y + 0.5, name, ha="left", va="center", fontsize=12.5)
        a, b = t.loc[key, "owa_100"], t.loc[key, "owa_168"]
        cell(xs[0], y, a)
        cell(xs[1], y, b, bold=key == best, outline=key == best)
        ax.text(xs[2] + 0.5, y + 0.5, f"{100 * (b / a - 1):+.1f}%", ha="center", va="center", fontsize=12.5)
        if key in t.index and not np.isnan(t.loc[key].get("better_168", np.nan)):
            ax.text(xs[3] + cols[3][1] / 2, y + 0.5, f"{int(t.loc[key, 'better_168'])} / {int(t.loc[key, 'worse_168'])}",
                    ha="center", va="center", fontsize=12.5)
            p = t.loc[key, "p_value"]
            ax.text(xs[4] + cols[4][1] / 2, y + 0.5, "< 0.001" if p < 0.001 else f"{p:.3f}", ha="center",
                    va="center", fontsize=12.5, fontweight="bold" if p < 0.05 else "normal")
        y += 1
    y += 0.3
    ax.plot([0, xs[-1] + cols[-1][1]], [y, y], color=RULE, lw=1)
    ax.text(0, y + 1.0, "Reference", ha="left", va="center", fontsize=12.5, fontweight="bold")
    for _, name, v in refs:
        ax.text(1.45, y + 0.5, name, ha="left", va="center", fontsize=12.5)
        cell(xs[0], y, v)
        ax.text(xs[1] + 0.5, y + 0.5, "—", ha="center", va="center", fontsize=12.5, color=INK2)
        y += 1
    ax.set_xlim(-0.1, xs[-1] + cols[-1][1] + 0.1)
    ax.set_ylim(y + 0.9, -1.35)
    ax.text(0, -1.3, "Hourly M4 (414 series): random forests with a one-week window (OWA vs Naive2)",
            fontsize=15.5, va="bottom")
    ax.text(0, y + 0.15, "Change: OWA with 168 lags relative to 100. p: Wilcoxon signed-rank on per-series MASE, bold if "
            "< 0.05. Outline: best forest.\nSCUM and FFORMA have no window; their hourly OWA is shown for reference.",
            fontsize=10.5, color=INK2, va="top")
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"randf_hourly_window.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {args.out}/randf_hourly_window.png/.pdf")


if __name__ == "__main__":
    main()
