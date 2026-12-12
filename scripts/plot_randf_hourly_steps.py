"""Slide figure: M4 hourly error by forecast step for the random forest strategies.

Two panels sharing the y-axis: the forest on levels (left) and on first
differences (right). Colour is the strategy (iterative, direct, series-to-series),
the same in both panels; SCUM is a grey dashed reference in both. Data:
``hourly_by_step.csv`` from ``m4_randf_s2s_score.py`` (mean MASE-scaled absolute
error over the 414 hourly series at each step).

    python scripts/plot_randf_hourly_steps.py \\
        --data results/aeon-8585c7bf/m4-randf-s2s/hourly_by_step.csv --out <dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
STRATEGY = {"iterative": ("Iterative", "#2a78d6"), "direct": ("Direct", "#eb6834"),
            "s2s": ("Series-to-series", "#1baf7a")}  # validated categorical slots 1-3
COLUMN = {"iterative": "RF iterative", "direct": "RF direct", "s2s": "RF series-to-series"}
REFERENCE = "#8f8e88"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    d = pd.read_csv(args.data, index_col="step")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, facecolor=SURFACE)
    ymax = max(d[[c for c in d if c.endswith(" mase")]].max()) * 1.05
    for ax, (suffix, title) in zip(axes, [("", "Forest on levels"), (" (diff)", "Forest on differences")]):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.plot(d.index, d["SCUM mase"], color=REFERENCE, lw=1.6, ls=(0, (4, 3)), label="SCUM")
        ends = []
        for key, (name, colour) in STRATEGY.items():
            y = d[f"{COLUMN[key]}{suffix} mase"]
            ax.plot(d.index, y, color=colour, lw=2, solid_capstyle="round", label=name)
            ends.append([y.iloc[-1], name])
        ends.append([d["SCUM mase"].iloc[-1], "SCUM"])
        # direct labels at the right end, nudged apart so they do not overlap
        ends.sort()
        gap = ymax * 0.045
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for y, name in ends:
            ax.text(49.2, y, name, va="center", ha="left", fontsize=11, color=INK2)
        ax.set_title(title, loc="left", fontsize=14, color=INK, pad=10)
        ax.set_xlim(1, 48)
        ax.set_xticks([1, 12, 24, 36, 48])
        ax.set_xlabel("Forecast step (hours ahead)")
        ax.set_ylim(0, ymax)
    axes[0].set_ylabel("Mean scaled absolute error")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [1, 2, 3, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
               ncol=4, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Random forest on M4 hourly (414 series): error by step", x=0.06, ha="left",
                 fontsize=15, color=INK)
    fig.tight_layout(rect=(0, 0.06, 0.93, 0.97))
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"randf_hourly_by_step.{ext}", dpi=200, facecolor=SURFACE)
    print(f"wrote {args.out}/randf_hourly_by_step.png and .pdf")


if __name__ == "__main__":
    main()
