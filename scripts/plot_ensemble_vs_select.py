"""Slide: combining training windows beats choosing the best window (LSSH-99).

Per whole-series statistical forecaster, one-step relative MAE on the 30 LSSH-99
test origins for: the whole series; the single best window per series chosen on
the 30 validation origins (``validation`` in lssh99_window_score); and the median
of the better half of the windows (``median_best_half``).

    python scripts/plot_ensemble_vs_select.py --out results/slides/windows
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
BLUE, ORANGE, NEUTRAL = "#2a78d6", "#eb6834", "#8f8e88"
ORDER = ["AutoETS", "AutoARIMA", "AutoCES", "AutoTAR", "DOTM", "ARIMA", "Theta", "CES"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                         "axes.edgecolor": GRIDC, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    d = pd.read_csv("results/aeon-8585c7bf/lssh99-window-all/summary.csv")
    t = d.pivot(index="forecaster", columns="method", values="all").loc[ORDER]
    fig, ax = plt.subplots(figsize=(12, 6.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRIDC, lw=0.8)
    ax.set_axisbelow(True)
    ys = np.arange(len(ORDER))[::-1]
    for y, f in zip(ys, ORDER):
        w, v, e = t.loc[f, "full"], t.loc[f, "validation"], t.loc[f, "median_best_half"]
        ax.plot([min(v, e, w), max(v, e, w)], [y, y], color=GRIDC, lw=2, zorder=1)
        ax.scatter([w], [y], s=70, color=NEUTRAL, zorder=3, edgecolor=SURFACE)
        ax.scatter([v], [y], s=80, color=ORANGE, zorder=4, edgecolor=SURFACE)
        ax.scatter([e], [y], s=80, color=BLUE, zorder=5, edgecolor=SURFACE)
        ax.text(e, y + 0.28, f"{e:.3f}", ha="center", va="bottom", fontsize=10, color=INK2)
    ax.set_yticks(ys, ORDER, fontsize=12.5, color=INK)
    ax.set_xlim(0.77, 1.04)
    ax.set_xlabel("MAE relative to naive, one step ahead (lower is better)")
    wins = int((t.median_best_half < t.validation).sum())
    handles = [plt.Line2D([], [], marker="o", lw=0, color=NEUTRAL, markersize=9, label="whole series"),
               plt.Line2D([], [], marker="o", lw=0, color=ORANGE, markersize=9,
                          label="best single window per series (chosen on validation)"),
               plt.Line2D([], [], marker="o", lw=0, color=BLUE, markersize=9,
                          label="combine windows (median of better half)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f"Combining windows beats choosing the best one: better for {wins} of {len(ORDER)} forecasters on LSSH-99",
                 x=0.01, ha="left", fontsize=14.5, color=INK)
    fig.text(0.01, 0.065, "98 series; the best window is chosen per series on 30 validation origins, then scored on the "
             "30 test origins. Labels: the combination's score.\nWindows: whole series and the last 50 ... 7,500 points. "
             "The combination re-ranks the windows on the previous 30 origins at each step; re-choosing a single window "
             "the same way is about level with it.", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"ensemble_vs_select.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {args.out}/ensemble_vs_select.png/.pdf; combination better for {wins}/{len(ORDER)}")


if __name__ == "__main__":
    main()
