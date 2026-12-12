"""Slide figures: random forest strategy x representation results as shaded tables.

Cells are shaded on a diverging scale centred on 1 (the benchmark: Naive2 for
M4 OWA, the naive forecast for LSSH-99 relative MAE): blue is better, red worse,
grey about equal. The best forest in each column is in bold with a dark outline.
SCUM is a reference row, not part of the "best forest" comparison.

    python scripts/plot_randf_tables.py --m4 results/aeon-8585c7bf/m4-randf-s2s/owa.csv \\
        --lssh results/aeon-8585c7bf/lssh99-randf-s2s/summary.csv --out <dir>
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
# diverging pair from the validated palette: blue (better) <-> grey midpoint <-> red (worse)
CMAP = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#f19c9b", "#b52b2a"])
ROWS = [("Levels", "Iterative", "RF iterative"), ("Levels", "Direct", "RF direct"),
        ("Levels", "Series-to-series", "RF series-to-series"),
        ("Differences", "Iterative", "RF iterative (diff)"), ("Differences", "Direct", "RF direct (diff)"),
        ("Differences", "Series-to-series", "RF series-to-series (diff)"),
        ("Reference", "SCUM (statistical)", "SCUM")]


def luminance(c) -> float:
    r, g, b = (x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in to_rgb(c))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def table(values: pd.DataFrame, columns: list[tuple[str, str]], title: str, note: str,
          vmin: float, vmax: float, out: Path, rows=ROWS, decimals: int = 2) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    nr, nc = len(rows), len(columns)
    fig, ax = plt.subplots(figsize=(1.45 * nc + 3.6, 0.62 * nr + 1.9), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(-2.75, nc)
    ax.set_ylim(nr + 0.35, -1.25)
    ax.axis("off")
    norm = TwoSlopeNorm(vcenter=1.0, vmin=vmin, vmax=vmax)
    forests = [r for r in rows if r[0] != "Reference"]
    for j, (key, label) in enumerate(columns):
        ax.text(j + 0.5, -0.45, label, ha="center", va="center", fontsize=13, color=INK2)
        col = values.loc[[r[2] for r in forests], key]
        best = col.idxmin()
        for i, (group, name, row) in enumerate(rows):
            v = values.loc[row, key]
            y = i + (0.3 if group == "Reference" else 0)
            colour = CMAP(norm(np.clip(v, vmin, vmax)))
            ax.add_patch(plt.Rectangle((j + 0.04, y + 0.06), 0.92, 0.88, facecolor=colour,
                                       edgecolor=SURFACE, lw=0))
            is_best = row == best
            if is_best:
                ax.add_patch(plt.Rectangle((j + 0.06, y + 0.08), 0.88, 0.84, fill=False,
                                           edgecolor=INK, lw=1.8))
            ink = "#ffffff" if luminance(colour) < 0.3 else INK
            ax.text(j + 0.5, y + 0.5, f"{v:.{decimals}f}", ha="center", va="center", fontsize=13,
                    color=ink, fontweight="bold" if is_best else "normal")
    last = None
    for i, (group, name, _) in enumerate(rows):
        y = i + (0.3 if group == "Reference" else 0)
        if group != last:
            ax.text(-2.7, y + 0.5, group, ha="left", va="center", fontsize=13, fontweight="bold",
                    color=INK)
            if last is not None:
                ax.plot([-2.7, nc], [y, y], color=RULE, lw=1)
            last = group
        ax.text(-1.45, y + 0.5, name, ha="left", va="center", fontsize=13, color=INK)
    ax.text(-2.7, -1.2, title, ha="left", va="bottom", fontsize=16, color=INK)
    ax.text(-2.7, nr + 0.35, note, ha="left", va="top", fontsize=10.5, color=INK2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {out}.png/.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--m4", type=Path, required=True)
    ap.add_argument("--lssh", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    m4 = pd.read_csv(args.m4, index_col=0)
    table(m4, [("yearly", "Yearly"), ("quarterly", "Quarterly"), ("monthly", "Monthly*"),
               ("weekly", "Weekly"), ("daily", "Daily*"), ("hourly", "Hourly")],
          "Random forest on M4: OWA vs Naive2 (lower is better)",
          "Blue: better than Naive2, red: worse. Bold outline: best forest per column.\n"
          "*Monthly and daily on random samples of 2,000 and 500 series (direct costs h forests per series).",
          0.45, 1.7, args.out / "randf_m4_table")
    ls = pd.read_csv(args.lssh, index_col=0)
    table(ls, [("sub_daily", "Sub-daily\n(36 series)"), ("daily_or_slower", "Daily or slower\n(62 series)"),
               ("all", "All\n(98 series)")],
          "Random forest on LSSH-99, multi-step: MAE relative to naive",
          "Blue: better than the naive forecast, red: worse. Bold outline: best per column.\n"
          "Five test blocks per series; horizon 48 sub-daily, 14 daily, 13 weekly, 18 monthly.",
          0.3, 1.7, args.out / "randf_lssh99_table", rows=[r for r in ROWS if r[0] != "Reference"])


if __name__ == "__main__":
    main()
