"""Slide figure: the three collections compared, M4, the Monash archive and GIFT-Eval.

Sources: M4 data and guidelines (our copy of the data; M4-methods repo);
Monash archive homepage https://forecastingdata.org/ and Godahewa et al. (2021,
arXiv 2105.06643, section 4 for the protocol); GIFT-Eval paper (arXiv 2410.10393),
repo src/gift_eval/data.py and README, and our inventory of its 97 configurations
(gifteval/inventory.csv).

    python scripts/plot_collections.py --out results/slides/collections
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, RULE, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#d6d5d0", "#eef3fb"

COLS = ["M4 competition", "Monash archive", "GIFT-Eval"]
ROWS = [
    ("Origin", ["Makridakis et al., 2018\nforecasting competition", "Godahewa et al., 2021\nresearch archive (NeurIPS D&B)",
                "Aksu et al., 2024 (Salesforce)\nbenchmark for foundation models"]),
    ("Contents", ["100,000 series\nyearly → hourly, 6 domains", "30 datasets (58 variations)\n4-second → yearly, 10 domains",
                  "23 datasets, 144,000 series\nsecondly → yearly, 7 domains"]),
    ("Contains M4?", ["is M4", "yes: all 100,000 series\n(also M1, M3, tourism, NN5, …)", "yes: 6 of 97 configurations\n(also several Monash datasets)"]),
    ("Horizon", ["fixed per frequency\n6, 8, 18, 13, 14, 48", "competition horizons kept; else\nmonthly 12, weekly 8, daily 30,\nhourly 168 (one week)",
                 "M4 table for M4; else monthly 12,\nweekly 8, daily 30, hourly 48;\n×10 / ×15 for some datasets"]),
    ("Test origins", ["1 (last h points)", "1 (fixed origin)", "1–20 rolling windows\n(M4 forced to 1)"]),
    ("Seasonal period", ["fixed by type\n(weekly, daily = 1)", "by frequency\n(dataset conventions)", "GluonTS map by frequency"]),
    ("Score", ["OWA: sMAPE and MASE vs Naive2,\npooled over all series", "MASE per dataset\n(mean across datasets on the site)",
               "MASE and CRPS vs Seasonal Naive,\ngeometric mean over 97 configs; ranks"]),
    ("Who is compared", ["49 submissions + 12 benchmarks\n(statistical, ML, hybrids)", "13 baselines (statistical, global,\ndeep); foundation models added later",
                         "174 entries: mostly foundation\nmodels and agents; 5 statistical"]),
    ("Leakage control", ["test data hidden\nuntil the end", "public archive: widely used\nin foundation-model pretraining",
                         "self-declared flag; supplies a\nnon-leaking pretraining set"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig, ax = plt.subplots(figsize=(16, 9.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    xs = [0, 2.3, 6.0, 9.7]
    for x, c in zip(xs[1:], COLS):
        ax.text(x, -0.45, c, ha="left", va="center", fontsize=14.5, fontweight="bold")
    ax.plot([0, 13.4], [-0.05, -0.05], color=INK2, lw=1.2)
    for i, (name, vals) in enumerate(ROWS):
        y = i + 0.5
        if name in ("Contains M4?", "Horizon", "Test origins"):
            ax.add_patch(plt.Rectangle((0, i), 13.4, 1, facecolor=BAND, lw=0, zorder=0))
        ax.text(xs[0], y, name, ha="left", va="center", fontsize=12.5, fontweight="bold")
        for x, v in zip(xs[1:], vals):
            ax.text(x, y, v, ha="left", va="center", fontsize=11.3, color=INK, linespacing=1.25)
        ax.plot([0, 13.4], [i + 1, i + 1], color=RULE, lw=0.9)
    ax.set_xlim(-0.05, 13.45)
    ax.set_ylim(len(ROWS) + 0.95, -1.25)
    ax.text(0, -1.2, "Three collections, three protocols — and all three contain M4", fontsize=16.5, va="bottom")
    ax.text(0, len(ROWS) + 0.2,
            "Shaded: the same data meet different protocols. M4 keeps its own horizons and one origin in all three, but a non-competition "
            "hourly dataset is\nforecast 168 steps from one origin in the Monash archive and 48, 480 or 720 steps over up to 20 windows in "
            "GIFT-Eval.\nSources: M4 guidelines and M4-methods repo; forecastingdata.org and Godahewa et al. 2021 (§4); GIFT-Eval paper, "
            "src/gift_eval/data.py and README.",
            fontsize=10, color=INK2, va="top")
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"collections.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {args.out}/collections.png/.pdf")


if __name__ == "__main__":
    main()
