"""Slide figure: factors that M4 and GIFT-Eval fix implicitly, and what changing each did in our experiments.

A text table: factor | how M4 sets it | how GIFT-Eval sets it | measured effect (ours).
The measured effects come from this workspace's results:
- training history: window combination on long M4 series (SCUM one step ahead 0.561 -> 0.529; AutoETS/AutoARIMA
  full-horizon OWA 2-3%);
- horizon: M4 hourly league, step 1 vs step 48 (m4-league-horizon);
- seasonal period: SCUM with aeon's estimate vs the known period (scum-period);
- multi-step strategy and input: six random forests (m4-randf-s2s);
- model configuration: hourly forest 100 vs 168 lags (randf-hourly-w168);
- temporal leakage: FFORMA restricted vs random vs full (results/fforma/restriction-Y);
- frequency mix: M4 composition and length/horizon ratios.

    python scripts/plot_confounds.py --out results/slides/confounds
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, RULE, ACCENT = "#fcfcfb", "#0b0b0b", "#52514e", "#d6d5d0", "#1c5cab"

ROWS = [
    ("Training history",
     "whole series; median length 97,\nhalf the series < 9 horizons long",
     "whole series up to the test windows",
     "window combination, long M4 series:\nSCUM −6% (1 step); ETS/ARIMA −2–3% OWA"),
    ("Forecast horizon",
     "fixed per type (6–48 steps)",
     "own table (e.g. monthly 12, not 18);\n×10 / ×15 for some datasets",
     "hourly league, step 1 vs 48:\nDrCIF 2nd → 11th, SCUM 8th → 3rd"),
    ("Test origins",
     "1 origin",
     "1–20 windows, set by the shortest\nseries; M4 data forced to 1",
     "not measured here: one origin gives one\nforecast per series to rank on"),
    ("Seasonal period",
     "fixed by type (weekly, daily = 1)",
     "GluonTS map by frequency (for MASE);\nmodels choose their own",
     "SCUM with aeon's estimate: +3.6% OWA,\nhourly ×5.6; good estimate: weekly −15%"),
    ("Multi-step strategy\nand input",
     "model's choice",
     "model's choice (only h steps required)",
     "same random forest, six choices:\nerror varies ×1.4–1.9 by frequency"),
    ("Model configuration",
     "model's choice",
     "model's choice",
     "forest lags 100 → 168 (hourly):\n−9.6% OWA, passes FFORMA"),
    ("Temporal leakage",
     "training across series ignores\ncalendar time (dates unreliable)",
     "self-declared flag; pretraining\noverlap only for the test split",
     "FFORMA trained only on the past: 0.836 → 0.846\n(≈ SCUM); hourly +16%"),
    ("Frequency mix and\naggregation",
     "95% yearly/quarterly/monthly;\nOWA pooled over all series",
     "geometric mean over 97 configurations\n(dataset × frequency × horizon)",
     "forests beat SCUM on weekly/hourly,\nlose on the pooled score"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig, ax = plt.subplots(figsize=(16, 9.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    xs = [0, 2.35, 5.55, 9.0]
    heads = ["Factor", "M4", "GIFT-Eval", "Measured effect (ours)"]
    for x, h in zip(xs, heads):
        ax.text(x, -0.45, h, ha="left", va="center", fontsize=13.5, fontweight="bold",
                color=ACCENT if x == xs[3] else INK2)
    ax.plot([0, 13.2], [-0.05, -0.05], color=INK2, lw=1.2)
    for i, (f, m4, ge, eff) in enumerate(ROWS):
        y = i + 0.5
        ax.text(xs[0], y, f, ha="left", va="center", fontsize=12.5, fontweight="bold")
        ax.text(xs[1], y, m4, ha="left", va="center", fontsize=11.2, color=INK2, linespacing=1.25)
        ax.text(xs[2], y, ge, ha="left", va="center", fontsize=11.2, color=INK2, linespacing=1.25)
        ax.text(xs[3], y, eff, ha="left", va="center", fontsize=11.5, color=INK, linespacing=1.25)
        ax.plot([0, 13.2], [i + 1, i + 1], color=RULE, lw=0.9)
    ax.add_patch(plt.Rectangle((xs[3] - 0.12, -0.05), 13.32 - xs[3], len(ROWS) + 0.05, facecolor="#eef3fb",
                               lw=0, zorder=0))
    ax.set_xlim(-0.05, 13.3)
    ax.set_ylim(len(ROWS) + 0.95, -1.25)
    ax.text(0, -1.2, "A leaderboard score bundles at least eight choices the benchmark makes, or leaves to each model",
            fontsize=16, va="bottom")
    ax.text(0, len(ROWS) + 0.2,
            "Effects measured in this work: window combination on long M4 series; M4 hourly league by step; SCUM on M4 with estimated "
            "periods; random forests with three strategies × two inputs;\nhourly forest window 100 vs 168; FFORMA retrained "
            "with a temporal restriction and a same-size random control. GIFT-Eval settings from src/gift_eval/data.py and README.",
            fontsize=10, color=INK2, va="top")
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"confound_matrix.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {args.out}/confound_matrix.png/.pdf")


if __name__ == "__main__":
    main()
