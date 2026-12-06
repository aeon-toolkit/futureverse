"""Slide figure: the Informer/LTSF datasets in the LTSF benchmark, the Monash archive and GIFT-Eval.

Top: which version of each LTSF dataset each collection holds. Bottom: the protocol
each applies. Sources: Monash homepage table (forecastingdata.org: Electricity 321
hourly, San Francisco Traffic 862 hourly, Weather 3,010 daily Australian series; no
ETT, Exchange or ILI) and Godahewa et al. 2021 section 4 (fixed origin, hourly
horizon 168); GIFT-Eval data folders and our inventory of its 97 configurations
(ett1/ett2 with 7 variables, jena_weather with 21, electricity with 370 clients at
15 minutes); LTSF protocol as in Informer (Zhou et al., 2021), Autoformer (Wu et al.,
2021) and DLinear (Zeng et al., 2023), from memory of those papers.

    python scripts/plot_ltsf_collections.py --out results/slides/ltsf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, RULE = "#fcfcfb", "#0b0b0b", "#52514e", "#d6d5d0"
YES, DIFF, NO = "#dbe8f8", "#fbe3d4", "#f0efec"   # same data / different version / absent

COLS = ["LTSF (Informer, Autoformer)", "Monash archive", "GIFT-Eval"]
DATA = [
    ("ETT (h1, h2, m1, m2)", [("7 variables, hourly / 15-min", YES), ("not included", NO),
                              ("ett1, ett2: 15-min, hourly,\ndaily, weekly (7 variables)", YES)]),
    ("Electricity (ECL)", [("321 clients, hourly", YES), ("same 321 clients, hourly\n(and weekly)", YES),
                           ("370 clients, 15-min → weekly\n(full UCI set, not ECL)", DIFF)]),
    ("Traffic", [("862 sensors, hourly (PeMS)", YES), ("same 862 sensors, hourly\n(\"San Francisco Traffic\")", YES),
                 ("not included (other traffic:\nLOOP_SEATTLE, SZ_TAXI, M_DENSE)", NO)]),
    ("Weather", [("Jena, 21 variables, 10-min", YES), ("different: 3,010 daily\nAustralian station series", DIFF),
                 ("same Jena 21 variables:\n10-min, hourly, daily", YES)]),
    ("Exchange", [("8 exchange rates, daily", YES), ("not included", NO), ("not included", NO)]),
    ("ILI", [("influenza-like illness, weekly", YES), ("not included", NO), ("not included", NO)]),
]
PROTO = [
    ("Split / test", ["70/10/20 (ETT 12/4/4 months);\nevery step of the test part", "last horizon of each series\n(fixed origin)",
                      "last ≈10%: 1–20 non-overlapping\nwindows"]),
    ("Input", ["fixed lookback, usually 96", "whole history", "whole history"]),
    ("Horizon", ["96, 192, 336, 720\n(ILI 24–60)", "hourly 168 (one week);\nweekly 8", "48, 480, 720\n(hourly and finer)"]),
    ("Variables", ["multivariate (all channels\njointly) or univariate", "univariate", "univariate in the baselines;\nmodels may forecast jointly"]),
    ("Metric", ["MSE and MAE on\nz-normalised data", "MASE (sMAPE, MAE, RMSE)", "MASE and CRPS vs\nSeasonal Naive"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    fig, ax = plt.subplots(figsize=(16, 10.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    xs, w = [0, 2.6, 6.25, 9.9], 3.55
    for x, c in zip(xs[1:], COLS):
        ax.text(x + 0.08, -0.45, c, ha="left", va="center", fontsize=14, fontweight="bold")
    ax.plot([0, 13.5], [-0.05, -0.05], color=INK2, lw=1.2)
    y = 0
    for name, cells in DATA:
        ax.text(0, y + 0.5, name, ha="left", va="center", fontsize=12.5, fontweight="bold")
        for x, (txt, col) in zip(xs[1:], cells):
            ax.add_patch(plt.Rectangle((x, y + 0.06), w, 0.88, facecolor=col, lw=0))
            ax.text(x + 0.12, y + 0.5, txt, ha="left", va="center", fontsize=11, linespacing=1.2,
                    color=INK2 if col == NO else INK)
        y += 1
    y += 0.35
    ax.text(0, y, "Protocol", ha="left", va="bottom", fontsize=13.5, fontweight="bold", color=INK2)
    ax.plot([0, 13.5], [y + 0.05, y + 0.05], color=INK2, lw=1.0)
    y += 0.1
    for name, vals in PROTO:
        ax.text(0, y + 0.5, name, ha="left", va="center", fontsize=12.5, fontweight="bold")
        for x, v in zip(xs[1:], vals):
            ax.text(x + 0.12, y + 0.5, v, ha="left", va="center", fontsize=11, linespacing=1.2)
        ax.plot([0, 13.5], [y + 1, y + 1], color=RULE, lw=0.9)
        y += 1
    lx = 0
    for col, lab in [(YES, "same data as LTSF"), (DIFF, "different version, or a different dataset with the same name"),
                     (NO, "not included")]:
        ax.add_patch(plt.Rectangle((lx, -1.22), 0.35, 0.3, facecolor=col, lw=0))
        t = ax.text(lx + 0.45, -1.07, lab, ha="left", va="center", fontsize=10.5, color=INK2)
        lx += 0.45 + 0.105 * len(lab) + 0.5
    ax.set_xlim(-0.05, 13.55)
    ax.set_ylim(y + 0.95, -1.95)
    ax.text(0, -1.9, "The Informer datasets in three collections: shared names, different data, different protocols",
            fontsize=16, va="bottom")
    ax.text(0, y + 0.2,
            "ECL and Traffic in Monash are the LTSF data scored from one origin at 168 steps; in LTSF the same data are scored "
            "at every step with a 96-point lookback.\nETT and Jena weather reach GIFT-Eval, where the baselines forecast each variable "
            "on its own from the whole history. Sources: forecastingdata.org and Godahewa et al. 2021 (§4);\nGIFT-Eval data and "
            "src/gift_eval/data.py; LTSF protocol from the Informer, Autoformer and DLinear papers.",
            fontsize=10, color=INK2, va="top")
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"ltsf_collections.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {args.out}/ltsf_collections.png/.pdf")


if __name__ == "__main__":
    main()
