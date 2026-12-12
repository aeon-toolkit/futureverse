"""Slide figure: missing values in GIFT-Eval.

Per dataset (configurations pooled), the share of forecast instances whose history
is entirely / more than half missing, and whose test window is entirely / partly
missing. Counts from ``gifteval/oddities.py`` (``results/gifteval/oddities.csv``).

    python scripts/plot_gifteval_missing.py --oddities results/gifteval/oddities.csv --out results/slides/gifteval
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
DARK_A, LIGHT_A = "#1c5cab", "#86b6ef"   # history: all / more than half (blue ramp)
DARK_B, LIGHT_B = "#b5481f", "#f2a57f"   # test window: all / partly (orange ramp)
NAMES = {"bitbrains_rnd": "Bitbrains (rnd)", "bitbrains_fast_storage": "Bitbrains (fast storage)",
         "electricity": "Electricity", "kdd_cup_2018": "KDD Cup 2018", "car_parts": "Car parts",
         "restaurant": "Restaurant", "hierarchical_sales": "Hierarchical sales",
         "temperature_rain": "Temperature & rain"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--oddities", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    d = pd.read_csv(args.oddities)
    d["dataset"] = d.config.str.split("/").str[0]
    d["label_part_nan"] = d.label_any_nan - d.label_all_nan
    g = d.groupby("dataset")[["instances", "hist_all_nan", "hist_half_nan", "label_all_nan", "label_part_nan"]].sum()
    g = g[(g.drop(columns="instances") > 0).any(axis=1)]
    g["cfgs"] = d.groupby("dataset").size()
    sh = g[["hist_all_nan", "hist_half_nan", "label_all_nan", "label_part_nan"]].div(g.instances, axis=0) * 100
    g = g.loc[(sh.hist_all_nan + sh.hist_half_nan + sh.label_all_nan + sh.label_part_nan).sort_values().index]
    sh = sh.loc[g.index]
    tot = d[["instances", "hist_all_nan", "hist_half_nan", "label_all_nan", "label_any_nan"]].sum()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.5, 6.6), facecolor=SURFACE, sharey=True)
    ys = np.arange(len(g))
    for a, (c1, c2, k1, k2, l1, l2, title) in zip((ax, bx), [
            (DARK_A, LIGHT_A, "hist_all_nan", "hist_half_nan", "entirely missing", "more than half missing",
             "History the model sees"),
            (DARK_B, LIGHT_B, "label_all_nan", "label_part_nan", "entirely missing (scores nothing)",
             "partly missing", "Test window it is scored on")]):
        a.set_facecolor(SURFACE)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.tick_params(axis="y", length=0)
        a.grid(axis="x", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.barh(ys, sh[k1], height=0.6, color=c1, label=l1)
        a.barh(ys, sh[k2], left=sh[k1] + 0.25 * (sh[k1] > 0), height=0.6, color=c2, label=l2)
        for y, ds in zip(ys, g.index):
            n1, n2 = int(g.loc[ds, k1]), int(g.loc[ds, k2])
            if n1 + n2:
                a.text(sh.loc[ds, k1] + sh.loc[ds, k2] + 1.0, y, f"{n1:,} + {n2:,}" if n1 and n2 else f"{n1 + n2:,}",
                       va="center", fontsize=10, color=INK2)
        a.set_xlim(0, 88)
        a.set_xlabel("% of the dataset's forecast instances")
        a.set_title(title, loc="left", fontsize=13.5, pad=10)
        a.legend(loc="lower right", frameon=False, fontsize=10.5)
    ax.set_yticks(ys, [f"{NAMES.get(ds, ds)}  ({int(g.loc[ds, 'instances']):,})" for ds in g.index], fontsize=11.5,
                  color=INK)
    fig.suptitle(f"Missing values in GIFT-Eval: {int(tot.hist_all_nan):,} forecasts start from no data, "
                 f"{int(tot.label_all_nan):,} test windows score nothing", x=0.01, ha="left", fontsize=15.5, color=INK)
    fig.text(0.01, 0.005,
             f"All 97 configurations, {int(tot.instances):,} forecast instances (multivariate datasets split into univariate "
             "series, as the reference notebooks do). Bars: share of instances; labels: counts.\n"
             "Missing history is filled by each entrant's own choice (the reference notebooks use last-value imputation; "
             "an all-missing history has nothing to carry forward). Missing test values are masked (mask_invalid_label=True).\nThe six M4 configurations and the "
             "other datasets have no missing values. Source: GIFT-Eval data (Hugging Face Salesforce/GiftEval), our scan.",
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"gifteval_missing.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {args.out}/gifteval_missing.png/.pdf")


if __name__ == "__main__":
    main()
