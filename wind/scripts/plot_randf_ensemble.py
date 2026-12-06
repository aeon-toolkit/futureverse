"""Slide figures for the random forest ensembles.

1. ``randf_ensemble_robust``: per frequency (M4, OWA vs Naive2) and per series
   group (LSSH-99, MAE relative to naive), the six single forests as grey markers
   (circle: levels, triangle: differences), the median of the six highlighted,
   and SCUM (M4) as a reference mark. Values from ``randf_ensemble.py``
   (``m4_owa.csv`` "subset" rows: the series every forest has; ``lssh99.csv``).
2. ``randf_ensemble_selection``: left, which single forest has the lowest MASE per
   series (share, stacked); right, the geometric mean per-series MASE of an oracle
   that picks the best forest per series after the fact, relative to the median
   of six (a ceiling on what per-series selection could gain).

    python scripts/plot_randf_ensemble.py --ens results/aeon-8585c7bf/randf-ensemble \\
        --runs /local/ajb2u23/Results/Forecasting/m4-randf-s2s-8585c7bf --out <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
NEUTRAL, BLUE, ORANGE = "#8f8e88", "#2a78d6", "#eb6834"
FORESTS = ["iterative", "direct", "s2s", "iterative_diff", "direct_diff", "s2s_diff"]
LABEL = {"iterative": "Iterative", "direct": "Direct", "s2s": "Series-to-series",
         "iterative_diff": "Iterative (diff)", "direct_diff": "Direct (diff)",
         "s2s_diff": "Series-to-series (diff)"}
ROWNAME = {"iterative": "RF iterative", "direct": "RF direct", "s2s": "RF series-to-series",
           "iterative_diff": "RF iterative (diff)", "direct_diff": "RF direct (diff)",
           "s2s_diff": "RF series-to-series (diff)"}
# validated categorical slots 1-6
COLOUR = dict(zip(FORESTS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
FREQS = ["yearly", "quarterly", "monthly", "weekly", "daily", "hourly"]
FLABEL = {"yearly": "Yearly", "quarterly": "Quarterly", "monthly": "Monthly*", "weekly": "Weekly",
          "daily": "Daily*", "hourly": "Hourly"}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2})


def strip(ax, rows: list[tuple[str, dict, float, float | None]], xlabel: str, title: str, ref: float):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axvline(ref, color=INK2, lw=1)
    ys = np.arange(len(rows))[::-1]
    for y, (name, single, med, scum) in zip(ys, rows):
        if not single:
            continue
        vals = list(single.values())
        ax.plot([min(vals + [med]), max(vals + [med])], [y, y], color=GRID, lw=6, solid_capstyle="round",
                zorder=1)
        for k, v in single.items():
            ax.scatter([v], [y], s=55, marker="^" if k.endswith("_diff") else "o",
                       facecolor=SURFACE if not k.endswith("_diff") else NEUTRAL,
                       edgecolor=NEUTRAL, linewidth=1.6, zorder=2)
        if scum is not None:
            ax.plot([scum, scum], [y - 0.28, y + 0.28], color=ORANGE, lw=2.5, zorder=3)
        ax.scatter([med], [y], s=150, marker="D", color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=4)
        ax.annotate(f"{med:.2f}", (med, y), xytext=(0, 11), textcoords="offset points", ha="center",
                    va="bottom", fontsize=10.5, color=INK2)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=12, color=INK)
    ax.set_ylim(-0.6, 5.6)  # same row spacing in both panels (6 rows on M4)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=13.5, color=INK, pad=10)


def robust(ens: Path, out: Path):
    m4 = pd.read_csv(ens / "m4_owa.csv", index_col=[0, 1]).loc["subset"]
    ls = pd.read_csv(ens / "lssh99.csv", index_col=0)
    rows_m4 = [(FLABEL[f], {k: m4.loc[ROWNAME[k], f] for k in FORESTS}, m4.loc["median all 6", f],
                m4.loc["SCUM", f]) for f in FREQS]
    rows_ls = [(name, {k: ls.loc[ROWNAME[k], c] for k in FORESTS}, ls.loc["median all 6", c], None)
               for name, c in [("Sub-daily (36)", "sub_daily"), ("Daily or slower (62)", "daily_or_slower"),
                               ("All (98)", "all")]]
    rows_ls = rows_ls + [("", {}, np.nan, None)] * 3  # pad to 6 rows: same spacing, top-aligned
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), facecolor=SURFACE,
                             gridspec_kw=dict(width_ratios=[1.35, 1]))
    for ax in axes:
        ax.set_facecolor(SURFACE)
    strip(axes[0], rows_m4, "OWA vs Naive2 (lower is better)", "M4 (multi-step, competition horizons)", 1.0)
    axes[0].set_xlim(0.4, 1.75)
    strip(axes[1], rows_ls, "MAE relative to naive (lower is better)", "LSSH-99 (multi-step, 5 test blocks)", 1.0)
    axes[1].set_xlim(0.3, 1.35)
    handles = [plt.Line2D([], [], marker="D", color=BLUE, lw=0, markersize=10, label="Median of the 6 forests"),
               plt.Line2D([], [], marker="o", color=NEUTRAL, markerfacecolor=SURFACE, lw=0, markersize=8,
                          label="Single forest on levels"),
               plt.Line2D([], [], marker="^", color=NEUTRAL, lw=0, markersize=8,
                          label="Single forest on differences"),
               plt.Line2D([], [], color=ORANGE, lw=2.5, label="SCUM (M4)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=11.5,
               bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("The median of six forests is a safe default: never far from the best forest",
                 x=0.01, ha="left", fontsize=15.5, color=INK)
    fig.text(0.01, 0.065, "*Monthly and daily on random samples of 2,000 and 500 series.", fontsize=10,
             color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    save(fig, out / "randf_ensemble_robust")


def per_series(runs: Path) -> pd.DataFrame:
    from m4_randf_s2s_score import new, stored
    from m4_score import read_tsf_train
    from m4_window_score import load_truth

    truth = load_truth({f: sorted(read_tsf_train(f)) for f in FREQS})
    p = {"iterative": stored("RandF", truth)} | {m: new(runs / f"{m}.csv") for m in FORESTS[1:]}
    ids = sorted(set.intersection(*(set(p[m]) for m in FORESTS)))
    rows = []
    for i in ids:
        t = truth[i]
        f = np.stack([p[m][i] for m in FORESTS])
        e = np.abs(f - t["test"]).mean(axis=1) / t["scale"]
        med = np.abs(np.median(f, axis=0) - t["test"]).mean() / t["scale"]
        rows.append(dict(id=i, freq=t["freq"], median6=med, **dict(zip(FORESTS, e))))
    return pd.DataFrame(rows).set_index("id")


def selection(m: pd.DataFrame, out: Path):
    best = m[FORESTS].idxmin(axis=1)
    share = pd.crosstab(m.freq, best, normalize="index").reindex(index=FREQS, columns=FORESTS).fillna(0)
    oracle = m[FORESTS].min(axis=1)
    gain = {f: float(np.exp(np.log(oracle[m.freq == f].clip(1e-9) / m.median6[m.freq == f].clip(1e-9)).mean()))
            for f in FREQS}
    share.round(4).to_csv(out / "best_forest_share.csv")
    pd.Series(gain).round(4).to_csv(out / "oracle_vs_median6.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.0), facecolor=SURFACE,
                                 gridspec_kw=dict(width_ratios=[2.3, 1]), sharey=True)
    ys = np.arange(len(FREQS))[::-1]
    for a in (ax, bx):
        a.set_facecolor(SURFACE)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
    left = np.zeros(len(FREQS))
    for k in FORESTS:
        w = share[k].to_numpy()
        ax.barh(ys, w - 0.004, left=left + 0.002, height=0.62, color=COLOUR[k], label=LABEL[k])
        for y, x0, wi in zip(ys, left, w):
            if wi >= 0.08:
                ax.text(x0 + wi / 2, y, f"{wi:.0%}", ha="center", va="center", fontsize=10.5, color=INK)
        left += w
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_yticks(ys, [FLABEL[f] for f in FREQS], fontsize=12, color=INK)
    ax.set_title("Which single forest is best, per series", loc="left", fontsize=13.5, pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False, fontsize=11)
    g = np.array([100 * (1 - gain[f]) for f in FREQS])
    bx.barh(ys, g, height=0.5, color=BLUE)
    for y, v in zip(ys, g):
        bx.text(v + 1, y, f"−{v:.0f}%", va="center", ha="left", fontsize=11.5, color=INK)
    bx.set_xlim(0, 50)
    bx.grid(axis="x", color=GRID, lw=0.8)
    bx.set_axisbelow(True)
    bx.set_xlabel("MASE reduction vs median of 6")
    bx.set_title("Oracle: best forest per series", loc="left", fontsize=13.5, pad=10)
    fig.suptitle("No forest dominates: choosing per series could gain far more than averaging",
                 x=0.01, ha="left", fontsize=15.5, color=INK)
    fig.text(0.01, 0.01, "M4, 50,273 series (monthly and daily sampled). Oracle uses the test data: "
             "a ceiling, not a method. Geometric mean per-series MASE.", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, out / "randf_ensemble_selection")


def save(fig, path: Path) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}.png/.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ens", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    robust(args.ens, args.out)
    selection(per_series(args.runs), args.out)


if __name__ == "__main__":
    main()
