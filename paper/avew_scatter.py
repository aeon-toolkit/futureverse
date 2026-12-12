"""Scatter of per-series relative MAE, WIND against AveW (Pesaran and Pick 2011), LSSH-98 one step
ahead, same base forecaster; aeon's pairwise scatter on log axes, as the M4 SCUM figure.

    python paper/avew_scatter.py --forecaster SCUM --out ~/temp/scatter_wind_avew_scum.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from aeon.visualisation import plot_pairwise_scatter  # noqa: E402

A = Path(__file__).parents[1] / "results/aeon-8585c7bf/alternatives/lssh99/avew_per_problem.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecaster", default="SCUM")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = pd.read_csv(A, index_col=0)
    d = d[d.forecaster == a.forecaster]
    w, v = d["WIND-Median"], d["AveW (= P-T pooled)"]
    r = np.log(w / v)
    print(f"{len(d)} series; WIND better {(r < 0).sum()}, AveW better {(r > 0).sum()}")
    fig, ax = plot_pairwise_scatter(w.to_numpy(), v.to_numpy(), f"WIND-{a.forecaster}", f"AveW-{a.forecaster}",
                                    metric="relative MAE", lower_better=True)
    lo, hi = 0.8 * float(min(w.min(), v.min())), 1.25 * float(max(w.max(), v.max()))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    fig.savefig(a.out, bbox_inches="tight")
    fig.savefig(a.out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
