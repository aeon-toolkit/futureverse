"""CD diagram: SCUM, WIND-SCUM, published window methods and the naive forecast on LSSH-98.

Per-series relative MAE from results/aeon-8585c7bf/alternatives/lssh99 (avew_score.py, sl_score.py);
the naive forecast has relative MAE 1 on every series by definition.

    python paper/cd_alternatives.py --out ~/temp/cd_alternatives_scum.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from aeon.visualisation import plot_critical_difference  # noqa: E402

A = Path(__file__).parents[1] / "results/aeon-8585c7bf/alternatives/lssh99"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forecaster", default="SCUM")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", nargs="*", help="columns to keep (default: all)")
    a = ap.parse_args()
    f = a.forecaster
    av = pd.read_csv(A / "avew_per_problem.csv", index_col=0)
    av = av[av.forecaster == f]
    a15 = pd.read_csv(A / "avew15/avew_per_problem.csv", index_col=0)
    a15 = a15[a15.forecaster == f]
    d = pd.DataFrame({
        f: av["whole"], f"WIND-{f}": av["WIND-Median"], "AveW": av["AveW (= P-T pooled)"],
        "AveW (W_min=15)": a15["AveW (= P-T pooled)"],
        "P-T cross-validation": av["P-T cross-validation"], "P-T inverse MSFE": av["P-T inverse MSFE"],
    })
    sl = pd.read_csv(A / f"sl_predictions_{f}.csv")
    g = sl.groupby("problem")
    nm = g.apply(lambda x: np.abs(x.actual - x.naive).mean(), include_groups=False)
    d["Super learner (ensemble)"] = g.apply(lambda x: np.abs(x.esl - x.actual).mean(), include_groups=False) / nm
    d["Super learner (discrete)"] = g.apply(lambda x: np.abs(x.dsl - x.actual).mean(), include_groups=False) / nm
    d["Naive"] = 1.0
    if a.methods:
        d = d[a.methods]
    d = d.dropna()
    print(len(d), "series"); print(np.exp(np.log(d).mean()).sort_values().round(3).to_string())
    fig, ax = plot_critical_difference(d.to_numpy(), list(d.columns), lower_better=True, alpha=0.05)
    fig.savefig(a.out, bbox_inches="tight")
    fig.savefig(a.out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
