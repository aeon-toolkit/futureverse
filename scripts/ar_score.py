"""Score the OLS AR(p) window methods (``ar_methods.py``) on the 30 test origins.

Relative MAE per series (test MAE / naive MAE), geometric mean, median, average rank over the
methods, better/worse against WIND-AR, Wilcoxon signed-rank p against WIND-AR, Holm-corrected.

    python scripts/ar_score.py --benchmark lssh99
"""
from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

RES = Path(os.path.expandvars("$RESULTS"))
HERE = Path(__file__).parents[1]
EXCL = {"wind_farms_minutely_dataset_without_missing_values_T2",
        "wind_farms_minutely_dataset_without_missing_values_T5"}
METHODS = {"whole": "AR, whole series", "wind": "WIND-AR (median)", "wind_mean": "mean over the WIND grid",
           "avew": "AveW", "pt_cv30": "P-T cross-validation (30 origins)", "pt_w30": "P-T inverse MSFE (30 origins)",
           "pt_cv": "P-T cross-validation (published)", "pt_w": "P-T inverse MSFE (published)",
           "ijr": "Inoue-Jin-Rossi", "cm_opt": "Clark-McCracken optimal combination",
           "cm_shrink": "Clark-McCracken shrinkage", "gkp_ewma": "GKP exponential weights",
           "gkp_rolling": "GKP rolling window"}


def gmean(x):
    return float(np.exp(np.log(np.asarray(x, float)).mean()))


def holm(p):
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["lssh99", "sim", "m4long"], default="lssh99")
    a = ap.parse_args()
    d = pd.read_csv(RES / f"{a.benchmark}-alternatives-8585c7bf/ar/AR.csv")
    d = d[(d.origin >= 30) & ~d.problem.isin(EXCL)]
    g = d.groupby("problem")
    nm = g.apply(lambda x: np.abs(x.actual - x.naive).mean())
    tab = pd.DataFrame({lab: g.apply(lambda x, c=c: np.abs(x[c] - x.actual).mean()) / nm
                        for c, lab in METHODS.items()})[nm > 0].dropna()
    ranks = pd.DataFrame(rankdata(tab.to_numpy(), axis=1), index=tab.index, columns=tab.columns)
    ref = METHODS["wind"]
    others = [c for c in tab.columns if c != ref]
    padj = dict(zip(others, holm([wilcoxon(np.log(tab[c] / tab[ref])).pvalue for c in others])))
    rows = []
    for c in tab.columns:
        r = dict(method=c, n=len(tab), geo=gmean(tab[c]), median=float(tab[c].median()), avg_rank=float(ranks[c].mean()))
        if c != ref:
            dl = np.log(tab[c] / tab[ref])
            r.update(better=int((dl < 0).sum()), worse=int((dl > 0).sum()),
                     pct_vs_wind=100 * (gmean(tab[c]) / gmean(tab[ref]) - 1), p_holm=padj[c])
        rows.append(r)
    s = pd.DataFrame(rows)
    s["ijr_break_rate"] = float((d.ijr_supf > d.ijr_crit).mean())
    o = HERE / "results/aeon-8585c7bf/alternatives" / a.benchmark
    o.mkdir(parents=True, exist_ok=True)
    s.to_csv(o / "ar_summary.csv", index=False)
    tab.to_csv(o / "ar_per_problem.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
