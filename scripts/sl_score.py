"""Score the super learner (Petersen et al., 2026) from the library fits (``sl_window.py``).

At each test origin (the last 30), with ``inner`` = round(0.05 * (n - 30)) preceding origins as the
inner loop (each candidate's one-step forecasts there, from data before each inner point only):

- eSL: weights on the simplex (0 <= w_k <= 1, sum 1) minimising the squared error of the weighted
  forecast over the inner points (the standard super learner; their supplement's eq. as printed
  minimises sum_k w_k MSPE_k, which is linear in w and would put all weight on one candidate);
- dSL: the candidate with the lowest inner MSPE;
- average: the mean of all candidates.

Candidates: the 21 windows of 5%..25% of T0 = n - 30, and the whole series. Reported with the
whole series and WIND-Median from the window runs.

    python scripts/sl_score.py --benchmark lssh99
"""
from __future__ import annotations

import os
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from sl_window import sl_design  # noqa: E402

RES = Path(os.path.expandvars("$RESULTS"))
HERE = Path(__file__).parents[1]
EXCL = {"wind_farms_minutely_dataset_without_missing_values_T2",
        "wind_farms_minutely_dataset_without_missing_values_T5"}
REF = {"lssh99": "lssh99-window-all", "sim": "sim-window", "m4long": "m4long-window",
       "giftsub": "giftsub-window", "fevsub": "fevsub-window"}


def simplex_ls(F: np.ndarray, y: np.ndarray) -> np.ndarray:
    """argmin_w ||y - F w||^2 subject to w >= 0, sum w = 1 (F: points x candidates)."""
    K = F.shape[1]
    sc = np.std(y) or 1.0
    Fs, ys = F / sc, y / sc
    G, b = Fs.T @ Fs, Fs.T @ ys
    res = minimize(lambda w: w @ G @ w - 2 * b @ w, np.full(K, 1 / K), jac=lambda w: 2 * (G @ w - b),
                   bounds=[(0, 1)] * K, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   method="SLSQP", options={"maxiter": 200, "ftol": 1e-10})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def gmean(x):
    return float(np.exp(np.log(np.asarray(x, float)).mean()))


def holm(p):
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def score_forecaster(f: str, bench: str) -> pd.DataFrame:
    d = pd.read_csv(RES / f"{bench}-alternatives-8585c7bf/superlearner/{f}.csv",
                    usecols=["problem", "origin", "window", "pred", "actual", "naive", "status"])
    d = d[~d.problem.isin(EXCL)]
    out = []
    for p, g in d.groupby("problem"):
        n0 = g.origin.max() + 1
        P = g.pivot_table(index="origin", columns="window", values="pred")
        A = g.groupby("origin").actual.first()
        N = g.groupby("origin").naive.first()
        inner = n0 - 30
        for o in range(n0 - 30, n0):
            Fi = P.loc[o - inner:o - 1]
            ok = Fi.notna().all() & P.loc[o].notna()
            Fi, fo = Fi.loc[:, ok], P.loc[o, ok]
            yi = A.loc[o - inner:o - 1].to_numpy()
            mspe = ((Fi.to_numpy() - yi[:, None]) ** 2).mean(axis=0)
            w = simplex_ls(Fi.to_numpy(), yi)
            out.append((p, o, float(fo.to_numpy() @ w), float(fo.iloc[int(np.argmin(mspe))]),
                        float(fo.mean()), A[o], N[o]))
    return pd.DataFrame(out, columns=["problem", "origin", "esl", "dsl", "avg", "actual", "naive"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=list(REF), default="lssh99")
    ap.add_argument("--forecasters", nargs="+", default=["AutoARIMA", "AutoETS", "SCUM"])
    a = ap.parse_args()
    ref = pd.read_csv(HERE / "results/aeon-8585c7bf" / REF[a.benchmark] / "per_problem.csv")
    o_dir = HERE / "results/aeon-8585c7bf/alternatives" / a.benchmark
    o_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in a.forecasters:
        if not (RES / f"{a.benchmark}-alternatives-8585c7bf/superlearner/{f}.csv").exists():
            continue
        s = score_forecaster(f, a.benchmark)
        s.to_csv(o_dir / f"sl_predictions_{f}.csv", index=False)
        g = s.groupby("problem")
        nm = g.apply(lambda x: np.abs(x.actual - x.naive).mean())
        r = ref[ref.forecaster == f].set_index("problem")
        tab = pd.DataFrame({"whole": r["full"], "WIND-Median": r["median"]})
        for c, lab in [("esl", "ensemble super learner"), ("dsl", "discrete super learner"), ("avg", "average of library")]:
            tab[lab] = g.apply(lambda x, c=c: np.abs(x[c] - x.actual).mean()) / nm
        tab = tab[~tab.index.isin(EXCL)].replace(np.inf, np.nan).dropna()
        others = [c for c in tab.columns if c != "WIND-Median"]
        padj = dict(zip(others, holm([wilcoxon(np.log(tab[c] / tab["WIND-Median"])).pvalue for c in others])))
        for c in tab.columns:
            row = dict(forecaster=f, method=c, n=len(tab), geo=gmean(tab[c]), median=float(tab[c].median()))
            if c != "WIND-Median":
                dl = np.log(tab[c] / tab["WIND-Median"])
                row.update(better=int((dl < 0).sum()), worse=int((dl > 0).sum()),
                           pct_vs_wind=100 * (gmean(tab[c]) / gmean(tab["WIND-Median"]) - 1), p_holm=padj[c])
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(o_dir / "sl_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
