"""Score the faithful Pesaran-Timmermann runs (``pt_window.py``): cross-validation (eq. 21) and
inverse-MSFE weights (eq. 23) with fixed start dates and omega~ = 25% of the history.

At a test cut ``c`` (one of the last 30), the MSFE of start date ``s`` is the mean squared error of
the forecasts of y[t] from y[s:t] for t = c - omega~, ..., c - 1 (recursive pseudo out-of-sample,
eq. 19); the forecast for y[c] is from y[s:c]. Reported against the whole series, WIND-Median
and the 30-origin variants (``avew_score.py``).

    python scripts/pt_score.py --benchmark lssh99
"""
from __future__ import annotations

import os
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = Path(os.path.expandvars("$RESULTS"))
HERE = Path(__file__).parents[1]
EXCL = {"wind_farms_minutely_dataset_without_missing_values_T2",
        "wind_farms_minutely_dataset_without_missing_values_T5"}


def gmean(x):
    return float(np.exp(np.log(np.asarray(x, float)).mean()))


def holm(p):
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def score(f: str, bench: str) -> pd.DataFrame:
    base = RES / f"{bench}-alternatives-8585c7bf/pt"
    design = json.loads((base / "design.json").read_text())
    d = pd.read_csv(base / f"{f}.csv", usecols=["problem", "origin", "window", "n_train", "pred", "actual", "naive", "status"])
    d = d[~d.problem.isin(EXCL)]
    d["cut"] = np.where(d.window == 0, d.n_train, d.n_train)  # history length at the cut
    rows = []
    for p, g in d.groupby("problem"):
        ds = design[p]
        n0 = ds["n_origins"]
        n = ds["T0"] + 30
        g = g.assign(cut=n - n0 + g.origin)
        g = g.assign(start=np.where(g.window == 0, 0, g.cut - g.window))
        P = g.pivot_table(index="cut", columns="start", values="pred")
        A = g.groupby("cut").actual.first()
        N = g.groupby("cut").naive.first()
        E = P.sub(A, axis=0) ** 2
        omt = ds["omega_t"]
        for c in range(n - 30, n):
            msfe = E.loc[c - omt:c - 1].mean()
            f_c = P.loc[c]
            best = msfe.idxmin()
            iw = 1 / msfe
            rows.append((p, c, f_c[best], float((iw * f_c).sum() / iw.sum()), A[c], N[c]))
    return pd.DataFrame(rows, columns=["problem", "cut", "cv", "w", "actual", "naive"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="lssh99")
    ap.add_argument("--forecasters", nargs="+", default=["AutoARIMA", "AutoETS", "SCUM"])
    a = ap.parse_args()
    ref = pd.read_csv(HERE / f"results/aeon-8585c7bf/alternatives/{a.benchmark}/avew_per_problem.csv", index_col=0)
    out = []
    for f in a.forecasters:
        if not (RES / f"{a.benchmark}-alternatives-8585c7bf/pt/{f}.csv").exists():
            continue
        s = score(f, a.benchmark)
        g = s.groupby("problem")
        nm = g.apply(lambda x: np.abs(x.actual - x.naive).mean())
        tab = ref[ref.forecaster == f].drop(columns="forecaster")
        tab["P-T cross-validation (published)"] = g.apply(lambda x: np.abs(x.cv - x.actual).mean()) / nm
        tab["P-T inverse MSFE (published)"] = g.apply(lambda x: np.abs(x.w - x.actual).mean()) / nm
        tab = tab.dropna()
        others = [c for c in tab.columns if c != "WIND-Median"]
        padj = dict(zip(others, holm([wilcoxon(np.log(tab[c] / tab["WIND-Median"])).pvalue for c in others])))
        for c in tab.columns:
            r = dict(forecaster=f, method=c, n=len(tab), geo=gmean(tab[c]), median=float(tab[c].median()))
            if c != "WIND-Median":
                dl = np.log(tab[c] / tab["WIND-Median"])
                r.update(better=int((dl < 0).sum()), worse=int((dl > 0).sum()),
                         pct_vs_wind=100 * (gmean(tab[c]) / gmean(tab["WIND-Median"]) - 1), p_holm=padj[c])
            out.append(r)
    res = pd.DataFrame(out)
    o = HERE / f"results/aeon-8585c7bf/alternatives/{a.benchmark}"
    res.to_csv(o / "pt_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
