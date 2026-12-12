"""Does the number of windows explain WIND vs AveW? Re-scores existing fits only (LSSH-98).

Both methods pool m = wind_window_count(T) forecasts (8 to 13 here). Varying k = members used:

- WIND-short-k: the k-1 shortest grid windows plus the whole series;
- WIND-long-k: the k-1 longest grid windows (below T) plus the whole series;
- WIND-thin-k: k grid members (incl. whole) evenly spaced in grid index;
- AveW-thin-k: k of the m AveW windows evenly spaced in index (keeps 10% and the whole series);
- pooled: all WIND and AveW members together (~2m).

Each with mean and median. Relative MAE over test origins 30-59, geometric mean over series.

    python scripts/avew_count.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from avew import WIND_GRID, avew_windows, wind_window_count  # noqa: E402

RES = Path(os.path.expandvars("$RESULTS"))
OUT = Path(__file__).parents[1] / "results/aeon-8585c7bf/alternatives/lssh99/count"
EXCL = {"wind_farms_minutely_dataset_without_missing_values_T2",
        "wind_farms_minutely_dataset_without_missing_values_T5"}
COLS = ["problem", "origin", "window", "n_train", "pred", "actual", "naive", "status"]


def thin(n, k):
    return sorted(set(np.round(np.linspace(0, n - 1, k)).astype(int)))


def members(f):
    w = pd.read_csv(RES / f"lssh99-window-fitstats-8585c7bf/{f}.csv", usecols=COLS)
    a = pd.read_csv(RES / f"lssh99-alternatives-8585c7bf/avew/{f}.csv", usecols=COLS)
    w, a = w[~w.problem.isin(EXCL) & (w.origin >= 30)], a[~a.problem.isin(EXCL) & (a.origin >= 30)]
    look = {k: v for k, v in zip(zip(w.problem, w.origin, w.window), w.pred.where(w.status == "ok"))}
    alook = {k: v for k, v in zip(zip(a.problem, a.origin, a.window), a.pred.where(a.status == "ok"))}
    out = []
    for r in w[w.window == 0].itertuples():
        T = int(r.n_train)
        m = wind_window_count(T)
        wind = [look.get((r.problem, r.origin, g), np.nan) for g in WIND_GRID if g < T] + [r.pred]
        av = [alook.get((r.problem, r.origin, W), np.nan) if W < T else r.pred for W in avew_windows(T, m)]
        out.append((r.problem, r.origin, m, np.array(wind), np.array(av), r.actual, r.naive))
    return out


def variants(wind, av, m):
    g = wind[:-1]
    v = {}
    for k in range(2, 9):  # every series has m >= 8
        if k > m:
            continue
        v[f"WIND-short-{k}"] = np.append(g[:k - 1], wind[-1])
        v[f"WIND-long-{k}"] = np.append(g[len(g) - (k - 1):], wind[-1])
        v[f"WIND-thin-{k}"] = wind[thin(m, k)]
        v[f"AveW-thin-{k}"] = av[thin(m, k)]
    v["WIND"], v["AveW"], v["pooled"] = wind, av, np.concatenate([wind, av[:-1]])
    return v


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summ = []
    for f in ["AutoARIMA", "AutoETS", "SCUM"]:
        rows = []
        for p, o, m, wind, av, y, nv in members(f):
            for name, x in variants(wind, av, m).items():
                for comb, fn in (("median", np.nanmedian), ("mean", np.nanmean)):
                    rows.append((p, m, name, comb, abs(fn(x) - y), abs(nv - y)))
        d = pd.DataFrame(rows, columns=["problem", "m", "method", "comb", "ae", "nae"])
        r = d.groupby(["method", "comb", "problem"]).agg(ae=("ae", "mean"), nae=("nae", "mean"), m=("m", "max"),
                                                         n=("ae", "size"))
        r = r[r.n == 30]
        r["rel"] = r.ae / r.nae
        r = r.replace(np.inf, np.nan).dropna().reset_index()
        r.to_csv(OUT / f"per_problem_{f}.csv", index=False)
        ref = r[(r.method == "WIND") & (r.comb == "median")].set_index("problem").rel
        for (meth, comb), g in r.groupby(["method", "comb"]):
            g = g.set_index("problem").rel
            common = g.index.intersection(ref.index)
            dl = np.log(g[common] / ref[common])
            p = wilcoxon(dl).pvalue if (dl != 0).any() else 1.0
            summ.append(dict(forecaster=f, method=meth, comb=comb, n=len(g), geo=float(np.exp(np.log(g).mean())),
                             vs_wind_med_pct=100 * (np.exp(dl.mean()) - 1), better=int((dl < 0).sum()),
                             worse=int((dl > 0).sum()), p=p))
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
