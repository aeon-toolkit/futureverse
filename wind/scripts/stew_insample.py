"""STEW level 2 weighted by in-sample (training) error vs past one-step errors.

One-step rolling protocol, 60 origins (0-29 validation, 30-59 test), on LSSH-99
(``--benchmark lssh99``) or the 761 long M4 series (``--benchmark m4long``). Pool: the
five members whose window runs record in-sample one-step MSE (AutoARIMA, AutoCES,
AutoETS, CES, DOTM). Level 1 is WIND: per member and origin, the median of its
forecasts over every window (whole series included). Level 2 at test origin t:

- ``rolling``: CAWPE a, weights (1 / MSE)^a, MSE of the member's WIND forecasts over
  test origins 30..t-1 (STEW as on LSSH);
- ``in-sample``: CAWPE a, MSE = the member's in-sample one-step MSE at origin t,
  averaged over its windows (fits to the data before t only); ``in-sample whole``
  uses the whole-series fit's in-sample MSE alone;
- ``median``: unweighted median of the five.

WIND-SCUM (median of SCUM over the same windows) is scored for reference.

a = 1, 2, 4. Scored on origins 40..59 (30..39 warm up the rolling weights); relative
MAE (naive = last value), geometric mean; series with zero naive MAE dropped.
In-sample MSEs of deseasonalised members (AutoARIMA, CES) are on the deseasonalised
scale.

    python scripts/stew_insample.py --benchmark lssh99 --out results/aeon-8585c7bf/stew-insample/lssh99
    python scripts/stew_insample.py --benchmark m4long --out results/aeon-8585c7bf/stew-insample/m4long
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))

RES = Path("/local/ajb2u23/Results/Forecasting")
STORE = {"lssh99": RES / "lssh99-window-fitstats-8585c7bf", "m4long": RES / "m4long-window-8585c7bf"}
POOL = ["AutoARIMA", "AutoCES", "AutoETS", "CES", "DOTM"]
T0, WARM = 30, 10


def cawpe(f, mse, a):
    ok = np.isfinite(f) & np.isfinite(mse)
    if not ok.any():
        return np.nan
    w = (1 / (mse[ok] + 1e-12)) ** a
    return float(w @ f[ok] / w.sum())


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", choices=list(STORE), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    os.environ["WINDOW_BENCHMARK"] = args.benchmark
    from series_source import sub_daily  # noqa: E402

    args.out.mkdir(parents=True, exist_ok=True)
    cols = ["problem", "origin", "window", "actual", "naive", "pred", "status", "insample_mse"]
    d = pd.concat(pd.read_csv(STORE[args.benchmark] / f"{m}.csv", usecols=cols).assign(member=m)
                  for m in POOL)
    d.loc[d.status != "ok", ["pred", "insample_mse"]] = np.nan
    scum = pd.read_csv(STORE[args.benchmark] / "SCUM.csv", usecols=cols)
    scum.loc[scum.status != "ok", "pred"] = np.nan
    res = {}
    for prob, g in d.groupby("problem"):
        t = g.drop_duplicates("origin").set_index("origin").reindex(range(60))
        y, nv = t.actual.to_numpy(), t.naive.to_numpy()
        n_mae = np.abs(nv[T0 + WARM:] - y[T0 + WARM:]).mean()
        if not n_mae > 0:
            continue
        F, S, S0 = [], [], []
        for m in POOL:
            h = g[g.member == m]
            F.append(h.groupby("origin").pred.median().reindex(range(60)).to_numpy())
            S.append(h.groupby("origin").insample_mse.mean().reindex(range(60)).to_numpy())
            S0.append(h[h.window == 0].set_index("origin").insample_mse.reindex(range(60)).to_numpy())
        F, S, S0 = map(np.array, (F, S, S0))
        sc = scum[scum.problem == prob].groupby("origin").pred.median().reindex(range(60)).to_numpy()
        out = {}
        for o in range(T0 + WARM, 60):
            past = np.nanmean((F[:, T0:o] - y[T0:o]) ** 2, axis=1)
            fc = {"median": float(np.nanmedian(F[:, o])), "WIND-SCUM (reference)": float(sc[o])}
            for a in (1, 2, 4):
                fc[f"rolling a={a}"] = cawpe(F[:, o], past, a)
                fc[f"in-sample a={a}"] = cawpe(F[:, o], S[:, o], a)
                fc[f"in-sample whole a={a}"] = cawpe(F[:, o], S0[:, o], a)
            for k, v in fc.items():
                out.setdefault(k, []).append(abs(v - y[o]))
        res[prob] = {k: np.mean(v) / n_mae for k, v in out.items()}
    rel = pd.DataFrame(res).T.dropna()
    sd = rel.index.map(sub_daily).to_numpy(bool)
    gm = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
    s = pd.DataFrame({c: dict(sub_daily=gm(rel[c][sd]), daily_or_slower=gm(rel[c][~sd]), all=gm(rel[c]))
                      for c in rel}).T.sort_values("all")
    ref = rel["rolling a=4"]
    s["vs rolling a=4: better"] = [(rel[c] < ref).sum() for c in s.index]
    s["worse"] = [(rel[c] > ref).sum() for c in s.index]
    s["p"] = [np.nan if c == "rolling a=4" else wilcoxon(rel[c], ref).pvalue for c in s.index]
    s.round(6).to_csv(args.out / "summary.csv")
    rel.to_csv(args.out / "per_problem.csv")
    pd.set_option("display.width", 200)
    print(f"{args.benchmark}: {len(rel)} series ({sd.sum()} sub-daily), test origins {T0 + WARM}..59")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
