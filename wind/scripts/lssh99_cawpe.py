"""Ensembles over all forecasters on LSSH-99, including CAWPE-style weighting.

Uses the stored one-step forecasts of every forecaster that completed all series
and origins (aeon paper runs, aeon 8585c7bf: statistical, machine learning and
deep learning). At each test origin t (origins 10..29; 0..9 are warm-up), only
errors at earlier origins of the same series are used:

- ``mean`` / ``median``: of all forecasters (no weights);
- ``select``: the forecaster with the lowest MSE so far;
- ``top-k median``: median of the k forecasters with the lowest MSE so far;
- ``CAWPE a``: weights proportional to (1 / MSE so far) ** a, a in {1, 4}
  (Large, Lines and Bagnall's CAWPE uses accuracy ** 4 on held-out data).

Score: MAE relative to naive (last value) over origins 10..29, geometric mean over
series, also by sub-daily and daily-or-slower. Single forecasters are scored on the
same origins for comparison.

    python scripts/lssh99_cawpe.py --out results/aeon-8585c7bf/lssh99-cawpe
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from series_source import sub_daily  # noqa: E402

R = Path("/local/ajb2u23/Results/Forecasting/aaltd-8585c7bf")
WARM = 10


def load():
    frames = {}
    for p in sorted(R.glob("*/*.csv")):
        d = pd.read_csv(p, usecols=["forecaster", "problem", "origin", "actual", "pred", "status"])
        frames.setdefault(d.forecaster.iloc[0], []).append(d)
    data = {k: pd.concat(v).drop_duplicates(["problem", "origin"]) for k, v in frames.items()}
    naive = data.pop("Naive")
    keys = naive.set_index(["problem", "origin"]).sort_index().index   # chronological within each series
    preds = {}
    for k, d in data.items():
        d = d[(d.status == "ok") & d.pred.notna()].set_index(["problem", "origin"])
        if d.index.nunique() == len(keys) and keys.isin(d.index).all():
            preds[k] = d.pred.reindex(keys)
    actual = naive.set_index(["problem", "origin"]).actual.reindex(keys)
    nv = naive.set_index(["problem", "origin"]).pred.reindex(keys)
    return pd.DataFrame(preds), actual, nv


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", nargs="+", help="forecasters to ensemble (default: all complete ones)")
    ap.add_argument("--reference", nargs="+", default=[], help="forecasters scored alone but not ensembled")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    P, y, nv = load()
    pool = [c for c in P.columns if not args.pool or c in args.pool]
    refs = [c for c in args.reference if c in P.columns and c not in pool]
    P = P[pool + refs]
    names = list(P.columns)
    print(f"pool of {len(pool)}: {', '.join(pool)}; reference only: {', '.join(refs) or '-'}")
    res = {}
    for prob, g in P.groupby(level="problem"):
        F = g.to_numpy()                       # origins x forecasters
        yy = y.loc[prob].to_numpy()
        e2 = (F - yy[:, None]) ** 2
        out = {n: [] for n in names}
        for m in ["mean", "median", "select", "top-3 median", "top-5 median", "CAWPE a=1", "CAWPE a=4"]:
            out[m] = []
        for t in range(WARM, len(yy)):
            for j, n in enumerate(names):
                out[n].append(abs(F[t, j] - yy[t]))
            f = F[t, :len(pool)]
            mse = e2[:t, :len(pool)].mean(axis=0) + 1e-12
            order = np.argsort(mse)
            out["mean"].append(abs(f.mean() - yy[t]))
            out["median"].append(abs(np.median(f) - yy[t]))
            out["select"].append(abs(f[order[0]] - yy[t]))
            out["top-3 median"].append(abs(np.median(f[order[:3]]) - yy[t]))
            out["top-5 median"].append(abs(np.median(f[order[:5]]) - yy[t]))
            for a in (1, 4):
                w = (1 / mse) ** a
                w = w / w.sum()
                out[f"CAWPE a={a}"].append(abs(w @ f - yy[t]))
        n_mae = np.abs(nv.loc[prob].to_numpy()[WARM:] - yy[WARM:]).mean()
        res[prob] = {k: np.mean(v) / n_mae if n_mae > 0 else np.nan for k, v in out.items()}
    rel = pd.DataFrame(res).T
    sd = rel.index.map(sub_daily).to_numpy(bool)
    gm = lambda x: float(np.exp(np.log(x.dropna()).mean()))  # noqa: E731
    s = pd.DataFrame({c: dict(sub_daily=gm(rel[c][sd]), daily_or_slower=gm(rel[c][~sd]), all=gm(rel[c]))
                      for c in rel}).T.sort_values("all")
    s.round(4).to_csv(args.out / "summary.csv")
    rel.to_csv(args.out / "per_problem.csv")
    ens = ["mean", "median", "select", "top-3 median", "top-5 median", "CAWPE a=1", "CAWPE a=4"]
    pd.set_option("display.width", 200)
    print(f"\n== ensembles (origins {WARM}..29, {rel.notna().all(axis=1).sum()} series)\n",
          s.loc[ens].round(3).to_string())
    print("\n== best single forecasters on the same origins\n", s.drop(index=ens).head(8).round(3).to_string())


if __name__ == "__main__":
    main()
