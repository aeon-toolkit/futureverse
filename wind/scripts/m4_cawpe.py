"""Ensembles over forecasters on M4, weighted by holdout error (CAWPE style).

Reads ``m4_window.py --windows 0`` output: for each forecaster and series, a
``split=val`` forecast (fitted to the training series without its last h points,
forecasting them: the M4 holdout, as FFORMA used) and a ``split=test`` forecast.
Per series, each forecaster's holdout MSE gives its weight; the test forecasts are
combined:

- ``mean`` / ``median``: all forecasters, unweighted;
- ``select``: the forecaster with the lowest holdout MSE;
- ``top-3 median`` / ``top-5 median``: median of the k best on the holdout;
- ``CAWPE a``: weights proportional to (1 / holdout MSE) ** a, a in {1, 4}.

A forecaster that failed on a series (either split) is left out for that series.
Scored with OWA against Naive2 by frequency and overall (M4 official scoring).

    python scripts/m4_cawpe.py --runs /local/ajb2u23/Results/Forecasting/m4-holdout-8585c7bf \\
        --out results/aeon-8585c7bf/m4-cawpe
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
from m4_score import FREQS, read_tsf_train  # noqa: E402
from m4_window_score import load_truth  # noqa: E402

ENS = ["mean", "median", "select", "top-3 median", "top-5 median", "CAWPE a=1", "CAWPE a=4"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", nargs="+", help="forecasters to ensemble (default: all complete ones)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train = {f: read_tsf_train(f) for f in FREQS}
    truth = load_truth({f: sorted(train[f]) for f in FREQS})
    val, test = {}, {}
    for p in sorted(args.runs.glob("*.csv")):
        d = pd.read_csv(p, usecols=["forecaster", "id", "split", "window", "status", "pred"])
        d = d[(d.window == 0) & (d.status == "ok") & d.pred.notna()]
        f = d.forecaster.iloc[0]
        for split, store in (("val", val), ("test", test)):
            s = d[d.split == split]
            store[f] = {i: np.asarray(json.loads(x), float) for i, x in zip(s.id, s.pred)}
    names = sorted(n for n in test if not args.pool or n in args.pool)
    print(f"{len(names)} forecasters: {', '.join(names)}")
    preds = {n: {} for n in names + ENS}
    for i, t in truth.items():
        y, h = train[t["freq"]][i], t["test"].size
        hold = y[-h:]
        ok = [n for n in names if i in val[n] and i in test[n] and np.isfinite(val[n][i]).all()
              and np.isfinite(test[n][i]).all()]
        for n in ok:
            preds[n][i] = test[n][i]
        if not ok:
            continue
        F = np.stack([test[n][i] for n in ok])
        mse = np.array([np.mean((val[n][i] - hold) ** 2) for n in ok]) + 1e-12
        order = np.argsort(mse)
        preds["mean"][i] = F.mean(axis=0)
        preds["median"][i] = np.median(F, axis=0)
        preds["select"][i] = F[order[0]]
        preds["top-3 median"][i] = np.median(F[order[:3]], axis=0)
        preds["top-5 median"][i] = np.median(F[order[:5]], axis=0)
        for a in (1, 4):
            w = (1 / mse) ** a
            preds[f"CAWPE a={a}"][i] = (w / w.sum()) @ F
    preds["Naive2"] = {i: t["naive2"] for i, t in truth.items()}
    rows = []
    for m, p in preds.items():
        for i, t in truth.items():
            if i not in p:
                continue
            e = np.abs(t["test"] - p[i])
            rows.append(dict(method=m, id=i, frequency=t["freq"],
                             smape=np.mean(200 * e / (np.abs(t["test"]) + np.abs(p[i]))), mase=e.mean() / t["scale"]))
    d = pd.DataFrame(rows)
    full = d.groupby("method").id.nunique()
    keep = full[full == len(truth)].index      # only methods with every series
    d = d[d.method.isin(keep)]
    nv = d[d.method == "Naive2"].set_index("id")
    out = {}
    for m, g in d.groupby("method"):
        g = g.set_index("id")
        r = {}
        for f in FREQS + ["all"]:
            ids = g.index if f == "all" else g.index[g.frequency == f]
            r[f] = 0.5 * (g.loc[ids].smape.mean() / nv.loc[ids].smape.mean() + g.loc[ids].mase.mean() / nv.loc[ids].mase.mean())
        out[m] = r
    tab = pd.DataFrame(out).T.sort_values("all")
    tab.round(4).to_csv(args.out / "owa.csv")
    pd.set_option("display.width", 200)
    print(f"\n(methods with forecasts for all {len(truth):,} series; dropped: {sorted(set(full.index) - set(keep))})")
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
