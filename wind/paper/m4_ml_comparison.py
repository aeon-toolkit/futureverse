"""M4 multi-step: WIND statistical forecasters against the ForecastingResults M4 runs.

Reads ``~/Results/ForecastingResults/results_m4/<method>/Predictions/m4_<freq>_dataset_T<k>/testResample0.csv``
(tsml-eval format: three header lines, then actual,prediction per horizon step; T<k> is the
M4 id <prefix><k>) for the 5,070 series with at least 500 training points, and scores
sMAPE, MASE and OWA against Naive2 as M4 does; WIND rows from ``wind_m4.py`` per-series files.

    python paper/m4_ml_comparison.py --out results/aeon-8585c7bf/wind
"""
from __future__ import annotations

import os
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "equivalence"), str(HERE)]
from wind_m4 import truth, score  # noqa: E402
FR = Path(os.environ.get("FORECASTING_RESULTS", Path.home() / "Results/ForecastingResults")) / "results_m4"
FREQ = {"Y": "yearly", "Q": "quarterly", "M": "monthly", "W": "weekly", "D": "daily", "H": "hourly"}
T = None


def init():
    global T
    T = truth()


def one(args):
    method, ids = args
    rows = []
    for i in ids:
        f = FR / method / "Predictions" / f"m4_{FREQ[i[0]]}_dataset_T{i[1:]}" / "testResample0.csv"
        try:
            a = np.loadtxt(f, delimiter=",", skiprows=3, ndmin=2)
        except Exception:  # noqa: BLE001
            continue
        t = T[i]
        if not np.allclose(a[:, 0], t["test"]):
            rows.append(dict(method=method, id=i, mismatch=True))
            continue
        s, q = score(a[:, 1], t)
        ns = score(t["naive2"], t)
        rows.append(dict(method=method, id=i, freq=t["freq"], smape=s, mase=q, n_smape=ns[0], n_mase=ns[1], mismatch=False))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=24)
    args = ap.parse_args()
    ids = pd.read_csv(HERE.parent / "results/aeon-8585c7bf/wind/m4_per_series_AutoETS.csv").id.tolist()
    methods = sorted(os.listdir(FR))
    with ProcessPoolExecutor(args.n_jobs, initializer=init) as ex:
        res = [r for rr in ex.map(one, [(m, ids) for m in methods]) for r in rr]
    d = pd.DataFrame(res)
    print("mismatched test values:", int(d.mismatch.sum()))
    d = d[~d.mismatch]
    for f in ["SCUM", "AutoARIMA", "AutoETS", "AutoTAR", "SETAR"]:
        w = pd.read_csv(args.out / f"m4_per_series_{f}.csv")
        for k, lab in [("whole", f"{f} (whole series)"), ("wind", f"WIND {f}")]:
            d = pd.concat([d, pd.DataFrame(dict(method=lab, id=w.id, freq=w.freq, smape=w[k + "_smape"], mase=w[k + "_mase"],
                                                n_smape=w.n_smape, n_mase=w.n_mase))])
    owa = lambda x: 0.5 * (x.smape.mean() / x.n_smape.mean() + x.mase.mean() / x.n_mase.mean())  # noqa: E731
    rows = []
    for m, x in d.groupby("method"):
        r = dict(method=m, series=len(x), owa=owa(x), owa_nonhourly=owa(x[x.freq != "hourly"]),
                 owa_nondaily=owa(x[x.freq != "daily"]))
        r.update({fr: owa(x[x.freq == fr]) for fr in ["monthly", "weekly", "daily", "hourly"]})
        rows.append(r)
    d.to_csv(args.out / "m4_ml_per_series.csv.gz", index=False)
    t = pd.DataFrame(rows).sort_values("owa_nondaily")
    t.to_csv(args.out / "m4_ml_comparison.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
