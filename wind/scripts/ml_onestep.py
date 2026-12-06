"""Machine learning regressors through the difference reduction, rolling one step at test origins 30..59
(cut = n - 60 + origin), refitted at every origin, each series separately, on any of the four collections.

Reduction (as the earlier LSSH-98 and long M4 runs, m4long_ml_diff.py): difference the training series once;
each training case is a window of the last L differences and its target the next difference; the forecast is
the last observation plus the predicted difference.

Window length: the deep learners' input length (deep_onestep.py), so both model classes see the same history
per forecast:

    L = min(512, max(48, 4 m), max(8, floor(n_diff / 4)))

with m the series' seasonal period (<RESULTS>/<benchmark>-deep/periods.csv). The earlier runs used a fixed
L = 100, shorter than one cycle for 10-minute and minutely series.

Models (fixed configurations, as the earlier runs): RF (scikit-learn, 100 trees, all features per split), Ridge
(scikit-learn defaults), DrCIF (aeon, 200 trees), RotF (aeon RotationForestRegressor, defaults), FreshPRINCE
(aeon, defaults; needs tsfresh), XGBoost (xgboost defaults). All with random_state 0 and one thread.

Output: <RESULTS>/<benchmark>-ml-8585c7bf/<model>.csv, one row per (problem, origin): problem, origin, pred,
actual, naive, window, seconds, status. Resumable. Long M4 is restricted to the paper's 423 series.

    python scripts/ml_onestep.py --benchmark fevsub --models RF Ridge --n-jobs 8
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

RES = Path(os.environ.get("RESULTS", "/local/ajb2u23/Results/Forecasting"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
from paper_collections import keep  # noqa: E402

MODELS = ["RF", "Ridge", "DrCIF", "RotF", "FreshPRINCE", "XGBoost"]
_S, _P = None, None


def data(bm):
    global _S, _P
    if _S is None:
        import pandas as pd
        name = "lssh98" if bm == "lssh99" else bm
        with np.load(RES / f"{name}-series.npz") as d:
            _S = {k: d[k].astype(float) for k in d.files}
        _P = pd.read_csv(RES / f"{name}-deep" / "periods.csv").set_index("problem").period.to_dict()
    return _S, _P


def window(m: int, n_diff: int) -> int:
    """The deep learners' input length (deep_onestep.make)."""
    return int(min(512, max(48, 4 * int(m)), max(8, n_diff // 4)))


def make(model):
    """Regressor and whether it takes a 3D collection (aeon) rather than a 2D table."""
    if model == "RF":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=100, random_state=0, max_features=1.0, n_jobs=1), False
    if model == "Ridge":
        from sklearn.linear_model import Ridge
        return Ridge(), False
    if model == "DrCIF":
        from aeon.regression.interval_based import DrCIFRegressor
        return DrCIFRegressor(n_estimators=200, random_state=0, n_jobs=1), True
    if model == "RotF":
        from aeon.regression.sklearn import RotationForestRegressor
        return RotationForestRegressor(random_state=0, n_jobs=1), False
    if model == "FreshPRINCE":
        from aeon.regression.feature_based import FreshPRINCERegressor
        return FreshPRINCERegressor(random_state=0, n_jobs=1), True
    if model == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=0, n_jobs=1), False
    raise ValueError(model)


def one(task):
    warnings.filterwarnings("ignore")
    bm, model, p, o = task
    S, P = data(bm)
    y = S[p]
    cut = y.size - 60 + o
    d = np.diff(y[:cut])
    L = window(P.get(p, 1), d.size)
    t0 = time.perf_counter()
    try:
        X = np.lib.stride_tricks.sliding_window_view(d[:-1], L)
        t = d[L:]
        reg, coll = make(model)
        reg.fit(X[:, None, :] if coll else X, t)
        x = d[-L:][None]
        pred, status = float(y[cut - 1] + reg.predict(x[:, None, :] if coll else x)[0]), "ok"
        if not np.isfinite(pred):
            status = "nonfinite"
    except Exception as e:  # noqa: BLE001
        pred, status = float("nan"), f"error: {type(e).__name__}: {str(e)[:80]}"
    return [p, o, pred, float(y[cut]), float(y[cut - 1]), L, round(time.perf_counter() - t0, 3), status]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", choices=["lssh99", "m4long", "giftsub", "fevsub"], required=True)
    ap.add_argument("--models", nargs="+", choices=MODELS, required=True)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--origins", type=int, nargs=2, default=[30, 60])
    ap.add_argument("--problems", nargs="*", help="default: every series of the collection (long M4: the 423)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or RES / f"{a.benchmark}-ml-8585c7bf"
    out.mkdir(parents=True, exist_ok=True)
    S, _ = data(a.benchmark)
    probs = sorted(a.problems or [p for p in S if keep(p, a.benchmark)], key=lambda p: -S[p].size)
    for model in a.models:
        path = out / f"{model}.csv"
        done = set()
        if path.exists():
            with open(path) as f:
                done = {(r["problem"], int(r["origin"])) for r in csv.DictReader(f) if r["status"] == "ok"}
        tasks = [(a.benchmark, model, p, o) for p in probs for o in range(*a.origins) if (p, o) not in done]
        print(f"=== {a.benchmark} {model}: {len(tasks)} fits ({len(done)} done) {time.strftime('%c')}", flush=True)
        if not tasks:
            continue
        new = not path.exists()
        with open(path, "a", newline="") as f, ProcessPoolExecutor(a.n_jobs) as pool:
            w = csv.writer(f)
            if new:
                w.writerow(["problem", "origin", "pred", "actual", "naive", "window", "seconds", "status"])
            for j, fut in enumerate(as_completed([pool.submit(one, t) for t in tasks]), 1):
                w.writerow(fut.result())
                if j % 200 == 0:
                    f.flush()
                    print(f"  {model} {j}/{len(tasks)} {time.strftime('%c')}", flush=True)
        print(f"=== {a.benchmark} {model} done {time.strftime('%c')}", flush=True)


if __name__ == "__main__":
    main()
