"""Machine learning regressors on the long M4 series (the 761 of the one-step collection), rolling one step
at test origins 30..59 (cut = n - 60 + origin, as the window runs), refitted at every origin.

Same reduction as the LSSH-98 benchmark runs (results_refit d-* / DDrCIF): difference the series once,
training cases are windows of the last 100 differences, the target is the next difference; the forecast is
the last observation plus the predicted difference.

Appends one row per (problem, origin) to <out>/<model>.csv and skips rows already written (resumable).

    python scripts/m4long_ml_diff.py --models RF Ridge DrCIF --n-jobs 56 --out $RESULTS/m4long-ml-diff-8585c7bf
"""
from __future__ import annotations
import os
import argparse, csv, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

SERIES = Path(os.environ.get("M4LONG_SERIES", os.path.expandvars("$RESULTS/m4long-series.npz")))
W = 100
_D = None


def make(model):
    if model == "RF":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=100, random_state=0, max_features=1.0, n_jobs=1), False
    if model == "Ridge":
        from sklearn.linear_model import Ridge
        return Ridge(), False
    if model == "DrCIF":
        from aeon.regression.interval_based import DrCIFRegressor
        return DrCIFRegressor(n_estimators=200, random_state=0, n_jobs=1), True
    raise ValueError(model)


def one(task):
    global _D
    model, p, o = task
    if _D is None:
        _D = dict(np.load(SERIES))
    y = _D[p]
    cut = y.size - 60 + o
    d = np.diff(y[:cut])
    X = np.lib.stride_tricks.sliding_window_view(d[:-1], W)
    t = d[W:]
    reg, coll = make(model)
    t0 = time.perf_counter()
    reg.fit(X[:, None, :] if coll else X, t)
    x = d[-W:][None]
    pred = float(y[cut - 1] + reg.predict(x[:, None, :] if coll else x)[0])
    return model, p, o - 30, pred, float(y[cut]), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n-jobs", type=int, default=56)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    probs = sorted(np.load(SERIES).files)
    for model in a.models:
        path = a.out / f"{model}.csv"
        done = set()
        if path.exists():
            with open(path) as fh:
                done = {(r["problem"], int(r["origin"])) for r in csv.DictReader(fh)}
        else:
            with open(path, "w", newline="") as fh:
                csv.writer(fh).writerow(["problem", "origin", "pred", "actual", "fit_seconds"])
        tasks = [(model, p, o) for p in probs for o in range(30, 60) if (p, o - 30) not in done]
        print(f"=== {model}: {len(tasks)} fits to run ({len(done)} done) {time.ctime()}", flush=True)
        with ProcessPoolExecutor(a.n_jobs) as ex, open(path, "a", newline="") as fh:
            w = csv.writer(fh)
            for k, fut in enumerate(as_completed([ex.submit(one, t) for t in tasks]), 1):
                m, p, o, pred, act, sec = fut.result()
                w.writerow([p, o, pred, act, sec])
                if k % 1000 == 0:
                    fh.flush()
                    print(f"  {model} {k}/{len(tasks)} {time.ctime()}", flush=True)
        print(f"=== {model} done {time.ctime()}", flush=True)


if __name__ == "__main__":
    main()
