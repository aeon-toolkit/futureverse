"""All six random forests on M4 hourly with a fixed lag window (default one week, 168).

Iterative, direct and series-to-series, on levels and on first differences, as
``m4_randf_s2s.py`` and ``randf_diff.py`` but with window ``--window`` for every
series (all hourly series have at least 700 points, so no cap binds). Same M4
deseasonalising (period 24) and ``RandomForestRegressor(random_state=0)``.

Output: ``<out>/<method>.csv`` with the columns of the original runs.

    PYTHONPATH=<aeon worktree> python scripts/randf_hourly_window.py --window 168 \\
        --n-jobs 16 --out /local/ajb2u23/Results/Forecasting/m4-randf-hourly-w168-8585c7bf
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMBA_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))

METHODS = ["iterative", "direct", "s2s", "iterative_diff", "direct_diff", "s2s_diff"]
H, M = 48, 24
COST = {"direct": H, "direct_diff": H}


def forecast(method: str, z: np.ndarray, w: int) -> np.ndarray:
    from sklearn.ensemble import RandomForestRegressor

    from aeon.forecasting import RegressionForecaster

    rf = RandomForestRegressor(random_state=0)
    diff = method.endswith("_diff")
    x = np.diff(z) if diff else z
    base = method.removesuffix("_diff")
    if base == "iterative":
        p = RegressionForecaster(window=w, regressor=rf).iterative_forecast(x, prediction_horizon=H)
    elif base == "direct":
        p = RegressionForecaster(window=w, regressor=rf).direct_forecast(x, prediction_horizon=H)
    else:
        win = np.lib.stride_tricks.sliding_window_view(x, w + H)
        p = rf.fit(win[:, :w], win[:, w:]).predict(x[-w:].reshape(1, -1))[0]
    p = np.asarray(p, float)
    return z[-1] + np.cumsum(p) if diff else p


def task(t):
    import m_comp_experiments as mc

    method, sid, y, w = t
    start = time.perf_counter()
    row = dict(id=sid, frequency="hourly", window=w)
    try:
        seasonal = mc._m4_seasonality_test(y, M)
        z = y
        if seasonal:
            idx_in, idx_out = mc._m4_seasonal_indices(y, M, H)
            z = y / idx_in
        p = forecast(method, z, w)
        if seasonal:
            p = p * idx_out[:H]
        row.update(deseasonalised=seasonal, status="ok", pred=json.dumps(p.tolist()))
    except Exception as e:  # noqa: BLE001
        row.update(status=f"error: {type(e).__name__}: {e}"[:300], pred=None)
    row["fit_seconds"] = time.perf_counter() - start
    return method, row


def main() -> None:
    from m4_score import read_tsf_train

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--window", type=int, default=168)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    series = read_tsf_train("hourly")
    tasks = []
    for m in args.methods:
        p = args.out / f"{m}.csv"
        done = set(pd.read_csv(p, usecols=["id"]).id) if p.exists() else set()
        tasks += [(m, i, y, args.window) for i, y in series.items() if i not in done]
    tasks.sort(key=lambda t: -COST.get(t[0], 1) * t[2].size)
    print(f"{len(tasks)} fits to run", flush=True)
    rows: dict[str, list] = {}
    t0, n = time.time(), 0

    def flush():
        for m, r in rows.items():
            if r:
                p = args.out / f"{m}.csv"
                pd.DataFrame(r).to_csv(p, mode="a", header=not p.exists(), index=False)
                r.clear()

    with ProcessPoolExecutor(args.n_jobs) as ex:
        for fut in as_completed([ex.submit(task, t) for t in tasks]):
            m, r = fut.result()
            rows.setdefault(m, []).append(r)
            n += 1
            if n % 100 == 0:
                flush()
                print(f"{n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    flush()
    print(f"done {n} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
