"""Random forest on M4: iterative versus series-to-series (multi-output) forecasts.

Both methods use the configuration of the stored whole-series RandF runs
(``m_comp_experiments.py --deseasonalise``, aeon 8585c7bf):

- M4 deseasonalising: 90% ACF test at the M4 period (yearly, weekly and daily
  have period 1, so are never adjusted), classical multiplicative decomposition,
  forecasts multiplied back by the last season's indices;
- lag window of 100 where the series allows it (``n - h - 2 >= 100``),
  otherwise ``_resolve_regression_window``;
- ``RandomForestRegressor(random_state=0)``, default 100 trees.

Methods:

- ``iterative``: aeon ``RegressionForecaster(window, RF).iterative_forecast``,
  one forest trained one step ahead, its predictions fed back h times (what the
  stored RandF runs did: ``RegressionForecaster`` has no series-to-series mode);
- ``s2s``: one multi-output forest trained on (window, next h values) pairs,
  predicting all h steps at once from the last window. sklearn chooses splits
  on the summed squared error over the h outputs and leaves average the target
  vectors. A series needs ``n - window - h + 1`` training pairs, which the window
  rule keeps at three or more;
- ``direct``: aeon ``RegressionForecaster(window, RF).direct_forecast``, one
  forest per step k = 1..h trained k steps ahead (h times the cost; run on
  hourly only).

Output: ``<out>/<method>.csv``, one row per series (id, frequency, window,
deseasonalised, status, fit_seconds, pred as a JSON list). Reruns skip series
already written.

    PYTHONPATH=<aeon worktree> python scripts/m4_randf_s2s.py --methods s2s \\
        --n-jobs 48 --out /local/ajb2u23/Results/Forecasting/m4-randf-s2s-8585c7bf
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
from m4_score import FREQS, read_tsf_train  # noqa: E402

HORIZON = dict(zip(FREQS, [6, 8, 18, 13, 14, 48]))
# seasonal period used for deseasonalising, as m_comp_experiments.M4_FILES
SEASON = {"yearly": 1, "quarterly": 4, "monthly": 12, "weekly": 1, "daily": 1, "hourly": 24}
METHODS = ["iterative", "s2s", "direct"]


def window_for(y: np.ndarray, h: int) -> int:
    import m_comp_experiments as mc

    max_valid = max(1, int(y.size) - int(h) - 2)
    return 100 if max_valid >= 100 else mc._resolve_regression_window(y, h)


def forecast(method: str, y: np.ndarray, h: int, window: int) -> np.ndarray:
    from sklearn.ensemble import RandomForestRegressor

    if method == "iterative":
        from aeon.forecasting import RegressionForecaster

        f = RegressionForecaster(window=window, regressor=RandomForestRegressor(random_state=0))
        return np.asarray(f.iterative_forecast(y, prediction_horizon=h), float)
    if method == "direct":
        from aeon.forecasting import RegressionForecaster

        f = RegressionForecaster(window=window, regressor=RandomForestRegressor(random_state=0))
        return np.asarray(f.direct_forecast(y, prediction_horizon=h), float)
    windows = np.lib.stride_tricks.sliding_window_view(y, window + h)
    X, Y = windows[:, :window], windows[:, window:]
    rf = RandomForestRegressor(random_state=0).fit(X, Y)
    return np.asarray(rf.predict(y[-window:].reshape(1, -1))[0], float)


def run_one(task):
    import m_comp_experiments as mc

    method, sid, freq, y = task
    h, m = HORIZON[freq], SEASON[freq]
    row = dict(id=sid, frequency=freq)
    start = time.perf_counter()
    try:
        seasonal = mc._m4_seasonality_test(y, m)
        z, out_idx = y, None
        if seasonal:
            idx_in, out_idx = mc._m4_seasonal_indices(y, m, h)
            z = y / idx_in
        w = window_for(z, h)
        p = forecast(method, z, h, w)
        if seasonal:
            p = p * out_idx[:h]
        row.update(window=w, deseasonalised=seasonal, status="ok", pred=json.dumps(p.tolist()))
    except Exception as e:  # noqa: BLE001
        row.update(status=f"error: {type(e).__name__}: {e}"[:300], pred=None)
    row["fit_seconds"] = time.perf_counter() - start
    return method, row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--per-freq", type=int, default=0,
                    help="pilot: only the first k series of each frequency")
    ap.add_argument("--freqs", nargs="+", default=FREQS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tasks = []
    for freq in args.freqs:
        series = read_tsf_train(freq)
        ids = list(series)[: args.per_freq] if args.per_freq else list(series)
        for method in args.methods:
            path = args.out / f"{method}.csv"
            done = set(pd.read_csv(path, usecols=["id"]).id) if path.exists() else set()
            tasks += [(method, i, freq, series[i]) for i in ids if i not in done]
    tasks.sort(key=lambda t: -t[3].size)  # longest first, for load balance
    print(f"{len(tasks)} fits to run", flush=True)

    buffers: dict[str, list] = {m: [] for m in args.methods}
    t0, n_done = time.time(), 0

    def flush():
        for m, rows in buffers.items():
            if rows:
                path = args.out / f"{m}.csv"
                pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
                rows.clear()

    with ProcessPoolExecutor(args.n_jobs) as ex:
        for fut in as_completed([ex.submit(run_one, t) for t in tasks]):
            method, row = fut.result()
            buffers[method].append(row)
            n_done += 1
            if n_done % 2000 == 0:
                flush()
                print(f"{n_done}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    flush()
    print(f"done {n_done} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
