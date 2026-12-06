"""Random forest on first differences: iterative, series-to-series and direct, M4 and LSSH-99.

The differenced counterparts of ``m4_randf_s2s.py`` and ``lssh99_randf_s2s.py``.
After the same M4 deseasonalising (multiplicative; additive for series that are
not strictly positive), the forest sees only first differences
``d_t = z_t - z_{t-1}``: lag windows of differences as inputs, future
differences as targets. A window of differences cannot see the level of the
series, so levels are rebuilt from the last observation:
``z_{n+k} = z_n + d_{n+1} + ... + d_{n+k}``, then reseasonalised.

- ``iterative_diff``: one forest predicting the next difference, fed back h times
  (aeon ``RegressionForecaster.iterative_forecast`` on ``d``);
- ``s2s_diff``: one multi-output forest predicting the next h differences;
- ``direct_diff``: one forest per step k predicting ``d_{n+k}``
  (``RegressionForecaster.direct_forecast`` on ``d``).

Forest and window rule as the level runs (``RandomForestRegressor(random_state=0)``;
100 lags where the series allows, otherwise ``_resolve_regression_window``),
applied to the difference series, and one shorter where aeon's direct fit needs it
(``window < len(d) - h - 2``) so that the three strategies share a window.

Output: ``<out>/<method>.csv`` beside the level results, same columns
(``window`` is the window of differences). Reruns skip rows already written.

    PYTHONPATH=<aeon worktree> python scripts/randf_diff.py m4 --methods iterative_diff s2s_diff \\
        --n-jobs 60 --out /local/ajb2u23/Results/Forecasting/m4-randf-s2s-8585c7bf
    ... m4 --methods direct_diff --freqs hourly yearly quarterly weekly \\
        --ids-file <out>/direct_sample.csv   # direct: hourly etc. in full, plus the sample
    ... lssh99 --out /local/ajb2u23/Results/Forecasting/lssh99-randf-s2s-8585c7bf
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

METHODS = ["iterative_diff", "s2s_diff", "direct_diff"]
M4_HORIZON = {"yearly": 6, "quarterly": 8, "monthly": 18, "weekly": 13, "daily": 14, "hourly": 48}
M4_SEASON = {"yearly": 1, "quarterly": 4, "monthly": 12, "weekly": 1, "daily": 1, "hourly": 24}


def diff_window(d: np.ndarray, h: int) -> int:
    import m_comp_experiments as mc

    max_valid = max(1, int(d.size) - int(h) - 2)
    w = 100 if max_valid >= 100 else mc._resolve_regression_window(d, h)
    return max(1, min(w, int(d.size) - int(h) - 3))


def forecast_diff(method: str, z: np.ndarray, h: int) -> tuple[np.ndarray, int]:
    from sklearn.ensemble import RandomForestRegressor

    from aeon.forecasting import RegressionForecaster

    d = np.diff(z)
    w = diff_window(d, h)
    rf = RandomForestRegressor(random_state=0)
    if method == "iterative_diff":
        pd_ = RegressionForecaster(window=w, regressor=rf).iterative_forecast(d, prediction_horizon=h)
    elif method == "direct_diff":
        pd_ = RegressionForecaster(window=w, regressor=rf).direct_forecast(d, prediction_horizon=h)
    else:
        win = np.lib.stride_tricks.sliding_window_view(d, w + h)
        pd_ = rf.fit(win[:, :w], win[:, w:]).predict(d[-w:].reshape(1, -1))[0]
    return z[-1] + np.cumsum(np.asarray(pd_, float)), w


def fit(method: str, y: np.ndarray, h: int, m: int) -> dict:
    """Deseasonalise as the level runs, forecast on differences, reseasonalise."""
    import m_comp_experiments as mc

    start = time.perf_counter()
    row = {}
    try:
        seasonal = mc._m4_seasonality_test(y, m)
        additive = bool(np.min(y) <= 0)
        z = y
        if seasonal:
            idx_in, idx_out = mc._m4_seasonal_indices(y, m, h, additive)
            z = y - idx_in if additive else y / idx_in
        p, w = forecast_diff(method, z, h)
        if seasonal:
            p = p + idx_out[:h] if additive else p * idx_out[:h]
        row.update(window=w, deseasonalised=("additive" if additive else True) if seasonal else False,
                   status="ok", pred=json.dumps(p.tolist()))
    except Exception as e:  # noqa: BLE001
        row.update(status=f"error: {type(e).__name__}: {e}"[:300], pred=None)
    row["fit_seconds"] = time.perf_counter() - start
    return row


def m4_task(task):
    method, sid, freq, y = task
    return method, dict(id=sid, frequency=freq) | fit(method, y, M4_HORIZON[freq], M4_SEASON[freq])


def lssh99_task(task):
    from aaltd_experiments import load, period_of
    from lssh99_randf_s2s import HORIZON

    method, problem, block = task
    y_all, m = load(problem), period_of(problem)
    h = HORIZON[m]
    origin = y_all.size - (block + 1) * h
    y, actual = y_all[:origin], y_all[origin:origin + h]
    return method, dict(problem=problem, block=block, period=m, horizon=h, origin=origin,
                        actual=json.dumps(actual.tolist()), naive=float(y[-1])) | fit(method, y, h, m)


def tasks_m4(args) -> list:
    from m4_score import read_tsf_train

    sample = pd.read_csv(args.ids_file) if args.ids_file else None
    tasks = []
    freqs = set(args.freqs) | (set(sample.frequency) if sample is not None else set())
    for freq in sorted(freqs):
        series = read_tsf_train(freq)
        ids = list(series) if freq in args.freqs else []
        if sample is not None:
            ids += [i for i in sample.id[sample.frequency == freq] if i not in set(ids)]
        for method in args.methods:
            done = done_keys(args.out / f"{method}.csv", ["id"])
            tasks += [(method, i, freq, series[i]) for i in ids if (i,) not in done]
    cost = {"direct_diff": None}
    return sorted(tasks, key=lambda t: -t[3].size * (M4_HORIZON[t[2]] if t[0] in cost else 1))


def tasks_lssh99(args) -> list:
    from aaltd_experiments import load, period_of, problems
    from lssh99_randf_s2s import HORIZON

    probs = problems()
    size = {p: load(p).size * HORIZON[period_of(p)] for p in probs}
    tasks = []
    for method in args.methods:
        done = done_keys(args.out / f"{method}.csv", ["problem", "block"])
        tasks += [(method, p, b) for p in probs for b in range(args.blocks) if (p, b) not in done]
    return sorted(tasks, key=lambda t: (t[0] != "direct_diff", -size[t[1]]))


def done_keys(path: Path, cols: list[str]) -> set:
    if not path.exists():
        return set()
    return set(map(tuple, pd.read_csv(path, usecols=cols).to_numpy()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("benchmark", choices=["m4", "lssh99"])
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--freqs", nargs="*", default=list(M4_HORIZON), help="M4: frequencies in full")
    ap.add_argument("--ids-file", type=Path, help="M4: extra series (id, frequency), e.g. a sample")
    ap.add_argument("--blocks", type=int, default=5, help="LSSH-99: test blocks per series")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = tasks_m4(args) if args.benchmark == "m4" else tasks_lssh99(args)
    task_fn = m4_task if args.benchmark == "m4" else lssh99_task
    print(f"{len(tasks)} fits to run", flush=True)
    buffers: dict[str, list] = {m: [] for m in args.methods}
    t0, n = time.time(), 0

    def flush():
        for m, rows in buffers.items():
            if rows:
                path = args.out / f"{m}.csv"
                pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
                rows.clear()

    with ProcessPoolExecutor(args.n_jobs) as ex:
        for fut in as_completed([ex.submit(task_fn, t) for t in tasks]):
            method, row = fut.result()
            buffers[method].append(row)
            n += 1
            if n % 500 == 0:
                flush()
                print(f"{n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    flush()
    print(f"done {n} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
