"""Random forest window-size study: iterative on levels and series-to-series on differences.

The two strongest forests of ``m4_randf_s2s.py`` / ``randf_diff.py``, refitted with
a fixed lag window ``w`` from ``--windows`` instead of the default rule (100 lags
where possible). The window is capped so that at least three training pairs
remain (levels: ``n - h - 2``; differences: ``len(d) - h - 3``), so on short
series large windows coincide. Deseasonalising, forest and everything else as
in those runs.

Default grid 12, 24, 48, 168, 336 (100 is the existing run): for hourly data half
a day, a day, two days, a week, two weeks; for monthly data one, two and four
years and beyond.

Series: M4 yearly, quarterly, weekly and hourly in full plus the monthly and daily
samples used for direct (``--ids-file``), or every LSSH-99 series and test block.
Output: ``<out>/w<window>/<method>.csv`` with the columns of the original runs.

    PYTHONPATH=<aeon worktree> python scripts/randf_windows.py m4 \\
        --ids-file /local/ajb2u23/Results/Forecasting/m4-randf-s2s-8585c7bf/direct_sample.csv \\
        --n-jobs 60 --out /local/ajb2u23/Results/Forecasting/m4-randf-windows-8585c7bf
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
from randf_diff import M4_HORIZON, M4_SEASON  # noqa: E402

METHODS = ["iterative", "s2s_diff"]
WINDOWS = [12, 24, 48, 168, 336]
FULL_FREQS = ["yearly", "quarterly", "weekly", "hourly"]


def forecast(method: str, z: np.ndarray, h: int, window: int) -> tuple[np.ndarray, int]:
    from sklearn.ensemble import RandomForestRegressor

    rf = RandomForestRegressor(random_state=0)
    if method == "iterative":
        from aeon.forecasting import RegressionForecaster

        w = max(1, min(window, z.size - h - 2))
        p = RegressionForecaster(window=w, regressor=rf).iterative_forecast(z, prediction_horizon=h)
        return np.asarray(p, float), w
    d = np.diff(z)
    w = max(1, min(window, d.size - h - 3))
    win = np.lib.stride_tricks.sliding_window_view(d, w + h)
    pd_ = rf.fit(win[:, :w], win[:, w:]).predict(d[-w:].reshape(1, -1))[0]
    return z[-1] + np.cumsum(pd_), w


def fit(method, y, h, m, window) -> dict:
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
        p, w = forecast(method, z, h, window)
        if seasonal:
            p = p + idx_out[:h] if additive else p * idx_out[:h]
        row.update(window=w, deseasonalised=("additive" if additive else True) if seasonal else False,
                   status="ok", pred=json.dumps(p.tolist()))
    except Exception as e:  # noqa: BLE001
        row.update(status=f"error: {type(e).__name__}: {e}"[:300], pred=None)
    row["fit_seconds"] = time.perf_counter() - start
    return row


def m4_task(task):
    method, window, sid, freq, y = task
    return method, window, dict(id=sid, frequency=freq) | fit(method, y, M4_HORIZON[freq],
                                                              M4_SEASON[freq], window)


def lssh99_task(task):
    from aaltd_experiments import load, period_of
    from lssh99_randf_s2s import HORIZON

    method, window, problem, block = task
    y_all, m = load(problem), period_of(problem)
    h = HORIZON[m]
    origin = y_all.size - (block + 1) * h
    y, actual = y_all[:origin], y_all[origin:origin + h]
    return method, window, dict(problem=problem, block=block, period=m, horizon=h, origin=origin,
                                actual=json.dumps(actual.tolist()), naive=float(y[-1])) \
        | fit(method, y, h, m, window)


def done(path: Path, cols) -> set:
    return set(map(tuple, pd.read_csv(path, usecols=cols).to_numpy())) if path.exists() else set()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("benchmark", choices=["m4", "lssh99"])
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--windows", nargs="+", type=int, default=WINDOWS)
    ap.add_argument("--ids-file", type=Path, help="M4: sampled monthly/daily series")
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    tasks = []
    if args.benchmark == "m4":
        from m4_score import read_tsf_train

        sample = pd.read_csv(args.ids_file) if args.ids_file else pd.DataFrame(columns=["id", "frequency"])
        series = []
        for f in FULL_FREQS + sorted(set(sample.frequency)):
            s = read_tsf_train(f)
            ids = list(s) if f in FULL_FREQS else list(sample.id[sample.frequency == f])
            series += [(i, f, s[i]) for i in ids]
        for w in args.windows:
            for m in args.methods:
                seen = done(args.out / f"w{w}" / f"{m}.csv", ["id"])
                tasks += [(m, w, i, f, y) for i, f, y in series if (i,) not in seen]
        tasks.sort(key=lambda t: -t[4].size * min(t[1], t[4].size))
        task_fn = m4_task
    else:
        from aaltd_experiments import load, problems

        probs = problems()
        size = {p: load(p).size for p in probs}
        for w in args.windows:
            for m in args.methods:
                seen = done(args.out / f"w{w}" / f"{m}.csv", ["problem", "block"])
                tasks += [(m, w, p, b) for p in probs for b in range(args.blocks) if (p, b) not in seen]
        tasks.sort(key=lambda t: -size[t[2]] * t[1])
        task_fn = lssh99_task
    print(f"{len(tasks)} fits to run", flush=True)
    buffers: dict = {}
    t0, n = time.time(), 0

    def flush():
        for (m, w), rows in buffers.items():
            if rows:
                path = args.out / f"w{w}" / f"{m}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
                rows.clear()

    with ProcessPoolExecutor(args.n_jobs) as ex:
        for fut in as_completed([ex.submit(task_fn, t) for t in tasks]):
            m, w, row = fut.result()
            buffers.setdefault((m, w), []).append(row)
            n += 1
            if n % 1000 == 0:
                flush()
                print(f"{n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    flush()
    print(f"done {n} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
