"""SCUM on M4 when the seasonal period is unknown and estimated from the series.

The stored SCUM runs use M4's nominal period (yearly 1, quarterly 4, monthly 12,
weekly 1, daily 1, hourly 24). Here the period passed to
``SCUM(season_length=...)`` is instead, per series, from the training data:

- ``none``: 1 (no seasonality modelled);
- ``aeon``: ``aeon.forecasting.utils.calc_seasonal_period`` (first local ACF peak
  above the mean ACF, lags 1..24, raw series; what AutoETS uses when no period
  is given);
- ``acf``: the lag of the largest local maximum of the ACF of the first
  differences, over lags 2..min(n // 3, 400), among peaks above the approximate
  95% band 2 / sqrt(n); 1 if there is none. Differencing removes trend, so the
  ACF shows seasonal structure; n // 3 keeps at least three seasons; 400 allows
  weekly (168) in hourly and annual (365) in daily data;
- ``acf_h``: ``period_estimators.acf_diff_h``, the refined version of ``acf``
  (Bartlett band, minimum peak 0.2, harmonic rule preferring a divisor peak at
  least 0.8 as high).

Everything else as the stored runs (``m_comp_experiments._fit_scum``).
Output: ``<out>/<estimator>.csv`` (id, frequency, period, status, pred, fit_seconds).

    PYTHONPATH=<aeon worktree> python scripts/scum_period.py --n-jobs 16 \\
        --out /local/ajb2u23/Results/Forecasting/m4-scum-period-8585c7bf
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
from randf_diff import M4_HORIZON  # noqa: E402

ESTIMATORS = ["none", "aeon", "acf", "acf_h"]


def acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = x - x.mean()
    d = np.dot(x, x)
    if d == 0:
        return np.zeros(max_lag)
    return np.array([np.dot(x[k:], x[:-k]) / d for k in range(1, max_lag + 1)])


def acf_period(y: np.ndarray, cap: int = 400) -> int:
    dx = np.diff(y)
    max_lag = min(y.size // 3, cap)
    if max_lag < 3:
        return 1
    r = acf(dx, max_lag)  # r[k - 1] is lag k
    band = 2 / np.sqrt(dx.size)
    best, best_r = 1, band
    for k in range(2, max_lag):
        if r[k - 1] > r[k - 2] and r[k - 1] >= r[k] and r[k - 1] > best_r:
            best, best_r = k, r[k - 1]
    return best


def estimate(name: str, y: np.ndarray) -> int:
    if name == "none":
        return 1
    if name == "aeon":
        from aeon.forecasting.utils._seasonality import calc_seasonal_period

        return int(calc_seasonal_period(np.asarray(y, float)))
    if name == "acf_h":
        from period_estimators import acf_diff_h

        return int(acf_diff_h(np.asarray(y, float)))
    return acf_period(y)


def task(t):
    import m_comp_experiments as mc

    name, sid, freq, y = t
    start = time.perf_counter()
    row = dict(id=sid, frequency=freq)
    try:
        m = estimate(name, y)
        r = mc._fit_scum(y, M4_HORIZON[freq], m)
        row.update(period=m, status=r.status, pred=json.dumps(np.asarray(r.forecast, float).tolist()))
    except Exception as e:  # noqa: BLE001
        row.update(status=f"error: {type(e).__name__}: {e}"[:300], pred=None)
    row["fit_seconds"] = time.perf_counter() - start
    return name, row


def main() -> None:
    from m4_score import FREQS, read_tsf_train

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--estimators", nargs="+", choices=ESTIMATORS, default=ESTIMATORS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--per-freq", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for f in FREQS:
        s = read_tsf_train(f)
        ids = list(s)[: args.per_freq] if args.per_freq else list(s)
        for e in args.estimators:
            p = args.out / f"{e}.csv"
            done = set(pd.read_csv(p, usecols=["id"]).id) if p.exists() else set()
            tasks += [(e, i, f, s[i]) for i in ids if i not in done]
    tasks.sort(key=lambda t: -t[3].size)
    print(f"{len(tasks)} fits to run", flush=True)
    rows: dict[str, list] = {}
    t0, n = time.time(), 0

    def flush():
        for e, r in rows.items():
            if r:
                p = args.out / f"{e}.csv"
                pd.DataFrame(r).to_csv(p, mode="a", header=not p.exists(), index=False)
                r.clear()

    with ProcessPoolExecutor(args.n_jobs) as ex:
        for fut in as_completed([ex.submit(task, t) for t in tasks]):
            e, r = fut.result()
            rows.setdefault(e, []).append(r)
            n += 1
            if n % 5000 == 0:
                flush()
                print(f"{n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    flush()
    print(f"done {n} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
