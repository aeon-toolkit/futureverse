"""SCUM and WIND-SCUM on MSTL-deseasonalised series (multiple seasonal periods), LSSH-99.

At each of the last 60 origins, with history y[:T]:

1. Seasonal periods fixed by sampling frequency in advance (not chosen per series):
   period 24 -> (24, 168); 48 -> (48, 336); 7 -> (7, 365); 144 -> (144, 1008);
   1440 -> (1440, 10080); 96 -> (96, 672); 288 -> (288, 2016); 360 (10 s) -> (360, 8640); other periods (52, 12) are not deseasonalised here. A period is used only
   if y[:T] holds at least two full cycles of it.
2. MSTL (statsmodels, additive, default settings) on y[:T]; adjusted = y - sum of seasonal components.
3. SCUM with no seasonality (period 1) fitted to the adjusted series, on the whole history and on
   each WIND grid window (the last w adjusted values); one-step forecasts.
4. Forecast = SCUM forecast + sum over components of the component's value one cycle earlier
   (seasonal naive of each component).

Uses only y[:T] at origin T. Output one row per (problem, origin, window) in the
``lssh99_window.py`` format plus ``periods``.

    python scripts/mstl_scum.py --n-jobs 16 \\
        --out /local/ajb2u23/Results/Forecasting/lssh99-mstl-scum-8585c7bf
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from avew import WIND_GRID  # noqa: E402
from series_source import load, period_of, problems  # noqa: E402

N_ORIGINS = 60
PERIODS = {24: (24, 168), 48: (48, 336), 7: (7, 365), 144: (144, 1008), 1440: (1440, 10080),
           96: (96, 672), 288: (288, 2016), 360: (360, 8640)}


VERSION = 2  # 1: all candidate periods, MSTL default (evolving) seasonals; 2: tested periods, periodic seasonals


def select_periods(y: np.ndarray, candidates) -> list[int]:
    """Version 2: keep a candidate period only if y holds two cycles and it passes the M4 seasonality
    test (90% ACF test, as used for deseasonalisation in the window runs)."""
    out = [p for p in candidates if 2 * p <= y.size]
    return out if VERSION == 1 else [p for p in out if seasonal_at(y, p)]


def seasonal_at(y: np.ndarray, period: int) -> bool:
    """The M4 benchmarks' 90% ACF test (lag-``period`` autocorrelation against 1.645 Bartlett standard
    errors; at least three cycles), computed at the lag itself: R's ``acf`` default ``lag.max`` of
    10 log10(n), which the M4 code inherits, would refuse every period above about 40 (168, 336, 365)."""
    n = y.size
    if period <= 1 or n < 3 * period:
        return False
    x = y - y.mean()
    den = float(np.dot(x, x))
    if den == 0:
        return False
    acf = np.array([np.dot(x[k:], x[:-k]) / den for k in range(1, period + 1)])
    return bool(abs(acf[-1]) > 1.645 / np.sqrt(n) * np.sqrt(1 + 2 * np.sum(acf[:-1] ** 2)))


def mstl_adjust(y: np.ndarray, periods: list[int]):
    """(adjusted series, seasonal forecast for y[T]) from MSTL on y."""
    from statsmodels.tsa.seasonal import MSTL

    if not periods:
        return y, 0.0
    kw = {}
    if VERSION == 2:  # periodic seasonal components (R's s.window = "periodic": one fixed seasonal shape)
        big = 10 * y.size + 1
        kw = dict(windows=[big] * len(periods), stl_kwargs={"seasonal_deg": 0})
    res = MSTL(y, periods=periods if len(periods) > 1 else periods[0], **kw).fit()
    S = np.asarray(res.seasonal).reshape(y.size, -1)
    fc = float(sum(S[y.size - p, k] for k, p in enumerate(periods)))
    return y - S.sum(axis=1), fc


def _one(task):
    import m_comp_experiments as mc

    problem, origin = task
    y = load(problem)
    m = period_of(problem)
    T = y.size - N_ORIGINS + origin
    hist = y[:T]
    periods = select_periods(hist, PERIODS.get(m, ()))
    t0 = time.perf_counter()
    rows = []
    try:
        z, s_fc = mstl_adjust(hist, periods)
        status_d = "ok"
    except Exception as e:  # noqa: BLE001
        z, s_fc, status_d = None, np.nan, f"mstl error {e!r}"[:200]
    t_d = time.perf_counter() - t0
    for w in [0] + [w for w in WIND_GRID if w < T]:
        start = time.perf_counter()
        if z is None:
            pred, status, model = np.nan, status_d, None
        else:
            train = z if w == 0 else z[T - w:]
            res = mc.fit_forecaster("aeon", "SCUM", train, 1, 1)
            ok = res.forecast is not None
            pred = float(np.ravel(res.forecast)[0]) + s_fc if ok else np.nan
            status, model = res.status, res.model
        rows.append(dict(forecaster="MSTL-SCUM", problem=problem, origin=origin, window=w, n_train=T if w == 0 else w,
                         period=m, periods=" ".join(map(str, periods)), actual=float(y[T]), naive=float(y[T - 1]),
                         pred=pred, status=status, model=model, fit_seconds=time.perf_counter() - start,
                         mstl_seconds=t_d))
    return rows


def _warm():
    import m_comp_experiments as mc

    mc.fit_forecaster("aeon", "SCUM", 100 + np.cumsum(np.random.default_rng(0).normal(size=120)), 1, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--version", type=int, default=2, choices=[1, 2])
    ap.add_argument("--benchmark", default="lssh99", choices=["lssh99", "m4long", "giftsub"])
    a = ap.parse_args()
    global VERSION
    VERSION = a.version
    os.environ["WINDOW_BENCHMARK"] = a.benchmark
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "MSTL-SCUM.csv"
    done = set()
    if path.exists():
        prev = pd.read_csv(path)
        done = set(zip(prev.problem, prev.origin))
    probs = sorted((p for p in problems() if period_of(p) in PERIODS), key=lambda p: -load(p).size)
    tasks = [(p, o) for p in probs for o in range(N_ORIGINS) if (p, o) not in done]
    print(f"=== MSTL-SCUM: {len(probs)} series, {len(tasks)} origin tasks {time.strftime('%c')}", flush=True)
    with ProcessPoolExecutor(a.n_jobs, mp_context=mp.get_context("spawn"), initializer=_warm) as pool:
        for j, fut in enumerate(as_completed([pool.submit(_one, t) for t in tasks]), 1):
            pd.DataFrame(fut.result()).to_csv(path, mode="a", header=not path.exists(), index=False)
            if j % 500 == 0:
                print(f"  {j}/{len(tasks)} {time.strftime('%c')}", flush=True)
    d = pd.read_csv(path)
    print(f"=== done: {len(d)} rows, {(d.status != 'ok').sum()} not ok {time.strftime('%c')}", flush=True)


if __name__ == "__main__":
    main()
