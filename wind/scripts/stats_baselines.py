"""Statistical baselines that model several seasonal periods, fitted to the whole series (no WIND): rolling one
step at test origins 30..59 (cut = n - 60 + origin, as the window runs), refitted at every origin.

Models (same seasonal periods for all, and the same as TBATS in ``lssh99_window.py``: the series' period m and,
for a daily cycle (m in 24, 48, 96, 144, 288), also the weekly 7 m; each kept only if the history holds at least
two full cycles):

- ``MSTL-ETS``: statsforecast ``MSTL`` (STL per period) with an ``AutoETS`` trend forecaster (non-seasonal ETS
  chosen by AICc, the statsforecast default for MSTL);
- ``AutoMFLES``: statsforecast ``AutoMFLES``, configuration chosen by its own rolling cross-validation
  (``test_size`` = the shortest seasonal period, ``n_windows`` = 2, its default);
- ``DHR``: dynamic harmonic regression, statsforecast ``AutoARIMA`` (non-seasonal; orders by its default stepwise
  AICc search) with Fourier regressors, K = min(10, m/2) harmonics per period. Fitted to the most recent
  ``max(2000, 2 x the longest period)`` observations: on the full 10,000-point histories its order search takes
  about six minutes per fit;
- ``Prophet``: ``prophet`` (default trend and changepoints), built-in seasonalities off, one custom seasonality per
  period with the same K as DHR; time steps as days, so a period of m steps is a period of m days.

Series and periods: the npz collections (``<RESULTS>/<benchmark>-series.npz``; LSSH-98 as ``lssh98``) and the
period of each series (M4 by frequency letter, GIFT-Eval / fev-bench by frequency, LSSH-98 from
``lssh98-deep/periods.csv``). Long M4 is restricted to the paper's 423 series (``paper/paper_collections.py``).

Output: ``<out>/<model>.csv``, one row per (problem, origin): problem, origin, pred, actual, naive, seconds,
status, seasons. Resumable (rows already written are skipped). Prophet runs in its own venv
(/local/ajb2u23/venvs/prophet); the others in the statsforecast env (/local/ajb2u23/venvs/sf-main).

    /local/ajb2u23/venvs/sf-main/bin/python scripts/stats_baselines.py --benchmark fevsub \\
        --models MSTL-ETS AutoMFLES DHR --n-jobs 4
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from fractions import Fraction
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

RES = Path(os.environ.get("RESULTS", "/local/ajb2u23/Results/Forecasting"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
from paper_collections import keep  # noqa: E402

DAILY_CYCLE = {24, 48, 96, 144, 288}
GIFT_PERIOD = {"10S": 360, "5T": 288, "10T": 144, "15T": 96, "H": 24}
M4_PERIOD = {"H": 24, "D": 7, "W": 52, "M": 12}
DHR_MIN_HISTORY = 2000
MODELS = ["MSTL-ETS", "AutoMFLES", "DHR", "Prophet"]
_S = None


def series(bm: str) -> dict:
    global _S
    if _S is None:
        with np.load(RES / f"{'lssh98' if bm == 'lssh99' else bm}-series.npz") as d:
            _S = {k: d[k].astype(float) for k in d.files}
    return _S


def period_of(bm: str, p: str) -> int:
    if bm == "m4long":
        return M4_PERIOD[p[0]]
    if bm in ("giftsub", "fevsub"):
        return GIFT_PERIOD[p.split("__")[1]]
    import pandas as pd
    per = pd.read_csv(RES / "lssh98-deep" / "periods.csv").set_index("problem").period
    return int(per[p])


def seasons(m: int, n: int) -> list[int]:
    return [q for q in ([m, 7 * m] if m in DAILY_CYCLE else [m]) if q > 1 and n >= 2 * q]


def n_harmonics(q: int) -> int:
    return max(1, min(10, q // 2))


def fourier(t0: int, n: int, ss: list[int]) -> np.ndarray:
    # each frequency once: harmonic 7 of the weekly period 7m is harmonic 1 of m, and a duplicate column makes
    # the regression rank deficient. The sine at the Nyquist frequency (2j = q) is identically zero: dropped.
    t = np.arange(t0, t0 + n)[:, None]
    freqs = sorted({Fraction(j, q) for q in ss for j in range(1, n_harmonics(q) + 1)})
    cols = [f(2 * np.pi * float(fr) * t) for fr in freqs for f in ((np.cos,) if fr == Fraction(1, 2) else (np.sin, np.cos))]
    return np.hstack(cols) if cols else np.zeros((n, 0))


def forecast(model: str, y: np.ndarray, ss: list[int]) -> float:
    warnings.filterwarnings("ignore")
    if model == "MSTL-ETS":
        from statsforecast.models import MSTL, AutoETS
        if not ss:
            return float(AutoETS(model="ZZN").forecast(y=y, h=1)["mean"][0])
        return float(MSTL(season_length=ss, trend_forecaster=AutoETS(model="ZZN")).forecast(y=y, h=1)["mean"][0])
    if model == "AutoMFLES":
        from statsforecast.models import AutoMFLES
        return float(AutoMFLES(test_size=min(ss) if ss else 1, season_length=ss or None).forecast(y=y, h=1)["mean"][0])
    if model == "DHR":
        from statsforecast.models import AutoARIMA
        w = min(y.size, max(DHR_MIN_HISTORY, 2 * max(ss, default=1)))
        x, t0 = y[-w:], y.size - w
        if not ss:
            return float(AutoARIMA(seasonal=False).forecast(y=x, h=1)["mean"][0])
        return float(AutoARIMA(seasonal=False).forecast(y=x, h=1, X=fourier(t0, w, ss),
                                                       X_future=fourier(y.size, 1, ss))["mean"][0])
    if model == "Prophet":
        import logging

        import pandas as pd
        from prophet import Prophet
        for lg in ("cmdstanpy", "prophet"):
            logging.getLogger(lg).setLevel(logging.ERROR)
        df = pd.DataFrame({"ds": pd.date_range("2000-01-01", periods=y.size, freq="D"), "y": y})
        m = Prophet(daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False)
        for q in ss:
            m.add_seasonality(name=f"p{q}", period=float(q), fourier_order=n_harmonics(q))
        m.fit(df)
        fut = pd.DataFrame({"ds": [df.ds.iloc[-1] + pd.Timedelta(days=1)]})
        return float(m.predict(fut)["yhat"].iloc[0])
    raise ValueError(model)


def one(task):
    bm, model, p, o = task
    y = series(bm)[p]
    cut = y.size - 60 + o
    train = y[:cut]
    ss = seasons(period_of(bm, p), cut)
    t = time.time()
    try:
        pred, status = forecast(model, train, ss), "ok"
        if not np.isfinite(pred):
            status = "nonfinite"
    except Exception as e:  # noqa: BLE001
        pred, status = float("nan"), f"error: {type(e).__name__}: {str(e)[:80]}"
    return [p, o, pred, y[cut], train[-1], round(time.time() - t, 3), status, " ".join(map(str, ss))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", choices=["lssh99", "m4long", "giftsub", "fevsub"], required=True)
    ap.add_argument("--models", nargs="+", choices=MODELS, required=True)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--origins", type=int, nargs=2, default=[30, 60])
    ap.add_argument("--problems", nargs="*", help="default: every series of the collection (long M4: the 423)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or RES / f"{a.benchmark}-baselines-8585c7bf"
    out.mkdir(parents=True, exist_ok=True)
    S = series(a.benchmark)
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
                w.writerow(["problem", "origin", "pred", "actual", "naive", "seconds", "status", "seasons"])
            for j, fut in enumerate(as_completed([pool.submit(one, t) for t in tasks]), 1):
                w.writerow(fut.result())
                if j % 200 == 0:
                    f.flush()
                    print(f"  {model} {j}/{len(tasks)} {time.strftime('%c')}", flush=True)
        print(f"=== {a.benchmark} {model} done {time.strftime('%c')}", flush=True)


if __name__ == "__main__":
    main()
