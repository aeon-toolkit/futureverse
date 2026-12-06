"""Bagged ETS (Bergmeir, Hyndman and Benitez, 2016): Bagged.BLD.MBB.ETS on LSSH-99 / sim.

Bergmeir, C., Hyndman, R. J. and Benitez, J. M. (2016). Bagging exponential smoothing methods
using STL decomposition and Box-Cox transformation. International Journal of Forecasting 32(2),
303-312. Read from the authors' revised version (robjhyndman.com/papers/BaggedETSForIJF_rev1.pdf).

Published procedure (their Section 2 and Algorithm 1), reimplemented in Python:

1. Box-Cox with lambda in [0, 1] chosen by Guerrero's method: subseries of length m (2 if not
   seasonal); lambda minimises the coefficient of variation of s / mean^(1 - lambda) across them.
2. Decompose the transformed series: STL for seasonal series (R ``stl`` defaults as used by the
   forecast package: periodic seasonal, non-robust), loess with degree 1 for non-seasonal series.
3. Moving block bootstrap of the remainder, block size l = 2m for seasonal series ("at least two
   full years", 24 for monthly) and 8 otherwise; draw floor(n/l) + 2 blocks, discard a random
   0..l-1 values at the start and keep n values.
4. Add trend + seasonal back and invert Box-Cox. The ensemble is the original series plus 99
   bootstrapped series (ensemble size 100).
5. Fit the base forecaster with automatic model selection to every series; combine the point
   forecasts. The published abstract and R ``baggedModel`` average with the mean (the revised
   working paper uses the median); the mean is the primary result, and every member's forecast
   is stored, so the median can also be reported.

Adaptations (documented in the methods report):

- The base forecaster is aeon AutoETS through ``m_comp_experiments.fit_forecaster`` (the same call
  as the unbagged AutoETS baseline in the window runs), not R ``ets``. Member 0 (the original
  series) therefore reproduces our whole-series AutoETS forecast.
- Series with a value <= 0 (24 of the 100 LSSH-99 series; zeros only) are not Box-Cox transformed
  (lambda = 1), because the log/power transform is undefined at zero.
- Periods longer than in M3 (24, 48, 144, 1440) use the same rule l = 2m.
- STL is applied when n > 2m (as for the forecast package); otherwise the loess branch is used.
- Only the 30 test origins are fitted (bagging uses no validation data).

Output: ``<out>/BaggedETS.csv``, one row per problem, origin and member (``member`` 0 = original).

    PYTHONPATH=<aeon worktree> python scripts/bagged_ets.py --n-jobs 32 \\
        --out /local/ajb2u23/Results/Forecasting/lssh99-alternatives-8585c7bf/bagged_ets
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from series_source import load, period_of, problems  # noqa: E402

N_ORIGINS, TEST0, N_MEMBERS = 60, 30, 100


# --- Box-Cox ---------------------------------------------------------------------------------
def guerrero_cv(lam: float, x: np.ndarray, m: int) -> float:
    """Coefficient of variation of s / mean^(1-lam) over the complete subseries of length m
    (the last floor(n/m) * m values)."""
    p = max(2, int(round(m)))
    k = x.size // p
    mat = x[x.size - k * p:].reshape(k, p)
    rat = mat.std(axis=1, ddof=1) / mat.mean(axis=1) ** (1 - lam)
    return float(np.std(rat, ddof=1) / np.mean(rat))


def guerrero_lambda(x: np.ndarray, m: int, lower: float = 0.0, upper: float = 1.0) -> float:
    return float(minimize_scalar(guerrero_cv, bounds=(lower, upper), args=(x, m),
                                 method="bounded").x)


def boxcox(x, lam):
    return np.log(x) if lam == 0 else (np.sign(x) * np.abs(x) ** lam - 1) / lam


def inv_boxcox(z, lam):
    if lam == 0:
        return np.exp(z)
    u = lam * z + 1
    return np.sign(u) * np.abs(u) ** (1 / lam)


# --- decomposition and bootstrap ---------------------------------------------------------------
def decompose(z: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(trend, seasonal, remainder) of the transformed series."""
    if m > 1 and z.size > 2 * m:
        from statsmodels.tsa.seasonal import STL

        # R stl(x, s.window = "periodic"): s.window = 10 n + 1 and s.degree = 0; other defaults
        # (t.window, l.window, inner = 2, outer = 0, not robust) match statsmodels' defaults.
        sw = 10 * z.size + 1
        res = STL(z, period=int(m), seasonal=sw if sw % 2 else sw + 1, seasonal_deg=0,
                  robust=False).fit()
        return res.trend, res.seasonal, res.resid
    from statsmodels.nonparametric.smoothers_lowess import lowess

    t = np.arange(z.size, dtype=float)
    trend = lowess(z, t, frac=min(1.0, 6 / z.size), it=0, return_sorted=False)
    return trend, np.zeros_like(z), z - trend


def mbb(r: np.ndarray, l: int, rng: np.random.Generator) -> np.ndarray:
    n = r.size
    l = max(1, min(l, n))
    nb = n // l + 2
    starts = rng.integers(0, n - l + 1, size=nb)
    bx = np.concatenate([r[s:s + l] for s in starts])
    off = int(rng.integers(0, l))
    return bx[off:off + n]


def block_size(m: int) -> int:
    return 2 * int(m) if m > 1 else 8


def member_series(y: np.ndarray, m: int, member: int, seed: tuple) -> tuple[np.ndarray, float]:
    """The ``member``-th series of the ensemble (0: the original) and the lambda used."""
    lam = guerrero_lambda(y, m) if y.min() > 0 else 1.0
    if member == 0:
        return y, lam
    z = boxcox(y, lam)
    trend, seas, rem = decompose(z, m)
    rng = np.random.default_rng(list(seed) + [member])
    return inv_boxcox(trend + seas + mbb(rem, block_size(m), rng), lam), lam


# --- experiment ------------------------------------------------------------------------------
def _seed(problem: str, origin: int) -> tuple:
    return (zlib.crc32(problem.encode()), origin)


def _one(task):
    problem, origin = task
    import m_comp_experiments as mc

    y = load(problem)
    m = period_of(problem)
    cut = y.size - N_ORIGINS + origin
    train = y[:cut]
    rows = []
    t0 = time.perf_counter()
    for k in range(N_MEMBERS):
        start = time.perf_counter()
        try:
            s, lam = member_series(train, m, k, _seed(problem, origin))
            if not np.all(np.isfinite(s)):
                raise ValueError("non-finite bootstrapped series")
            res = mc.fit_forecaster("aeon", "AutoETS", s, 1, m)
            pred = float(np.ravel(res.forecast)[0]) if res.forecast is not None else np.nan
            status, model = res.status, res.model
        except Exception as e:  # noqa: BLE001
            pred, status, model, lam = np.nan, f"error {type(e).__name__}: {str(e)[:150]}", None, np.nan
        rows.append(dict(problem=problem, origin=origin, member=k, n_train=cut, period=m,
                         actual=float(y[cut]), naive=float(y[cut - 1]), pred=pred, status=status,
                         model=model, lam=lam, fit_seconds=time.perf_counter() - start))
    return rows, time.perf_counter() - t0


def _warm_up():
    import m_comp_experiments as mc

    rng = np.random.default_rng(0)
    for period in (1, 12):
        y = 100 + np.cumsum(rng.normal(size=120)) + (
            5 * np.sin(np.arange(120) * 2 * np.pi / period) if period > 1 else 0)
        mc.fit_forecaster("aeon", "AutoETS", y, 1, period)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--benchmark", choices=["lssh99", "m4long", "sim"], default="lssh99")
    ap.add_argument("--deseasonalise", action="store_true",
                    help="as the window runs (affects only the non-seasonal forecasters)")
    ap.add_argument("--problems", nargs="*")
    args = ap.parse_args()
    os.environ["WINDOW_BENCHMARK"] = args.benchmark
    if args.deseasonalise:
        os.environ["M_COMP_DESEASONALISE"] = "1"
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "BaggedETS.csv"
    done = set()
    if path.exists():
        prev = pd.read_csv(path)
        n = prev.groupby(["problem", "origin"]).size()
        done = set(n[n == N_MEMBERS].index)
    probs = sorted(args.problems or problems(), key=lambda p: -load(p).size)
    tasks = [(p, o) for p in probs for o in range(TEST0, N_ORIGINS) if (p, o) not in done]
    print(f"=== BaggedETS: {len(tasks)} (problem, origin) tasks x {N_MEMBERS} fits "
          f"({len(done)} done) {time.strftime('%c')}", flush=True)
    with ProcessPoolExecutor(args.n_jobs, mp_context=mp.get_context("spawn"),
                             initializer=_warm_up) as pool:
        j = 0
        for fut in as_completed([pool.submit(_one, t) for t in tasks]):
            rows, _ = fut.result()
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
            j += 1
            if j % 100 == 0:
                print(f"  {j}/{len(tasks)} {time.strftime('%c')}", flush=True)
    df = pd.read_csv(path)
    print(f"=== BaggedETS done: {len(df)} rows, {(df.status != 'ok').sum()} not ok "
          f"{time.strftime('%c')}", flush=True)
    info = args.out / "run_info.json"
    info.write_text(json.dumps({"command": " ".join(sys.argv), "benchmark": args.benchmark,
                                "members": N_MEMBERS, "finished": time.strftime("%c")}, indent=2))


if __name__ == "__main__":
    main()
