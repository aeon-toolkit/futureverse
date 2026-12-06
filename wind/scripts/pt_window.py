"""Pesaran and Timmermann (2007): cross-validated and inverse-MSFE window methods, fits.

Pesaran, M. H. and Timmermann, A. (2007). Selection of estimation window in the presence of
breaks. Journal of Econometrics 137(1), 134-161, Sections 3.3-3.4, eqs. (19), (21), (23).

Published procedure (break date unknown): for each candidate start date ``m`` of the estimation
window, the recursive pseudo out-of-sample MSFE over the last ``omega~`` observations is
``mean_{t = T - omega~}^{T-1} (y_{t+1} - yhat_{t+1 | [m, t]})^2`` (eq. 19), where the model is
fitted to the observations from ``m`` up to ``t``, i.e. the start is fixed and the window grows.
Cross-validation (eq. 21) forecasts with the start date of lowest MSFE; the weighted forecast
(eq. 23) weights each start date by 1 / MSFE. Candidates: ``m = 1, ..., T - omega - omega~``.
Their simulations use omega = 10% and omega~ = 25% of the sample.

Adaptations (documented in the methods report):

- omega and omega~ are 10% and 25% of the history at the first test origin, ``T0``, and the
  candidate start dates are fixed for all 30 test origins (each test origin uses the omega~
  pseudo-origins before it).
- The start dates are thinned: every start date is about 4 million fits per origin for a
  series of 5,000. We use ``m = wind_window_count(T0)`` start dates, equally spaced so that the
  window lengths at ``T0`` run from ``omega + omega~`` to ``T0`` (the whole series).
- The base forecaster and fitting code are those of the window runs (``lssh99_window._one``).

Fits: for every start date and every cut ``t`` from ``T0 - omega~`` to ``n - 1``, the window
``y[start:t]`` and a one-step forecast of ``y[t]``. Output in the ``lssh99_window.py`` format with
``n_origins = omega~ + 30`` per series (``origin`` k is the cut ``n - n_origins + k``), so the
start date is ``cut - window``.

    PYTHONPATH=<aeon worktree> python scripts/pt_window.py --deseasonalise \\
        --forecasters AutoARIMA AutoETS --n-jobs 32 \\
        --out /local/ajb2u23/Results/Forecasting/lssh99-alternatives-8585c7bf/pt
"""

from __future__ import annotations

import argparse
import json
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
from avew import wind_window_count  # noqa: E402
from lssh99_window import _one, _warm_up  # noqa: E402
from series_source import load, problems  # noqa: E402

N_TEST = 30
OMEGA, OMEGA_T = 0.10, 0.25


def pt_design(n: int) -> dict:
    """Start dates (0-based index of the first observation) and pseudo-origin count for a series
    of length ``n`` with 30 test origins."""
    T0 = n - N_TEST
    om, omt = int(round(OMEGA * T0)), int(round(OMEGA_T * T0))
    m = wind_window_count(T0)
    lengths = np.unique(np.round(np.linspace(om + omt, T0, m)).astype(int))
    starts = sorted(int(T0 - L) for L in lengths)  # 0 = the whole series
    return dict(T0=T0, omega=om, omega_t=omt, starts=starts, n_origins=omt + N_TEST)


def pt_tasks(forecaster: str, probs: list[str], done: set) -> list[tuple]:
    out = []
    for p in probs:
        n = load(p).size
        d = pt_design(n)
        for k in range(d["n_origins"]):
            cut = n - d["n_origins"] + k
            for s in d["starts"]:
                w = 0 if s == 0 else cut - s  # 0: the whole series y[:cut]
                if (p, k, w) not in done:
                    out.append((forecaster, p, k, d["n_origins"], w))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--forecasters", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--problems", nargs="*")
    ap.add_argument("--deseasonalise", action="store_true")
    ap.add_argument("--benchmark", choices=["lssh99", "m4long", "sim"], default="lssh99")
    args = ap.parse_args()
    os.environ["WINDOW_BENCHMARK"] = args.benchmark
    if args.deseasonalise:
        os.environ["M_COMP_DESEASONALISE"] = "1"
    args.out.mkdir(parents=True, exist_ok=True)
    probs = sorted(args.problems or problems(), key=lambda p: -load(p).size)
    design = {p: pt_design(load(p).size) for p in probs}
    (args.out / "design.json").write_text(json.dumps(design, indent=1))
    for forecaster in args.forecasters:
        path = args.out / f"{forecaster}.csv"
        done = set()
        if path.exists():
            prev = pd.read_csv(path)
            prev = prev[prev.status == "ok"]
            done = set(zip(prev.problem, prev.origin, prev.window))
        tasks = sorted(pt_tasks(forecaster, probs, done), key=lambda t: -(t[4] or 10**6))
        print(f"=== {forecaster}: {len(tasks)} fits ({len(done)} done) {time.strftime('%c')}", flush=True)
        if not tasks:
            continue
        with ProcessPoolExecutor(args.n_jobs, mp_context=mp.get_context("spawn"),
                                 initializer=_warm_up, initargs=([forecaster], args.deseasonalise)) as pool:
            batch, j = [], 0
            for fut in as_completed([pool.submit(_one, t) for t in tasks]):
                batch.append(fut.result())
                j += 1
                if len(batch) >= 500:
                    pd.DataFrame(batch).to_csv(path, mode="a", header=not path.exists(), index=False)
                    batch = []
                if j % 20000 == 0:
                    print(f"  {forecaster} {j}/{len(tasks)} {time.strftime('%c')}", flush=True)
            if batch:
                pd.DataFrame(batch).to_csv(path, mode="a", header=not path.exists(), index=False)
        df = pd.read_csv(path)
        print(f"=== {forecaster} done: {len(df)} rows, {(df.status != 'ok').sum()} not ok "
              f"{time.strftime('%c')}", flush=True)
        info = args.out / "run_info.json"
        meta = json.loads(info.read_text()) if info.exists() else {}
        meta[forecaster] = {"command": " ".join(sys.argv), "finished": time.strftime("%c")}
        info.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
