"""Random forest on LSSH-99, multi-step: iterative, series-to-series and direct.

The LSSH-99 counterpart of ``m4_randf_s2s.py``, with the same forest, window
rule (100 lags; every series has at least 1,008 points) and M4 deseasonalising
(90% ACF test at the Monash period; additive when the series is not strictly
positive, as ``aaltd_experiments.py``; periods 144 and 1440 never pass the test
at these lengths). The paper's LSSH-99 protocol is one step ahead, where the
three strategies coincide, so this uses multi-step forecasts:

- horizon h by period, following M4: 48 for sub-daily series (periods 24, 48,
  144, 1440; M4 hourly), 14 for daily (7), 13 for weekly (52), 18 for monthly (12);
- ``--blocks`` (5) consecutive non-overlapping test blocks at the end of the
  series: origin ``N - (b + 1) h`` for ``b = 0..4``, fit to ``y[:origin]`` and
  forecast ``y[origin:origin + h]``.

Methods (``m4_randf_s2s.forecast``): ``iterative`` (one-step forest fed its own
predictions), ``s2s`` (one multi-output forest for all h steps), ``direct`` (one
forest per step).

Output: ``<out>/<method>.csv``, one row per (problem, block) with the forecast
and actual values as JSON lists and the naive (last value) forecast. Reruns
skip rows already written.

    PYTHONPATH=<aeon worktree> python scripts/lssh99_randf_s2s.py --n-jobs 60 \\
        --out /local/ajb2u23/Results/Forecasting/lssh99-randf-s2s-8585c7bf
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
from aaltd_experiments import load, period_of, problems  # noqa: E402
from m4_randf_s2s import forecast, window_for  # noqa: E402

METHODS = ["iterative", "s2s", "direct"]
HORIZON = {24: 48, 48: 48, 144: 48, 1440: 48, 7: 14, 52: 13, 12: 18}
BLOCKS = 5


def run_one(task):
    import m_comp_experiments as mc

    method, problem, block = task
    y_all = load(problem)
    m = period_of(problem)
    h = HORIZON[m]
    origin = y_all.size - (block + 1) * h
    y, actual = y_all[:origin], y_all[origin:origin + h]
    row = dict(problem=problem, block=block, period=m, horizon=h, origin=origin,
               actual=json.dumps(actual.tolist()), naive=float(y[-1]))
    start = time.perf_counter()
    try:
        seasonal = mc._m4_seasonality_test(y, m)
        additive = bool(np.min(y) <= 0)
        z = y
        if seasonal:
            idx_in, idx_out = mc._m4_seasonal_indices(y, m, h, additive)
            z = y - idx_in if additive else y / idx_in
        w = window_for(z, h)
        p = forecast(method, z, h, w)
        if seasonal:
            p = p + idx_out[:h] if additive else p * idx_out[:h]
        row.update(window=w, deseasonalised=("additive" if additive else True) if seasonal else False,
                   status="ok", pred=json.dumps(p.tolist()))
    except Exception as e:  # noqa: BLE001
        row.update(status=f"error: {type(e).__name__}: {e}"[:300], pred=None)
    row["fit_seconds"] = time.perf_counter() - start
    return method, row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--problems", nargs="*")
    ap.add_argument("--blocks", type=int, default=BLOCKS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    probs = args.problems or problems()
    size = {p: load(p).size * HORIZON[period_of(p)] for p in probs}
    tasks = []
    for method in args.methods:
        path = args.out / f"{method}.csv"
        done = (set(map(tuple, pd.read_csv(path, usecols=["problem", "block"]).to_numpy()))
                if path.exists() else set())
        tasks += [(method, p, b) for p in probs for b in range(args.blocks) if (p, b) not in done]
    # direct first, then by cost (length x horizon), for load balance
    tasks.sort(key=lambda t: (t[0] != "direct", -size[t[1]]))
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
        for fut in as_completed([ex.submit(run_one, t) for t in tasks]):
            method, row = fut.result()
            buffers[method].append(row)
            n += 1
            if n % 50 == 0:
                flush()
                print(f"{n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    flush()
    print(f"done {n} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
