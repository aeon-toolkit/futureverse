"""Direct random forest on M4 beyond hourly: some frequencies in full, others sampled.

Same fit as ``m4_randf_s2s.py --methods direct`` (its ``run_one``); appends to
``<out>/direct.csv`` and skips series already there. Direct costs h forests per
series, so monthly and daily are sampled (seeded, without replacement) and the
sample ids are written to ``<out>/direct_sample.csv``. On the shortest series the
lag window is one shorter than iterative's (see ``_direct_window``).

    PYTHONPATH=<aeon worktree> python scripts/m4_randf_direct_sample.py \\
        --full yearly quarterly weekly --sample monthly=2000 daily=500 \\
        --n-jobs 56 --out /local/ajb2u23/Results/Forecasting/m4-randf-s2s-8585c7bf
"""

from __future__ import annotations

import argparse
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
import m4_randf_s2s  # noqa: E402
from m4_randf_s2s import run_one  # noqa: E402

_window_for = m4_randf_s2s.window_for


def _direct_window(y, h):
    """The shared window rule, one shorter where aeon's direct fit needs it.

    ``RegressionForecaster.fit`` with horizon k requires ``window < n - k - 2``;
    the rule allows ``window = n - h - 2`` on short series (e.g. yearly with 13
    points), so direct uses one less there. Recorded in the ``window`` column.
    """
    return max(1, min(_window_for(y, h), int(y.size) - int(h) - 3))


m4_randf_s2s.window_for = _direct_window  # run_one looks it up at call time
from m4_score import read_tsf_train  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--full", nargs="*", default=["yearly", "quarterly", "weekly"])
    ap.add_argument("--sample", nargs="*", default=["monthly=2000", "daily=500"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "direct.csv"
    done = set(pd.read_csv(path, usecols=["id"]).id) if path.exists() else set()

    rng = np.random.default_rng(args.seed)
    tasks, sample_rows = [], []
    for freq in args.full:
        series = read_tsf_train(freq)
        tasks += [("direct", i, freq, y) for i, y in series.items() if i not in done]
    for spec in args.sample:
        freq, k = spec.split("=")
        series = read_tsf_train(freq)
        ids = sorted(rng.choice(sorted(series), int(k), replace=False))
        sample_rows += [dict(id=i, frequency=freq) for i in ids]
        tasks += [("direct", i, freq, series[i]) for i in ids if i not in done]
    if sample_rows:
        pd.DataFrame(sample_rows).to_csv(args.out / "direct_sample.csv", index=False)
    tasks.sort(key=lambda t: -t[3].size * {"yearly": 6, "quarterly": 8, "monthly": 18,
                                           "weekly": 13, "daily": 14, "hourly": 48}[t[2]])
    print(f"{len(tasks)} fits to run", flush=True)

    rows, t0, n = [], time.time(), 0
    with ProcessPoolExecutor(args.n_jobs) as ex:
        for fut in as_completed([ex.submit(run_one, t) for t in tasks]):
            rows.append(fut.result()[1])
            n += 1
            if n % 500 == 0:
                pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
                rows.clear()
                print(f"{n}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"done {n} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
