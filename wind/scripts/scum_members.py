"""Forecasts of SCUM's four members, fitted to the whole series, kept separately.

aeon's ``SCUM`` is the per-step median of AutoETS, AutoCES, AutoARIMA (raw
values, non-seasonal) and DOTM (last 5000 points), clipped at zero. This fits
the same members, built by ``SCUM._build_forecaster_pool``, and stores each
member's forecast, so SCUM variants (e.g. a member replaced by its windowed
combination, ``scum_windows.py``) can be formed without refitting. ``scum`` is
the clipped median, which should equal the stored SCUM runs.

- ``lssh99``: the 30 test origins (one step), as ``aaltd_experiments.py``;
  output ``<out>/lssh99.csv`` (problem, origin, ets, ces, arima, dotm, scum).
- ``m4``: the test forecast of every M4 series with >= ``--min-length``
  training points; output ``<out>/m4.csv`` (id, ...; member columns hold
  JSON lists).

Reruns skip rows already written.

    python scripts/scum_members.py lssh99 --n-jobs 32 \\
        --out /local/ajb2u23/Results/Forecasting/scum-members-8585c7bf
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

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMBA_NUM_THREADS"):
    os.environ.setdefault(var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
sys.path.insert(0, str(Path(__file__).parent))

MEMBERS = ["ets", "ces", "arima", "dotm"]
TEST_ORIGINS = 30


def members(y: np.ndarray, h: int, period: int) -> dict:
    """Each SCUM member's h-step forecast and SCUM's (clipped median)."""
    from sklearn.base import clone

    from aeon.forecasting.stats import SCUM

    pool = SCUM(season_length=max(1, int(period)))._build_forecaster_pool()
    out = {}
    for name, f in pool:
        out[name] = np.asarray(clone(f).iterative_forecast(y, h), float).reshape(-1)
    out["scum"] = np.maximum(np.median(np.stack([out[m] for m in MEMBERS]), axis=0), 0.0)
    return out


def _warm_up() -> None:
    rng = np.random.default_rng(0)
    for period in (1, 12):
        y = 100 + np.cumsum(rng.normal(size=120)) + (
            5 * np.sin(np.arange(120) * 2 * np.pi / period) if period > 1 else 0)
        members(y, 2, period)


def _lssh99_one(task):
    from series_source import load, period_of

    problem, origin = task
    y = load(problem)
    cut = y.size - TEST_ORIGINS + origin
    start = time.perf_counter()
    try:
        f = members(y[:cut], 1, period_of(problem))
        row = {k: float(v[0]) for k, v in f.items()} | dict(status="ok")
    except Exception as e:  # noqa: BLE001
        row = dict(status=f"error: {str(e)[:200]}")
    return dict(problem=problem, origin=origin, actual=float(y[cut]), **row,
                seconds=time.perf_counter() - start)


def _m4_one(task):
    from m4_window import HORIZON, PERIOD, _series

    sid, freq = task
    y, h = _series(sid, freq), HORIZON[freq]
    start = time.perf_counter()
    try:
        f = members(y, h, PERIOD[freq])
        row = {k: json.dumps(v.tolist()) for k, v in f.items()} | dict(status="ok")
    except Exception as e:  # noqa: BLE001
        row = dict(status=f"error: {str(e)[:200]}")
    return dict(id=sid, frequency=freq, **row, seconds=time.perf_counter() - start)


def run(tasks, fn, path: Path, n_jobs: int) -> None:
    print(f"{len(tasks)} fits to run {time.strftime('%c')}", flush=True)
    if not tasks:
        return
    with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context("spawn"),
                             initializer=_warm_up) as pool:
        batch, j = [], 0
        for fut in as_completed([pool.submit(fn, t) for t in tasks]):
            batch.append(fut.result())
            j += 1
            if len(batch) >= 100:
                pd.DataFrame(batch).to_csv(path, mode="a", header=not path.exists(), index=False)
                batch = []
            if j % 500 == 0:
                print(f"  {j}/{len(tasks)} {time.strftime('%c')}", flush=True)
        if batch:
            pd.DataFrame(batch).to_csv(path, mode="a", header=not path.exists(), index=False)
    d = pd.read_csv(path, usecols=["status"])
    print(f"done: {len(d)} rows, {(d.status != 'ok').sum()} not ok {time.strftime('%c')}",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("benchmark", choices=["lssh99", "m4", "m4long"],
                    help="m4long: long M4 series in the LSSH-99 protocol (series_source.py); "
                         "output lssh99.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--min-length", type=int, default=500)
    ap.add_argument("--problems", nargs="*")
    args = ap.parse_args()
    if args.benchmark == "m4long":
        os.environ["WINDOW_BENCHMARK"] = "m4long"  # read by spawned workers too
        args.benchmark = "lssh99"
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.benchmark}.csv"
    prev = pd.read_csv(path) if path.exists() else None
    if prev is not None:
        prev = prev[prev.status == "ok"]

    import aeon

    print("aeon", aeon.__file__, flush=True)
    if args.benchmark == "lssh99":
        from series_source import load, problems

        done = set() if prev is None else set(zip(prev.problem, prev.origin))
        probs = sorted(args.problems or problems(), key=lambda p: -load(p).size)
        tasks = [(p, o) for p in probs for o in range(TEST_ORIGINS) if (p, o) not in done]
        run(tasks, _lssh99_one, path, args.n_jobs)
    else:
        from m4_score import FREQS, read_tsf_train

        done = set() if prev is None else set(prev.id)
        tasks = [(sid, f) for f in FREQS for sid, y in read_tsf_train(f).items()
                 if y.size >= args.min_length and sid not in done]
        run(tasks, _m4_one, path, args.n_jobs)
    info = args.out / "run_info.json"
    meta = json.loads(info.read_text()) if info.exists() else {}
    meta[args.benchmark] = {"command": " ".join(sys.argv), "aeon": aeon.__file__,
                            "finished": time.strftime("%c")}
    info.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
