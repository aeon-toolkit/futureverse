"""AveW (Pesaran and Pick, 2011) on LSSH-99: fit the window lengths AveW needs.

Same protocol and fitting code as ``lssh99_window.py`` (one-step forecasts refitted at
each of the last 60 origins, M4-style deseasonalisation with ``--deseasonalise``,
``m_comp_experiments.fit_forecaster``). At each origin with ``T`` observations available,
the windows are ``avew.avew_windows(T, m)`` with ``m = avew.wind_window_count(T)``. The
whole-series fit (the last AveW window) is not refitted: ``avew_score.py`` takes it from
the existing window results (``window == 0``), which used the same code and commit.

Output: ``<out>/<forecaster>.csv`` in the ``lssh99_window.py`` format (one row per
problem, origin and window length); reruns skip rows already written.

    PYTHONPATH=<aeon worktree> python scripts/avew_window.py --deseasonalise \\
        --forecasters AutoARIMA AutoETS SCUM --n-jobs 32 \\
        --out /local/ajb2u23/Results/Forecasting/lssh99-alternatives-8585c7bf/avew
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

import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from avew import avew_windows, avew_windows_abs, wind_window_count  # noqa: E402
from lssh99_window import ORIGINS, _one, _warm_up  # noqa: E402
from series_source import load, problems  # noqa: E402


MIN_WINDOW = None  # set by --min-window: absolute minimum window (their W_min = 15)
M_FIXED = None  # set by --m: fixed number of windows (default: WIND's count at the origin)


def windows_at(cut: int) -> list[int]:
    m = wind_window_count(cut) if M_FIXED is None else M_FIXED
    return avew_windows(cut, m) if MIN_WINDOW is None else avew_windows_abs(cut, m, MIN_WINDOW)


def avew_tasks(forecaster: str, probs: list[str], n_origins: int, done: set) -> list[tuple]:
    """(forecaster, problem, origin, n_origins, window) for every AveW window except the
    whole series. Only ``y[:cut]`` is used at an origin: ``cut = n - n_origins + origin``."""
    out = []
    for p in probs:
        n = load(p).size
        for o in range(n_origins):
            cut = n - n_origins + o
            for w in windows_at(cut)[:-1]:
                if (p, o, w) not in done:
                    out.append((forecaster, p, o, n_origins, w))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--forecasters", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--origins", type=int, default=ORIGINS)
    ap.add_argument("--problems", nargs="*")
    ap.add_argument("--deseasonalise", action="store_true")
    ap.add_argument("--benchmark", choices=["lssh99", "m4long", "sim", "giftsub", "fevsub"], default="lssh99",
                    help="series collection (series_source.py)")
    ap.add_argument("--min-window", type=int, default=None,
                    help="absolute minimum window (Pesaran and Pick's expanding application: 15); "
                         "default: w_min = 0.1 of the history")
    ap.add_argument("--m", type=int, default=None, help="fixed number of windows (default: WIND's count)")
    args = ap.parse_args()
    global MIN_WINDOW, M_FIXED
    MIN_WINDOW, M_FIXED = args.min_window, args.m
    os.environ["WINDOW_BENCHMARK"] = args.benchmark  # read by spawned workers too
    if args.deseasonalise:
        os.environ["M_COMP_DESEASONALISE"] = "1"
    args.out.mkdir(parents=True, exist_ok=True)
    probs = sorted(args.problems or problems(), key=lambda p: -load(p).size)
    for forecaster in args.forecasters:
        path = args.out / f"{forecaster}.csv"
        done = set()
        if path.exists():
            prev = pd.read_csv(path)
            prev = prev[prev.status == "ok"]
            done = set(zip(prev.problem, prev.origin, prev.window))
        tasks = sorted(avew_tasks(forecaster, probs, args.origins, done), key=lambda t: -t[4])
        print(f"=== {forecaster}: {len(tasks)} fits ({len(done)} done) {time.strftime('%c')}", flush=True)
        if not tasks:
            continue
        with ProcessPoolExecutor(args.n_jobs, mp_context=mp.get_context("spawn"),
                                 initializer=_warm_up, initargs=([forecaster], args.deseasonalise)) as pool:
            batch, j = [], 0
            for fut in as_completed([pool.submit(_one, t) for t in tasks]):
                batch.append(fut.result())
                j += 1
                if len(batch) >= 200:
                    pd.DataFrame(batch).to_csv(path, mode="a", header=not path.exists(), index=False)
                    batch = []
                if j % 5000 == 0:
                    print(f"  {forecaster} {j}/{len(tasks)} {time.strftime('%c')}", flush=True)
            if batch:
                pd.DataFrame(batch).to_csv(path, mode="a", header=not path.exists(), index=False)
        df = pd.read_csv(path)
        print(f"=== {forecaster} done: {len(df)} rows, {(df.status != 'ok').sum()} not ok "
              f"{time.strftime('%c')}", flush=True)
        info = args.out / "run_info.json"
        meta = json.loads(info.read_text()) if info.exists() else {}
        meta[forecaster] = {"command": " ".join(sys.argv), "origins": args.origins, "benchmark": args.benchmark, "min_window": args.min_window, "m": args.m,
                            "deseasonalise": args.deseasonalise, "finished": time.strftime("%c")}
        info.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
