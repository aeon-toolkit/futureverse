"""Super learner window library (Petersen et al., 2026): fit its candidate windows.

Petersen, Haslbeck, Tendeiro, Langener, Kas, Rizopoulos and Bringmann (2026). Comparing training
window selection methods for prediction in non-stationary time series. Br. J. Math. Stat. Psychol.
79(2), 341-361. Library (their Section 4.1.3): 21 windows of 5%, 6%, ..., 25% of the sample size
plus the expanding window; their "last day"/"last two days" heuristics are not used here.
The sample size is the history at the first test origin (n - 30), so the windows are fixed per
series; the inner loop uses the round(0.05 * (n - 30)) origins before each test origin (their
"additional 5% of the data"). The expanding window (whole series) is refitted at all these
origins, since the window runs cover only the last 60.

(Adapted from avew_window.py.)

Same protocol and fitting code as ``lssh99_window.py`` (one-step forecasts refitted at
each of the last 60 origins, M4-style deseasonalisation with ``--deseasonalise``).
Output: ``<out>/<forecaster>.csv`` in the ``lssh99_window.py`` format; reruns skip rows
already written.

    PYTHONPATH=<aeon worktree> python scripts/sl_window.py --deseasonalise \\
        --forecasters AutoARIMA AutoETS SCUM --n-jobs 32 \\
        --out /local/ajb2u23/Results/Forecasting/lssh99-alternatives-8585c7bf/superlearner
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
from lssh99_window import ORIGINS, _one, _warm_up  # noqa: E402
from series_source import load, problems  # noqa: E402


FRACTIONS = [k / 100 for k in range(5, 26)]  # 5%, 6%, ..., 25%


def sl_windows(n0: int) -> list[int]:
    """Candidate window lengths for a series with ``n0`` observations at the first origin."""
    return sorted({max(1, int(round(f * n0))) for f in FRACTIONS})


N_TEST, INNER = 30, 0.05


def sl_design(n: int) -> dict:
    """Windows and origin count for a series of length ``n``: the sample size is the history at
    the first test origin, ``T0 = n - 30``; the inner loop (their extra 5% of the data for the
    candidates' error estimates) uses the ``round(0.05 * T0)`` origins before each test origin."""
    T0 = n - N_TEST
    inner = int(round(INNER * T0))
    return dict(T0=T0, inner=inner, windows=sl_windows(T0), n_origins=inner + N_TEST)


def sl_tasks(forecaster: str, probs: list[str], n_origins_unused: int, done: set) -> list[tuple]:
    """(forecaster, problem, origin, n_origins, window) for every library window except the
    expanding one (the whole series, ``window == 0``, is fitted here too, since the inner loop
    needs it at origins the window runs did not cover). Only ``y[:cut]`` is used at an origin:
    ``cut = n - n_origins + origin``."""
    out = []
    for p in probs:
        d = sl_design(load(p).size)
        for o in range(d["n_origins"]):
            for w in d["windows"] + [0]:
                if (p, o, w) not in done:
                    out.append((forecaster, p, o, d["n_origins"], w))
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
    args = ap.parse_args()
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
        tasks = sorted(sl_tasks(forecaster, probs, args.origins, done), key=lambda t: -(t[4] or 10**6))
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
        meta[forecaster] = {"command": " ".join(sys.argv), "origins": args.origins, "benchmark": args.benchmark,
                            "deseasonalise": args.deseasonalise, "finished": time.strftime("%c")}
        info.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
