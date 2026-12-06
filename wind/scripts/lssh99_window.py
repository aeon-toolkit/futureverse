"""Statistical forecasters on LSSH-99 fitted to a window of recent history.

Do ARIMA and ETS forecast long series better from the last ``w`` observations
than from the whole series, and can ``w`` be chosen automatically? Same
protocol as ``aaltd_experiments.py`` (one-step forecasts, refitted at each
origin, M4-style deseasonalisation with ``--deseasonalise``), but over the last
``--origins`` (60) points: the first 30 origins are a validation period for
choosing the window, the last 30 are the test origins of the paper's LSSH-99
results. At each origin ``t`` the forecaster is fitted to ``y[t - w:t]`` for
each window ``w`` in ``--windows`` (0: the whole series ``y[:t]``). Windows at
least as long as the available history are skipped, since they equal the whole
series; ``lssh99_window_score.py`` maps them to it.

Output: ``<out>/<forecaster>.csv``, one row per (problem, origin, window);
reruns skip rows already written and retry failed fits.

    PYTHONPATH=<aeon worktree> python scripts/lssh99_window.py --deseasonalise \\
        --forecasters AutoARIMA AutoETS ARIMA ETS --n-jobs 32 \\
        --out /local/ajb2u23/Results/Forecasting/lssh99-window-8585c7bf
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import signal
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
from series_source import load, period_of, problems  # noqa: E402

ORIGINS = 60
WINDOWS = [0, 100, 200, 500, 1000, 2000, 5000]
TASK_TIMEOUT = 3600  # seconds per fit
# forecasters fitted here rather than through horizon's m_comp_experiments
# (not in the aeon it was written for); run with PYTHONPATH on an aeon that has them
LOCAL = {"AutoSARIMA", "TBATS"}
DAILY_CYCLE = {24, 48, 96, 144, 288}  # periods of a daily cycle: TBATS also gets the weekly one (7 m)


def _fit_local(forecaster: str, train: np.ndarray, m: int):
    """Fit ``forecaster`` to ``train`` with seasonal period ``m``; the fields of
    ``m_comp_experiments.fit_forecaster``'s result that this script reads."""
    from types import SimpleNamespace

    if forecaster == "TBATS":
        # statsforecast AutoTBATS (its defaults: Box-Cox, trend, damping chosen by AIC; ARMA
        # errors), on the raw series; periods m and, for a daily cycle, 7 m, each kept only with
        # at least two full cycles in the training data
        from statsforecast.models import AutoTBATS

        seasons = [q for q in ([m, 7 * m] if m in DAILY_CYCLE else [m]) if q > 1 and train.size >= 2 * q]
        try:
            r = AutoTBATS(season_length=seasons or [1]).forecast(y=train, h=1, fitted=True)
        except Exception as e:  # noqa: BLE001
            return SimpleNamespace(status="error", forecast=None, model=None, params={}, residuals=None,
                                   fitted_values=None, fit_stats={}, error=repr(e))
        fv = np.asarray(r["fitted"], dtype=float)
        return SimpleNamespace(status="ok", forecast=np.ravel(r["mean"])[:1],
                               model=f"AutoTBATS{seasons}", params={}, residuals=train - fv,
                               fitted_values=fv, fit_stats={})

    from aeon.forecasting.stats import AutoSARIMA

    f = AutoSARIMA(seasonal_period=max(1, int(m))).fit(train)
    fm = f.final_model_
    return SimpleNamespace(
        status="ok", forecast=np.ravel(f.forecast_)[:1],
        model=f"SARIMA({f.p_},{f.d_},{f.q_})({f.P_},{f.D_},{f.Q_})[{m}]"
              + ("+c" if f.constant_term_ else ""),
        params={}, residuals=getattr(fm, "residuals_", None),
        fitted_values=getattr(fm, "fitted_values_", None),
        fit_stats={"aic": getattr(f, "fit_aic_", np.nan)})


def _insample(res, train: np.ndarray) -> dict:
    """In-sample fit scores over the residuals the fit returned (its last points).

    ``mse`` and ``mae`` are per point, so comparable across window lengths;
    ``rel_mae`` and ``rel_mse`` divide them by the in-sample naive (last value) MAE and
    MSE over the same points, so they are free of the series' local scale
    (1 - ``rel_mse`` is the fit's improvement over naive). ETS models with
    multiplicative error return relative residuals; they are converted to the data's
    units by multiplying by the fitted values. Residuals are in the data's units
    (deseasonalised fits are reseasonalised). The residuals themselves are returned
    under ``resid`` (float32, aligned with the last ``n_resid`` training points) for
    the residual store.
    """
    r = None if res.residuals is None else np.asarray(res.residuals, dtype=float).ravel()
    aic = (res.fit_stats or {}).get("aic", np.nan)
    if r is None or r.size < 2:
        return dict(insample_mse=np.nan, insample_mae=np.nan, insample_rel_mae=np.nan,
                    insample_rel_mse=np.nan, n_resid=0, aic=aic, resid=None)
    if str(res.model).startswith("M") and res.fitted_values is not None:
        fv = np.asarray(res.fitted_values, dtype=float).ravel()
        r = r * fv[-r.size:]
    k = min(r.size, train.size - 1)
    r = r[-k:]
    ok = np.isfinite(r)
    e_naive = np.diff(train[-(k + 1):])[ok]
    rk = r[ok]
    naive_mae, naive_mse = np.mean(np.abs(e_naive)), np.mean(e_naive ** 2)
    mae, mse = float(np.mean(np.abs(rk))), float(np.mean(rk ** 2))
    return dict(insample_mse=mse, insample_mae=mae,
                insample_rel_mae=mae / naive_mae if naive_mae > 0 else np.nan,
                insample_rel_mse=mse / naive_mse if naive_mse > 0 else np.nan,
                n_resid=int(k), aic=aic, resid=r.astype(np.float32))


def append_rows(path: Path, batch: list[dict]) -> None:
    """Append result rows to ``path``; residuals go to ``<path stem>.resid.f32``.

    The residual file is raw float32, one block per row; ``resid_offset`` (in values)
    and ``n_resid`` locate the row's block. Read with ``window_resid.residuals``.
    """
    rpath = path.with_suffix(".resid.f32")
    offset = rpath.stat().st_size // 4 if rpath.exists() else 0
    with open(rpath, "ab") as fh:
        for row in batch:
            r = row.pop("resid", None)
            if r is None or len(r) == 0:
                row["resid_offset"] = -1
                continue
            row["resid_offset"] = offset
            fh.write(np.asarray(r, np.float32).tobytes())
            offset += len(r)
    pd.DataFrame(batch).to_csv(path, mode="a", header=not path.exists(), index=False)


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout


def _one(task):
    """One fit to the window and a one-step forecast; returns a result row."""
    forecaster, problem, origin, n_origins, window = task
    if forecaster not in LOCAL:
        import m_comp_experiments as mc
    y = load(problem)
    m = period_of(problem)
    cut = y.size - n_origins + origin
    train = y[:cut] if window == 0 else y[cut - window:cut]
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(TASK_TIMEOUT)
    start = time.perf_counter()
    try:
        res = (_fit_local(forecaster, train, m) if forecaster in LOCAL
               else mc.fit_forecaster("aeon", forecaster, train, 1, m))
        status = res.status
        pred = float(np.ravel(res.forecast)[0]) if res.forecast is not None else np.nan
        model, error = res.model, getattr(res, "error", None)
        deseason = (res.params or {}).get("deseasonalised")
        fit = _insample(res, train)
    except _Timeout:
        status, pred, model, deseason, error = f"timeout {TASK_TIMEOUT}s", np.nan, None, None, None
        fit = {}
    finally:
        signal.alarm(0)
    return dict(forecaster=forecaster, problem=problem, origin=origin, window=window,
                n_train=train.size, period=m, actual=float(y[cut]),
                naive=float(y[cut - 1]), pred=pred, status=status,
                fit_seconds=time.perf_counter() - start, model=model,
                deseasonalised=deseason, error=str(error)[:300] if error else None, **fit)


def _warm_up(forecasters: list[str], deseasonalise: bool) -> None:
    """Compile each forecaster's numba code in this worker before any timed fit."""
    if deseasonalise:
        os.environ["M_COMP_DESEASONALISE"] = "1"
    rng = np.random.default_rng(0)
    for period in (1, 12):
        y = 100 + np.cumsum(rng.normal(size=120)) + (
            5 * np.sin(np.arange(120) * 2 * np.pi / period) if period > 1 else 0)
        for f in forecasters:
            if f in LOCAL:
                _fit_local(f, y, period)
            else:
                import m_comp_experiments as mc

                mc.fit_forecaster("aeon", f, y, 1, period)


def tasks_for(forecaster: str, probs: list[str], n_origins: int, windows: list[int],
              done: set, first_origin: int = 0) -> list[tuple]:
    out = []
    for p in probs:
        n = load(p).size
        for o in range(first_origin, n_origins):
            cut = n - n_origins + o
            for w in windows:
                if w and w >= cut:
                    continue  # the whole series
                if (p, o, w) not in done:
                    out.append((forecaster, p, o, n_origins, w))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--forecasters", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--origins", type=int, default=ORIGINS)
    parser.add_argument("--first-origin", type=int, default=0,
                        help="fit origins first..origins-1 only (30: the test origins; SAIL needs no "
                             "validation origins)")
    parser.add_argument("--windows", type=int, nargs="+", default=WINDOWS,
                        help="training window lengths; 0 is the whole series")
    parser.add_argument("--problems", nargs="*", help="default: all problems of the benchmark")
    parser.add_argument("--problems-file", type=Path,
                        help="file of problem names, one per line (names may contain spaces)")
    parser.add_argument("--benchmark", choices=["lssh99", "m4long", "sim", "elecd", "giftsub", "fevsub"], default="lssh99",
                        help="series collection (series_source.py); m4long: long M4 series")
    parser.add_argument("--deseasonalise", action="store_true",
                        help="M4-style deseasonalisation for the non-seasonal forecasters")
    args = parser.parse_args()
    os.environ["WINDOW_BENCHMARK"] = args.benchmark  # read by spawned workers too
    if args.deseasonalise:
        os.environ["M_COMP_DESEASONALISE"] = "1"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.problems_file:
        args.problems = [p for p in args.problems_file.read_text().splitlines() if p]
    probs = sorted(args.problems or problems(), key=lambda p: -load(p).size)

    try:
        import m_comp_experiments as mc

        aeon = mc._aeon_info() if hasattr(mc, "_aeon_info") else None
    except Exception as e:  # e.g. horizon's runner and this aeon disagree
        import aeon as _aeon

        aeon = {"path": str(Path(_aeon.__file__).parent), "version": _aeon.__version__,
                "m_comp_experiments": repr(e)[:200]}
    print("aeon", json.dumps(aeon, default=str), flush=True)
    for forecaster in args.forecasters:
        path = args.out / f"{forecaster}.csv"
        done = set()
        if path.exists():
            prev = pd.read_csv(path)
            prev = prev[prev.status == "ok"]
            done = set(zip(prev.problem, prev.origin, prev.window))
        tasks = tasks_for(forecaster, probs, args.origins, args.windows, done, args.first_origin)
        # longest training sets first, so slow fits do not straggle at the end
        tasks.sort(key=lambda t: -(t[4] or 10**6))
        print(f"=== {forecaster}: {len(tasks)} fits to run ({len(done)} done) "
              f"{time.strftime('%c')}", flush=True)
        if not tasks:
            continue
        with ProcessPoolExecutor(args.n_jobs, mp_context=mp.get_context("spawn"),
                                 initializer=_warm_up,
                                 initargs=([forecaster], args.deseasonalise)) as pool:
            batch, j = [], 0
            for fut in as_completed([pool.submit(_one, t) for t in tasks]):
                batch.append(fut.result())
                j += 1
                if len(batch) >= 200:
                    append_rows(path, batch)
                    batch = []
                if j % 5000 == 0:
                    print(f"  {forecaster} {j}/{len(tasks)} {time.strftime('%c')}", flush=True)
            if batch:
                append_rows(path, batch)
        df = pd.read_csv(path)
        print(f"=== {forecaster} done: {len(df)} rows, {(df.status != 'ok').sum()} not ok "
              f"{time.strftime('%c')}", flush=True)
        info = args.out / "run_info.json"
        meta = json.loads(info.read_text()) if info.exists() else {}
        meta[forecaster] = {"command": " ".join(sys.argv), "aeon": aeon,
                            "origins": args.origins, "windows": args.windows,
                            "benchmark": args.benchmark,
                            "deseasonalise": args.deseasonalise,
                            "finished": time.strftime("%c")}
        info.write_text(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
