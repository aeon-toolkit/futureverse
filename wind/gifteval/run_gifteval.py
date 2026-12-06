"""Run an aeon forecaster on GIFT-Eval and score it with GIFT-Eval's own evaluation.

Follows the reference notebook (``notebooks/naive.ipynb`` in the GIFT-Eval repo):
the same 97 configurations (``configs.py``), ``gift_eval.data.Dataset`` for the
splits and rolling test windows, ``get_seasonality(freq)`` for the season length,
GluonTS ``evaluate_model`` with the same metrics, ``axis=None``,
``mask_invalid_label=True``, ``allow_nan_forecast=False``, and the same CSV
columns (``all_results.csv``). Missing values in the history are filled by last
value (``LastValueImputation``, as the statistical baselines do); a forecast
that fails or contains NaN falls back to seasonal naive (as the baselines'
statsforecast fallback), and the number of fallbacks is logged.

Models:
- ``scum``: ``aeon.forecasting.stats.SCUM(season_length=m)``, the median of
  AutoETS, AutoCES, AutoARIMA and DOTM, whole history, point forecast;
- ``snaive``: seasonal naive, to check the pipeline against GIFT-Eval's
  published ``Seasonal_Naive`` results.

Point forecasts only: every quantile is set to the point forecast, so the
quantile loss (CRPS column) reduces to ND and MSIS is not meaningful.

Forecasts are computed in parallel over the instances of a configuration and
also saved (``forecasts/<config>.npz``) for rescoring.

    GIFT_EVAL=/local/ajb2u23/Data/Forecasting/gift-eval PYTHONPATH=<aeon worktree> \\
    /local/ajb2u23/venv/gifteval/bin/python gifteval/run_gifteval.py --model scum --n-jobs 60 \\
        --out /local/ajb2u23/Results/Forecasting/gifteval-scum-8585c7bf
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(var, "1")
os.environ.setdefault("GIFT_EVAL", "/local/ajb2u23/Data/Forecasting/gift-eval")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from configs import config_name, configs  # noqa: E402

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
HEADER = ["dataset", "model", "eval_metrics/MSE[mean]", "eval_metrics/MSE[0.5]", "eval_metrics/MAE[0.5]",
          "eval_metrics/MASE[0.5]", "eval_metrics/MAPE[0.5]", "eval_metrics/sMAPE[0.5]", "eval_metrics/MSIS",
          "eval_metrics/RMSE[mean]", "eval_metrics/NRMSE[mean]", "eval_metrics/ND[0.5]",
          "eval_metrics/mean_weighted_sum_quantile_loss", "domain", "num_variates"]
KEYS = ["MSE[mean]", "MSE[0.5]", "MAE[0.5]", "MASE[0.5]", "MAPE[0.5]", "sMAPE[0.5]", "MSIS", "RMSE[mean]",
        "NRMSE[mean]", "ND[0.5]", "mean_weighted_sum_quantile_loss"]
PROPS = Path.home() / "Code/gift-eval/notebooks/dataset_properties.json"


def snaive(y: np.ndarray, h: int, m: int) -> np.ndarray:
    m = m if y.size >= m else 1
    return np.resize(y[-m:], h) if m > 1 else np.repeat(y[-1], h)


def impute(y: np.ndarray) -> np.ndarray:
    """Last value carried forward; leading NaNs take the first observed value (GluonTS LastValueImputation)."""
    if not np.isnan(y).any():
        return y
    y = y.copy()
    first = np.flatnonzero(~np.isnan(y))
    if first.size == 0:  # nothing observed: zeros
        return np.zeros_like(y)
    y[: first[0]] = y[first[0]]
    for i in range(1, y.size):
        if np.isnan(y[i]):
            y[i] = y[i - 1]
    return y


def one(task):
    model, y, h, m = task
    t0 = time.perf_counter()
    fallback = False
    try:
        y = impute(np.asarray(y, float))
        if model == "snaive":
            f = snaive(y, h, m)
        else:
            from aeon.forecasting.stats import SCUM

            f = np.asarray(SCUM(season_length=max(1, int(m))).iterative_forecast(y, h), float)
        if f.shape != (h,) or not np.isfinite(f).all():
            raise ValueError("bad forecast")
    except Exception:  # noqa: BLE001
        y = np.nan_to_num(np.asarray(y, float))
        f, fallback = snaive(y, h, m), True
    return f, fallback, time.perf_counter() - t0


class PrecomputedPredictor:
    """GluonTS-style predictor: forecasts every input in parallel, then yields QuantileForecasts."""

    def __init__(self, model, h, m, n_jobs):
        self.model, self.prediction_length, self.m, self.n_jobs = model, h, m, n_jobs
        self.points, self.fallbacks, self.seconds = None, 0, 0.0

    def predict(self, dataset, **kwargs):
        from gluonts.dataset.util import forecast_start
        from gluonts.model.forecast import QuantileForecast

        entries = list(dataset)
        tasks = [(self.model, e["target"], self.prediction_length, self.m) for e in entries]
        chunk = max(1, len(tasks) // (self.n_jobs * 8))
        with ProcessPoolExecutor(self.n_jobs) as ex:
            res = list(ex.map(one, tasks, chunksize=chunk))
        self.points = np.stack([r[0] for r in res])
        self.fallbacks = int(sum(r[1] for r in res))
        self.seconds = float(sum(r[2] for r in res))
        keys = ["mean"] + [str(q) for q in QUANTILES]
        for e, (f, _, _) in zip(entries, res):
            yield QuantileForecast(forecast_arrays=np.tile(f, (len(keys), 1)), forecast_keys=keys,
                                   start_date=forecast_start(e), item_id=e.get("item_id"))


def main():
    from gift_eval.data import Dataset
    from gluonts.ev.metrics import (MAE, MAPE, MASE, MSE, MSIS, ND, NRMSE, RMSE, SMAPE,
                                    MeanWeightedSumQuantileLoss)
    from gluonts.model import evaluate_model
    from gluonts.time_feature import get_seasonality

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=["scum", "snaive"], required=True)
    ap.add_argument("--configs", nargs="*", help="e.g. m4_weekly/short; default all 97")
    ap.add_argument("--skip", nargs="*", default=[], help="configurations to leave out")
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "forecasts").mkdir(exist_ok=True)
    props = json.load(open(PROPS))
    metrics = [MSE(forecast_type="mean"), MSE(forecast_type=0.5), MAE(), MASE(), MAPE(), SMAPE(), MSIS(), RMSE(),
               NRMSE(), ND(), MeanWeightedSumQuantileLoss(quantile_levels=QUANTILES)]
    path = args.out / "all_results.csv"
    done = set()
    if path.exists():
        with open(path) as fh:
            done = {r["dataset"] for r in csv.DictReader(fh)}
    else:
        with open(path, "w", newline="") as fh:
            csv.writer(fh).writerow(HEADER)
    label = {"scum": "SCUM", "snaive": "seasonal_naive"}[args.model]
    for name, term in configs():
        cfg, key = config_name(name, term, props)
        if (args.configs and f"{name}/{term}" not in args.configs) or f"{name}/{term}" in args.skip or cfg in done:
            continue
        t0 = time.time()
        uni = Dataset(name=name, term=term, to_univariate=False).target_dim != 1
        ds = Dataset(name=name, term=term, to_univariate=uni)
        m = get_seasonality(ds.freq)
        pred = PrecomputedPredictor(args.model, ds.prediction_length, m, args.n_jobs)
        res = evaluate_model(pred, test_data=ds.test_data, metrics=metrics, batch_size=512, axis=None,
                             mask_invalid_label=True, allow_nan_forecast=False, seasonality=m)
        with open(path, "a", newline="") as fh:
            csv.writer(fh).writerow([cfg, label] + [res[k][0] for k in KEYS]
                                    + [props[key]["domain"], props[key]["num_variates"]])
        np.savez_compressed(args.out / "forecasts" / (cfg.replace("/", "__") + ".npz"), points=pred.points)
        with open(args.out / "log.csv", "a") as fh:
            fh.write(f"{cfg},{len(pred.points)},{pred.fallbacks},{pred.seconds:.1f},{time.time() - t0:.1f}\n")
        print(f"{cfg}: {len(pred.points)} instances, {pred.fallbacks} fallbacks, MASE {res['MASE[0.5]'][0]:.3f}, "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
