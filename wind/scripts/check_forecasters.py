"""Check the aeon window forecasters (branch ajb/window-forecasters) against the stored runs.

Reproduction code, not polished. Run with an aeon at the benchmark commit 8585c7bf plus the new
files (``aeon/forecasting/windows``, ``ensembles/_bagged.py``, ``stats/_mstl.py``) copied in, so
the base forecasters are numerically those of the experiments:

    PYTHONPATH=<8585c7bf + new files> python scripts/check_forecasters.py

The base forecaster is ``m_comp_experiments.fit_forecaster`` (with M4-style deseasonalisation, as
in the runs) wrapped as an aeon forecaster. For each method the new class's forecast at an origin
is compared with the value rebuilt from the stored per-window fits. P-T and the super learner fix
their design at the first test origin T0 in the runs, so they are checked there only.
Bagged ETS draws its bootstrap differently (one generator per forecaster rather than one per
member), so it is not checked number for number.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(var, "1")
os.environ["WINDOW_BENCHMARK"] = "lssh99"
os.environ["M_COMP_DESEASONALISE"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import m_comp_experiments as mc  # noqa: E402
from ar_methods import deseasonalise  # noqa: E402
from avew import wind_window_count  # noqa: E402
from series_source import load, period_of  # noqa: E402

from aeon.base._base import _clone_estimator  # noqa: E402
from aeon.forecasting.base import BaseForecaster, IterativeForecastingMixin  # noqa: E402
from aeon.forecasting.stats import MSTLForecaster  # noqa: E402
from aeon.forecasting.windows import (  # noqa: E402
    AveWForecaster,
    ClarkMcCrackenForecaster,
    GKPForecaster,
    InoueJinRossiForecaster,
    PesaranTimmermannForecaster,
    SuperLearnerWindowForecaster,
    WINDForecaster,
)

RES = Path("/local/ajb2u23/Results/Forecasting")
HERE = Path(__file__).parents[1]
ROWS = []


class MC(BaseForecaster, IterativeForecastingMixin):
    """``m_comp_experiments.fit_forecaster`` as an aeon forecaster (one-step; predict ignores y)."""

    _tags = {"capability:horizon": False}

    def __init__(self, name="AutoETS", period=1):
        self.name, self.period = name, period
        super().__init__(horizon=1, axis=1)

    def _fit(self, y, exog=None):
        res = mc.fit_forecaster("aeon", self.name, np.asarray(y, float).ravel(), 1, self.period)
        if res.forecast is None:
            raise RuntimeError(res.error)
        self.f_ = float(np.ravel(res.forecast)[0])
        return self

    def _predict(self, y, exog=None):
        return self.f_


class Deseason(BaseForecaster, IterativeForecastingMixin):
    """The AR runs' deseasonalisation (once per origin) around a forecaster."""

    _tags = {"capability:horizon": False}

    def __init__(self, forecaster=None, period=1):
        self.forecaster, self.period = forecaster, period
        super().__init__(horizon=1, axis=1)

    def _fit(self, y, exog=None):
        self.z_, self.restore_ = deseasonalise(np.asarray(y, float).ravel(), self.period)
        self.f_ = _clone_estimator(self.forecaster).fit(self.z_)
        return self

    def _predict(self, y, exog=None):
        return float(self.restore_(self.f_.predict(self.z_)))


def record(method, problem, origin, new, old, secs):
    rel = abs(new - old) / max(abs(old), 1e-12)
    ROWS.append(dict(method=method, problem=problem, origin=origin, new=new, stored=old,
                     rel_diff=rel, seconds=round(secs, 1)))
    print(f"{method:28s} {problem[:40]:40s} o={origin:<5d} new={new:.8g} stored={old:.8g} "
          f"rel={rel:.1e} ({secs:.0f}s)", flush=True)


def check_wind_avew(f, problems, origins):
    w = pd.read_csv(RES / f"lssh99-window-fitstats-8585c7bf/{f}.csv",
                    usecols=["problem", "origin", "window", "n_train", "pred", "status"])
    av = pd.read_csv(HERE / f"results/aeon-8585c7bf/alternatives/lssh99/avew_predictions_{f}.csv")
    for p in problems:
        y, m = load(p), period_of(p)
        for o in origins:
            T = y.size - 60 + o
            g = w[(w.problem == p) & (w.origin == o)]
            t = time.time()
            new = WINDForecaster(MC(f, m)).forecast(y[:T])
            record(f"WIND {f}", p, o, new, float(np.median(g.pred.dropna())), time.time() - t)
            t = time.time()
            new = AveWForecaster(MC(f, m), m=wind_window_count(T), w_min=0.1).forecast(y[:T])
            old = float(av[(av.problem == p) & (av.origin == o)].pred.iloc[0])
            record(f"AveW {f}", p, o, new, old, time.time() - t)


def check_ar(problems):
    ar = pd.read_csv(RES / "lssh99-alternatives-8585c7bf/ar/AR.csv")
    for p in problems:
        y, m = load(p), period_of(p)
        r = ar[(ar.problem == p) & (ar.origin == 30)].iloc[0]  # first test origin: T = T0
        T, k = int(r["T"]), int(r["p"])
        ns = wind_window_count(T)
        for name, est, col in [
            ("IJR", InoueJinRossiForecaster(p=k, n_starts=ns), "ijr"),
            ("CM optimal", ClarkMcCrackenForecaster(p=k), "cm_opt"),
            ("CM shrinkage", ClarkMcCrackenForecaster(p=k, method="shrinkage"), "cm_shrink"),
            ("GKP exponential", GKPForecaster(), "gkp_ewma"),
            ("GKP rolling", GKPForecaster(kernel="rolling"), "gkp_rolling"),
        ]:
            t = time.time()
            new = Deseason(est, m).forecast(y[:T])
            record(f"AR {name}", p, 30, new, float(r[col]), time.time() - t)


def check_pt(f, problem):
    import json

    base = RES / "lssh99-alternatives-8585c7bf/pt"
    ds = json.loads((base / "design.json").read_text())[problem]
    d = pd.read_csv(base / f"{f}.csv", usecols=["problem", "origin", "window", "pred"])
    d = d[d.problem == problem]
    y, m = load(problem), period_of(problem)
    n, n0, omt, T0 = y.size, ds["n_origins"], ds["omega_t"], ds["T0"]
    d = d.assign(cut=n - n0 + d.origin)
    d = d.assign(start=np.where(d.window == 0, 0, d.cut - d.window))
    P = d.pivot_table(index="cut", columns="start", values="pred")
    msfe = ((P.loc[T0 - omt:T0 - 1].sub(y[T0 - omt:T0], axis=0)) ** 2).mean()
    old_cv = float(P.loc[T0, msfe.idxmin()])
    old_w = float((P.loc[T0] / msfe).sum() / (1 / msfe).sum())
    for method, old in (("cv", old_cv), ("weighted", old_w)):
        t = time.time()
        est = PesaranTimmermannForecaster(MC(f, m), method=method, n_starts=wind_window_count(T0))
        record(f"P-T {method} {f}", problem, 30, est.forecast(y[:T0]), old, time.time() - t)


def check_sl(f, problem):
    s = pd.read_csv(HERE / f"results/aeon-8585c7bf/alternatives/lssh99/sl_predictions_{f}.csv")
    s = s[s.problem == problem]
    first = s[s.origin == s.origin.min()].iloc[0]
    y, m = load(problem), period_of(problem)
    T0 = y.size - 30
    for method, col in (("discrete", "dsl"), ("ensemble", "esl")):
        t = time.time()
        new = SuperLearnerWindowForecaster(MC(f, m), method=method).forecast(y[:T0])
        record(f"SL {method} {f}", problem, int(first.origin), new, float(first[col]), time.time() - t)


def check_mstl(problem, origin):
    from mstl_scum import PERIODS

    v = pd.read_csv(RES / "lssh99-mstl-scum-v2-8585c7bf/MSTL-SCUM.csv")
    g = v[(v.problem == problem) & (v.origin == origin)]
    y, m = load(problem), period_of(problem)
    T = y.size - 60 + origin
    t = time.time()
    new = MSTLForecaster(MC("SCUM", 1), periods=PERIODS[m]).forecast(y[:T])
    record("MSTL-SCUM", problem, origin, new, float(g[g.window == 0].pred.iloc[0]), time.time() - t)
    t = time.time()
    new = MSTLForecaster(WINDForecaster(MC("SCUM", 1)), periods=PERIODS[m]).forecast(y[:T])
    record("WIND-MSTL-SCUM", problem, origin, new, float(np.median(g.pred)), time.time() - t)


def main():
    short, mid, long_ = "m4_hourly_dataset_T170", "m4_monthly_dataset_T27138", \
        "australian_electricity_demand_dataset_T1"
    check_wind_avew("AutoETS", [short, mid, long_], [30, 59])
    check_wind_avew("SCUM", [short], [59])
    check_ar([short, mid, long_])
    check_mstl(short, 59)
    check_sl("AutoETS", short)
    check_pt("AutoETS", short)
    out = HERE / "results/aeon-8585c7bf/forecaster-check"
    out.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(ROWS)
    d.to_csv(out / "check.csv", index=False)
    print(d.groupby("method").rel_diff.max().to_string())


if __name__ == "__main__":
    main()
