"""Seasonal period estimators compared on how often they recover the known period.

- ``aeon``: aeon ``calc_seasonal_period`` (first local ACF peak above the mean ACF,
  raw series, lags 1..24, the last lag never considered);
- ``aeon_fixed``: the same with the endpoint included and lags up to min(n // 3, 400);
- ``acf_diff``: largest local ACF peak of the first differences above 2 / sqrt(n),
  lags 2..min(n // 3, 400) (used in ``scum_period.py``);
- ``acf_diff_h``: as ``acf_diff``, plus a significance band from Bartlett's
  formula and a harmonic rule: if a divisor of the chosen lag also has a peak at
  least ``ratio`` times as high, take the smallest such divisor (so 24 rather
  than 48 or 168, 12 rather than 24); and a seasonal-strength check: the peak
  must exceed ``min_r`` (0.2), which removes weak spurious peaks in random walks.

Truth: M4 nominal periods for quarterly (4), monthly (12) and hourly (24) and the
Monash periods of LSSH-99 (7, 12, 24, 48, 52, 144, 1440). A series whose true
period is not visible in the data counts as a miss for every estimator, so the
rates compare estimators rather than measure absolute accuracy.

    python scripts/period_estimators.py --out results/aeon-8585c7bf/period-estimators
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))


def acf(x, max_lag):
    x = x - x.mean()
    d = np.dot(x, x)
    if d == 0:
        return np.zeros(max_lag)
    return np.array([np.dot(x[k:], x[:-k]) / d for k in range(1, max_lag + 1)])


def peaks(r):
    """Lags k (r[k-1]) that are local maxima, k >= 2."""
    return [k for k in range(2, len(r)) if r[k - 1] > r[k - 2] and r[k - 1] >= r[k]]


def aeon(y):
    from aeon.forecasting.utils._seasonality import calc_seasonal_period
    return int(calc_seasonal_period(np.asarray(y, float)))


def aeon_fixed(y, cap=400):
    m = min(y.size // 3, cap)
    if m < 3:
        return 1
    r = np.r_[1.0, acf(y, m), -np.inf]
    mean = r[:-1].mean()
    for i in range(1, m + 1):
        if r[i] >= r[i - 1] and r[i] >= r[i + 1] and r[i] > mean:
            return i
    return 1


def acf_diff(y, cap=400):
    dx = np.diff(y)
    m = min(y.size // 3, cap)
    if m < 3:
        return 1
    r = acf(dx, m)
    band = 2 / np.sqrt(dx.size)
    cand = [k for k in peaks(r) if r[k - 1] > band]
    return max(cand, key=lambda k: r[k - 1]) if cand else 1


def acf_diff_h(y, cap=400, ratio=0.8, min_r=0.2):
    dx = np.diff(y)
    m = min(y.size // 3, cap)
    if m < 3:
        return 1
    r = acf(dx, m)
    n = dx.size
    # Bartlett standard error at lag k: sqrt((1 + 2 sum_{j<k} r_j^2) / n)
    se = np.sqrt((1 + 2 * np.r_[0, np.cumsum(r[:-1] ** 2)]) / n)
    cand = [k for k in peaks(r) if r[k - 1] > max(1.96 * se[k - 1], min_r)]
    if not cand:
        return 1
    best = max(cand, key=lambda k: r[k - 1])
    for k in sorted(cand):
        if best % k == 0 and r[k - 1] >= ratio * r[best - 1]:
            return k
    return best


ESTIMATORS = {"aeon": aeon, "aeon_fixed": aeon_fixed, "acf_diff": acf_diff, "acf_diff_h": acf_diff_h}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--m4-sample", type=int, default=3000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from m4_score import read_tsf_train
    from aaltd_experiments import load, period_of, problems
    data = []
    rng = np.random.default_rng(0)
    for f, p in [("quarterly", 4), ("monthly", 12), ("hourly", 24), ("yearly", 1), ("daily", 1)]:
        s = read_tsf_train(f)
        ids = list(s) if len(s) <= args.m4_sample else list(rng.choice(sorted(s), args.m4_sample, replace=False))
        data += [(f"M4 {f}", i, s[i], p) for i in ids]
    data += [("LSSH-99", pr, load(pr), period_of(pr)) for pr in problems()]
    rows = []
    for grp, i, y, p in data:
        r = dict(group=grp, id=i, truth=p)
        for k, fn in ESTIMATORS.items():
            r[k] = fn(np.asarray(y, float))
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(args.out / "estimates.csv", index=False)
    ok = d[list(ESTIMATORS)].eq(d.truth, axis=0)
    # LSSH-99 also by period
    d["group2"] = np.where(d.group == "LSSH-99", "LSSH-99 m=" + d.truth.astype(str), d.group)
    tab = ok.groupby(d.group2).mean().round(3)
    tab.insert(0, "n", d.groupby("group2").size())
    tab.to_csv(args.out / "recovery.csv")
    pd.set_option("display.width", 200)
    print("== share of series where the estimate equals the known period\n", tab.to_string())


if __name__ == "__main__":
    main()
