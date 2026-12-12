"""Training-fit statistics from the residual store of the window runs.

``lssh99_window.py`` writes, per forecaster, ``<name>.csv`` (one row per fit) and
``<name>.resid.f32`` (raw float32: each fit's in-sample one-step residuals, in data
units, aligned with the last ``n_resid`` points of its training data; the row's
``resid_offset`` locates the block, -1 when the fit returned none).

A statistic is a function ``stat(r, e) -> float`` of the residuals ``r`` and the naive
(last value) in-sample errors ``e`` over the same points, lower is better. Add one by
adding it to ``STATS``. ``fit_stats`` computes the chosen statistics for every fit of
a forecaster and caches them in ``<name>.trainstats.csv`` (recomputed for statistics
not yet in the cache).

Residuals are full-sample fits' one-step errors (parameters estimated on all the
training data), except TVP and TVPDiff, whose are the Kalman filter's sequential
one-step errors (coefficients from earlier points only, the first ``window`` dropped).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


def _rel(num, den):
    return num / den if den > 0 else np.nan


def _tail(k, f):
    return lambda r, e: f(r[-k:], e[-k:])


def _mse(r, e):
    return float(np.mean(r ** 2))


def _mae(r, e):
    return float(np.mean(np.abs(r)))


def _rel_mse(r, e):
    return _rel(np.mean(r ** 2), np.mean(e ** 2))


def _rel_mae(r, e):
    return _rel(np.mean(np.abs(r)), np.mean(np.abs(e)))


STATS = {
    "mse": _mse,
    "mae": _mae,
    "rel_mse": _rel_mse,            # 1 - rel_mse: fit improvement over naive
    "rel_mae": _rel_mae,
    "rel_mse_last200": _tail(200, _rel_mse),
    "rel_mse_last50": _tail(50, _rel_mse),
    "rel_mse_last10": _tail(10, _rel_mse),     # lookback sensitivity of SAIL (paper/sail_sensitivity.py)
    "rel_mse_last25": _tail(25, _rel_mse),
    "rel_mse_last100": _tail(100, _rel_mse),
    "mse_last200": _tail(200, _mse),
    "mse_last50": _tail(50, _mse),
}


def residual_blocks(store: Path, name: str):
    """(rows, reader): the run's rows and ``reader(i)`` -> residuals of row i (or None)."""
    rows = pd.read_csv(store / f"{name}.csv")
    data = np.fromfile(store / f"{name}.resid.f32", dtype=np.float32)
    off, n = rows.resid_offset.to_numpy(), rows.n_resid.to_numpy()

    def reader(i):
        return None if off[i] < 0 else data[off[i]: off[i] + n[i]].astype(np.float64)

    return rows, reader


def fit_stats(store: Path, name: str, stats: list[str], n_origins: int = 60) -> pd.DataFrame:
    """Per fit (problem, origin, window): the chosen statistics, cached."""
    from series_source import load

    cache = store / f"{name}.trainstats.csv"
    rows, reader = residual_blocks(store, name)
    have = pd.read_csv(cache) if cache.exists() else None
    if have is not None and len(have) != len(rows):   # the run has grown: start again
        have = None
    todo = [s for s in stats if have is None or s not in have.columns]
    if not todo:
        return have
    series, out = {}, {s: np.full(len(rows), np.nan) for s in todo}
    for i, (p, o, w, st) in enumerate(zip(rows.problem, rows.origin, rows.window, rows.status)):
        r = reader(i) if st == "ok" else None
        if r is None or r.size < 2:
            continue
        y = series.get(p)
        if y is None:
            y = series[p] = load(p)
        cut = y.size - n_origins + o
        train = y[:cut] if w == 0 else y[cut - w: cut]
        e = np.diff(train[-(r.size + 1):])
        ok = np.isfinite(r)
        r, e = r[ok], e[ok]
        if r.size < 2:
            continue
        for s in todo:
            out[s][i] = STATS[s](r, e)
    new = rows[["problem", "origin", "window"]].assign(**out)
    if have is not None:
        new = have.merge(new, on=["problem", "origin", "window"], how="outer")
    tmp = cache.with_suffix(f".tmp{os.getpid()}")
    new.to_csv(tmp, index=False)
    tmp.replace(cache)
    return new
