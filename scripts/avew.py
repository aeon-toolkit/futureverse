"""AveW: forecast averaging across estimation windows (Pesaran and Pick, 2011).

Pesaran, M. H. and Pick, A. (2011). Forecast combination across estimation windows.
Journal of Business & Economic Statistics 29(2), 307-318.

Published algorithm (their Section 2, equation 2). With ``T`` observations available at
the forecast origin, fit the model to the last ``W_i = w_i * T`` observations for

    w_i = w_min + (i - 1) / (m - 1) * (1 - w_min),   i = 1, ..., m,

so the windows are equally spaced from ``w_min * T`` to the whole sample (``w_m = 1``),
and forecast with the equal-weight (arithmetic) mean of the ``m`` window forecasts.
``m`` is free in the paper ("can be kept fixed as T changes or can be allowed to
increase with T"); their application uses m = 10, their theory mostly every window.

Our transfer to automatic statistical forecasters (documented in the methods report):

- ``m``: the number of windows WIND fits at the same origin (the grid windows shorter
  than the history, plus the whole series), so AveW and WIND pool the same number of
  forecasts and differ only in which windows and how they are combined.
- ``w_min = 0.1``: the ratio in their rolling application (W_min = 15 of 156 weeks).
  Their expanding application uses an absolute W_min = 15, which is too short for the
  seasonal forecasters on most of our series.
- "AveW-Expanding": the windows are taken within the whole available history. Their
  "AveW-Rolling" (sub-windows within a rolling outer window of three years) is not used
  here: three years exceeds every sub-daily series and is shorter than the seasonal
  forecasters need on the monthly series.
- the base forecaster is unchanged (including automatic model selection and M4-style
  deseasonalisation inside each window), as for WIND.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

W_MIN = 0.1
WIND_GRID = (50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 7500)


def wind_window_count(T: int, grid=WIND_GRID) -> int:
    """Number of forecasts WIND pools with ``T`` observations: grid windows shorter
    than the history, plus the whole series."""
    return sum(1 for w in grid if w < T) + 1


def avew_windows(T: int, m: int, w_min: float = W_MIN) -> list[int]:
    """Window lengths of AveW (equation 2), shortest first; the last is ``T`` (the whole
    sample). Lengths are rounded to the nearest observation."""
    if T < 1 or m < 1 or not 0 < w_min <= 1:
        raise ValueError("need T >= 1, m >= 1 and 0 < w_min <= 1")
    if m == 1:
        return [T]
    w = w_min + np.arange(m) / (m - 1) * (1 - w_min)
    out = [max(1, int(round(f * T))) for f in w]
    out[-1] = T
    return out


def avew_windows_abs(T: int, m: int, w0: int = 15) -> list[int]:
    """AveW windows with an absolute minimum window ``w0`` (their expanding application,
    W_min = 15): equation 2 with w_min = w0 / T."""
    return avew_windows(T, m, min(1.0, w0 / T))


class AveW:
    """Wrap a forecaster with ``fit(y)`` and a one-step ``forecast_``-style output.

    ``forecaster`` must provide ``fit(y)`` and ``predict()``/``forecast_`` returning the
    one-step forecast; each window gets a fresh deep copy. ``m=None`` uses the WIND
    window count at the origin.
    """

    def __init__(self, forecaster, m: int | None = None, w_min: float = W_MIN):
        self.forecaster = forecaster
        self.m = m
        self.w_min = w_min

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        T = y.size
        m = self.m if self.m is not None else wind_window_count(T)
        self.windows_ = avew_windows(T, m, self.w_min)
        self.forecasts_ = []
        for W in self.windows_:
            f = deepcopy(self.forecaster).fit(y[T - W:])
            self.forecasts_.append(float(np.ravel(f.forecast_)[0]))
        self.forecast_ = float(np.mean(self.forecasts_))
        return self
