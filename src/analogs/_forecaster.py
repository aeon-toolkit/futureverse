"""The analog forecaster: an aeon forecaster that averages what followed the best-matching windows of an archive."""

import warnings

import numpy as np
from aeon.forecasting.base import (
    BaseForecaster,
    DirectForecastingMixin,
    IterativeForecastingMixin,
    SeriesToSeriesForecastingMixin,
)
from aeon.similarity_search.subsequence import MASS
from aeon.utils.numba.general import AEON_NUMBA_STD_THRESHOLD
from numpy.lib.stride_tricks import sliding_window_view

from analogs._band import central_range, conformal_quantile
from analogs._search import MaskedMASS, check_weights

BLOWUP = 1e3   # a continuation this many of its window's stds from that window's mean: the window is nearly flat


def _warn_if_blown_up(z):
    """Warn if a continuation in window units, z = (c - mu_w) / sd_w, reaches BLOWUP."""
    peak = np.abs(z).max(initial=0.0)
    if peak >= BLOWUP:
        warnings.warn(f"a match's continuation is {peak:.3g} of its window's standard deviations away from that "
                      "window's mean, and the forecast is put that many of the query's standard deviations away from "
                      "the query's level: the window is nearly flat, so its shape is probably noise. Raise min_std "
                      "to leave such windows out.", RuntimeWarning, stacklevel=3)


def _check_weights_option(weights):
    """Raise a ValueError unless weights is "uniform" or "distance"."""
    if not (isinstance(weights, str) and weights in ("uniform", "distance")):
        raise ValueError(f'weights must be "uniform" or "distance", got {weights!r}')


def _neighbour_weights(d2):
    """(n_matches,) weights summing to 1 from the squared distances d2: 1 / sqrt(d2), normalised.

    Exact matches (d2 <= AEON_NUMBA_STD_THRESHOLD, MASS's float noise) share the weight and the others get none, as in
    scikit-learn's KNeighborsRegressor(weights="distance")."""
    d2 = np.maximum(np.asarray(d2, float), 0.0)
    exact = d2 <= AEON_NUMBA_STD_THRESHOLD
    w = exact.astype(float) if exact.any() else 1 / np.sqrt(d2)
    return w / w.sum()


class AnalogForecaster(
    BaseForecaster, SeriesToSeriesForecastingMixin, IterativeForecastingMixin, DirectForecastingMixin
):
    """Analog (k-nearest-window) forecaster built on aeon's MASS.

    Forecasts the mean (weighted as `weights`) of what followed the k archive windows closest to the last `window`
    values of y.

    Parameters
    ----------
    window : int, default=48
        Length of the matched windows.
    k : int, default=20
        Number of matches averaged.
    horizon : int, default=24
        Length of each continuation, and the longest `series_to_series_forecast`. `predict` gives the value
        `horizon` steps ahead.
    normalize : bool, default=True
        Match z-normalised windows and rescale each continuation to the query's mean and std.
    database : array (n_series, [n_channels,] n_timepoints), default=None
        The archive. If None, the series passed to `fit`.
    database_exog : array (n_series, [n_exog,] n_timepoints), default=None
        Future covariates of `database`.
    min_std : float, default=AEON_NUMBA_STD_THRESHOLD
        With normalize=True, windows with std <= min_std in a target channel are never matched.
    target : int, list of int or "all", default=0
        Channel(s) to forecast. An int gives univariate outputs.
    channel_weights : array (n_channels,), default=None
        Weight of each channel in the window distance. None: all 1.
    exog_weights : array (n_exog,), default=None
        Weight of each future covariate in the distance. None: all 1.
    weights : {"uniform", "distance"}, default="uniform"
        Weight of each match in the mean. "uniform": equal weights. "distance": 1 / d, d the match's Euclidean
        distance (window plus covariates), as scikit-learn's KNeighborsRegressor(weights="distance") and tsfknn's
        cf="weighted"; exact matches share the weight. The band is unweighted.

    Notes
    -----
    - Distance: sum_c w_c d_c over the window + sum_e v_e d_e over the `horizon` values after it, with d squared
      Euclidean distances and each covariate divided by its archive std (Delle Monache et al. 2013).
    - Only windows followed by `horizon` observed values are matched. Matches in one series are more than window // 2
      positions apart (aeon's exclusion zone).
    - `exog` has one row per time point: y's in `fit` (without a database), the `horizon` ahead in `predict`,
      `series_to_series_forecast`, `neighbours` and `predict_interval`, both in `forecast` and `direct_forecast`.
    - `fit_interval` then `predict_interval`: a conformalized quantile band, calibrated per step ahead (Romano et al.
      2019; Stankeviciute et al. 2021). Int target only.
    - With normalize=True, a RuntimeWarning flags a continuation 1000 or more window stds from its window's mean (a
      nearly flat window). Raise `min_std` to drop such windows.
    """

    _tags = {"capability:horizon": True, "capability:multivariate": True, "capability:exogenous": True}

    def __init__(self, window=48, k=20, horizon=24, normalize=True, database=None, database_exog=None,
                 min_std=AEON_NUMBA_STD_THRESHOLD, target=0, channel_weights=None, exog_weights=None,
                 weights="uniform"):
        self.window = window
        self.k = k
        self.normalize = normalize
        self.database = database
        self.database_exog = database_exog
        self.min_std = min_std
        self.target = target
        self.channel_weights = channel_weights
        self.exog_weights = exog_weights
        self.weights = weights
        super().__init__(horizon=horizon, axis=1)

    def _fit(self, y, exog=None):
        _check_weights_option(self.weights)
        for name in ("margin_", "coverage_"):                                 # a band calibrated on another archive is void
            self.__dict__.pop(name, None)
        y = np.asarray(y, float)
        if self.database is None:                                             # the series is its own archive
            self.db_ = y if y.shape[0] == 1 else y[np.newaxis]
        else:
            self.db_ = np.atleast_2d(np.asarray(self.database, float))
        if self.db_.ndim > 3:
            raise ValueError("database must be (n_series, n_timepoints) or (n_series, n_channels, n_timepoints)")
        self.db3_ = self.db_ if self.db_.ndim == 3 else self.db_[:, np.newaxis]
        self.n_channels_ = self.db3_.shape[1]
        if y.shape[0] != self.n_channels_:
            raise ValueError(f"the series has {y.shape[0]} channels, the database {self.n_channels_}")
        self.targets_ = self._resolve_target()
        searchable = self.db3_[:, :, : self.db3_.shape[2] - self.horizon]     # the continuation must be observed
        if self.normalize:
            wins = sliding_window_view(searchable[:, self.targets_], self.window, axis=2)
            self.flat_ = (wins.std(-1) <= self.min_std).any(1)                # (n_series, n_positions)
        else:
            self.flat_ = np.zeros((len(searchable), searchable.shape[2] - self.window + 1), bool)
        self.search_ = MaskedMASS(self.window, self.normalize, self.channel_weights).fit(searchable)
        self._fit_exog(y, exog)
        return self

    def _fit_exog(self, y, exog):
        """Index the archive's covariates, scaled by sqrt(weight) / std, over the `horizon` after each window."""
        if self.database is None:
            if self.database_exog is not None:
                raise ValueError("database_exog needs a database; without one, pass the covariates to fit as exog")
            x = None if exog is None else self._exog_rows(exog, y.shape[-1]).T[np.newaxis]
        elif self.database_exog is None:
            if exog is not None:
                raise ValueError("with a database, its covariates go in database_exog")
            x = None
        else:
            x = np.asarray(self.database_exog, float)
            x = x[np.newaxis, np.newaxis] if x.ndim == 1 else (x[:, np.newaxis] if x.ndim == 2 else x)
            if x.ndim != 3 or x.shape[0] != self.db3_.shape[0] or x.shape[2] != self.db3_.shape[2]:
                raise ValueError(f"database_exog must be (n_series={self.db3_.shape[0]}, [n_exog,] "
                                 f"n_timepoints={self.db3_.shape[2]}), laid out as the database, got shape {x.shape}")
            if not np.isfinite(x).all():
                raise ValueError("database_exog must be finite")
            if exog is not None:
                self._exog_rows(exog, y.shape[-1], x.shape[1])
        if x is None:
            if self.exog_weights is not None:
                raise ValueError("exog_weights were given, but there are no covariates (exog or database_exog)")
            self.n_exog_ = 0
            return
        sd = x.std(axis=(0, 2))
        self.n_exog_ = x.shape[1]
        self.exog_scale_ = np.where(sd > AEON_NUMBA_STD_THRESHOLD, sd, 1.0)  # a constant covariate keeps its units
        v = np.ones(self.n_exog_) if self.exog_weights is None else check_weights(self.exog_weights, self.n_exog_,
                                                                                    "exog_weights")
        self.exog_factor_ = np.sqrt(v) / self.exog_scale_                     # raw squared distance: v_e * d_e
        self.exog_search_ = MASS(self.horizon, normalize=False).fit(x[:, :, self.window:] * self.exog_factor_[:, None])

    @staticmethod
    def _exog_rows(exog, n_rows, n_exog=None):
        """exog as (n_rows, n_exog). A 1-D array, or aeon's (1, n) form of it, is one covariate."""
        e = np.asarray(exog, float)
        if e.ndim == 1:
            e = e[np.newaxis]
        if e.ndim == 2 and e.shape[0] == 1 and n_rows > 1 and e.shape[1] == n_rows:
            e = e.T
        if e.ndim != 2 or e.shape[0] != n_rows or (n_exog is not None and e.shape[1] != n_exog):
            raise ValueError(f"exog must be ({n_rows}, {'n_exog' if n_exog is None else n_exog}): one row per time "
                             f"point, one column per covariate; got shape {np.shape(exog)}")
        if not np.isfinite(e).all():
            raise ValueError("exog must be finite")
        return e

    def _exog_distance(self, exog):
        """(n_series, n_positions) covariate distance of each candidate, or None without covariates."""
        if self.n_exog_ == 0:
            if exog is not None:
                raise ValueError("exog was passed, but the forecaster was fitted without covariates")
            return None
        if exog is None:
            raise ValueError(f"the forecaster was fitted with {self.n_exog_} covariate(s): pass exog, their values at "
                             f"the {self.horizon} time points ahead")
        future = self._exog_rows(exog, self.horizon, self.n_exog_).T * self.exog_factor_[:, None]
        return self.exog_search_.compute_distance_profile(future)

    def _resolve_target(self):
        n = self.n_channels_
        t = list(range(n)) if isinstance(self.target, str) and self.target == "all" else self.target
        if isinstance(t, str):
            raise ValueError(f'target must be an int, a list of ints or "all", got {t!r}')
        t = np.atleast_1d(np.asarray(t))
        if t.size == 0 or not np.issubdtype(t.dtype, np.integer) or ((t < 0) | (t >= n)).any():
            raise ValueError(f"target must hold channel indices in [0, {n - 1}], got {self.target!r}")
        return t

    def _require_scalar_target(self, what):
        if not isinstance(self.target, (int, np.integer)):
            raise NotImplementedError(f"{what} needs an int target (one forecast channel), got {self.target!r}")

    def _query(self, y):
        """(n_channels, window): the last `window` values of the query, with the channel axis made explicit."""
        y = np.asarray(y, float)
        if y.ndim == 1:
            y = y[np.newaxis]
        if y.ndim != 2 or y.shape[0] != self.n_channels_:
            raise ValueError(f"the query must be (n_channels={self.n_channels_}, n_timepoints), got shape {y.shape}")
        return y[:, -self.window:]

    def neighbours(self, y, k=None, forbid=None, exog=None):
        """(idx, d2): (series, position) of the k best matches of y's last `window` values, and their squared distances
        (the window's plus the covariates').

        forbid: bool, broadcastable to (n_series, n_positions), windows to skip. exog: (horizon, n_exog)."""
        self._check_is_fitted()
        return self._neighbours(y, k, forbid, exog)

    def _neighbours(self, y, k=None, forbid=None, exog=None):
        # no fitted check: aeon's forecast runs _fit, then _predict, and marks the forecaster as fitted only afterwards.
        # The mask is passed with the call, never written on the shared search: concurrent calls cannot mix masks.
        mask = self.flat_ if forbid is None else self.flat_ | forbid
        idx, dist = self.search_.predict(self._query(y), k=k or self.k, mask=mask, extra=self._exog_distance(exog))
        if len(idx) == 0:
            raise ValueError("no admissible window: every candidate is flat or forbidden")
        return idx, dist

    def continuations(self, y, idx):
        """What followed each match, rescaled to the query: (n_matches, [n_targets,] horizon)."""
        self._check_is_fitted()
        return self._continuations(y, idx)

    def _continuations(self, y, idx):
        s, p, tg = idx[:, 0, None, None], idx[:, 1, None, None], self.targets_[None, :, None]
        c = self.db3_[s, tg, p + self.window + np.arange(self.horizon)[None, None]]
        if self.normalize:
            q, w = self._query(y)[self.targets_], self.db3_[s, tg, p + np.arange(self.window)[None, None]]
            z = (c - w.mean(-1, keepdims=True)) / w.std(-1, keepdims=True)    # in units of the window's std
            _warn_if_blown_up(z)
            c = z * q.std(-1, keepdims=True) + q.mean(-1, keepdims=True)
        return c[:, 0] if isinstance(self.target, (int, np.integer)) else c

    def fit_interval(self, queries, truths, idx, coverage=0.8):
        """Calibrate the band on held-out queries (n, window), their matches idx (n, k, 2) and truths (n, horizon).

        Sets margin_ (horizon,): the conformal widening of the continuations' central range at each step ahead."""
        self._require_scalar_target("the band")
        truths = np.asarray(truths, float)
        if not len(queries) == len(idx) == len(truths):
            raise ValueError("queries, truths and idx must hold the same number of forecasts")
        lo, hi = central_range(np.stack([self.continuations(q, i) for q, i in zip(queries, idx)]), coverage)
        if truths.shape != lo.shape:
            raise ValueError(f"truths must have the shape {lo.shape}: the `horizon` values that followed each query")
        scores = np.maximum(lo - truths, truths - hi)                  # (n, horizon); > 0: truth outside the range
        self.margin_, self.coverage_ = conformal_quantile(scores, coverage), coverage   # one margin per step ahead
        return self

    def band(self, futures):
        """(lower, upper), each (..., horizon), from the continuations of the matches, futures (..., k, horizon)."""
        if not hasattr(self, "margin_"):
            raise RuntimeError("no band yet: call fit_interval on held-out forecasts first")
        lo, hi = central_range(futures, self.coverage_)
        mid = (lo + hi) / 2                                               # a negative margin stops at the middle
        return np.minimum(lo - self.margin_, mid), np.maximum(hi + self.margin_, mid)

    def predict_interval(self, y, forbid=None, exog=None):
        """(lower, upper), each (horizon,): the band for y's next `horizon` values. exog as in `neighbours`."""
        self._require_scalar_target("the band")
        return self.band(self.continuations(y, self.neighbours(y, forbid=forbid, exog=exog)[0]))

    def _mean_forecast(self, y, prediction_horizon, exog=None):
        """Mean of the k rescaled continuations, weighted as `weights`, cut to `prediction_horizon` values."""
        idx, d2 = self._neighbours(y, exog=exog)
        c = self._continuations(y, idx)
        mean = c.mean(0) if self.weights == "uniform" else np.tensordot(_neighbour_weights(d2), c, axes=1)
        return mean[..., :prediction_horizon]

    def _forecast(self, y, exog=None):
        # aeon's forecast passes one exog to fit and to predict: here it holds y's time points, then at least the
        # `horizon` ahead (aeon's direct_forecast passes the same exog to each of its clones, horizon 1, 2, ...)
        if exog is None:
            return super()._forecast(y, exog)
        n, e = y.shape[-1], np.asarray(exog, float)
        e = e[:, np.newaxis] if e.ndim == 1 else (e.T if e.ndim == 2 and e.shape[0] == 1 else e)  # one covariate
        if e.ndim != 2 or len(e) < n + self.horizon:
            raise ValueError(f"forecast(y, exog) needs exog for y's {n} time points followed by the {self.horizon} "
                             f"ahead, at least {n + self.horizon} rows; got shape {np.shape(exog)}")
        self._fit(y, e[:n])
        return self._predict(y, e[n:n + self.horizon])

    def _series_to_series_forecast(self, y, prediction_horizon, exog=None):
        self._check_is_fitted()                                               # aeon's public method does not check
        if prediction_horizon > self.horizon:                                 # the continuations: horizon values
            raise ValueError(f"prediction_horizon={prediction_horizon} is more than horizon={self.horizon}, the length "
                             "of what follows each match: fit with horizon >= prediction_horizon, or use "
                             "direct_forecast or iterative_forecast")
        return self._mean_forecast(y, prediction_horizon, exog)

    def _predict(self, y, exog=None):  # aeon semantics: the single value `horizon` steps ahead
        # no fitted check: aeon's predict checks before it calls _predict, and aeon's forecast (also inside
        # direct_forecast) runs _fit then _predict, and marks the forecaster as fitted only afterwards
        out = self._mean_forecast(y, self.horizon, exog)[..., -1]
        return float(out) if out.ndim == 0 else out                           # a float for an int target, as aeon

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Small settings for aeon's estimator checks, whose test series are too short for the defaults."""
        return [{"window": 4, "k": 2, "horizon": 1}, {"window": 4, "k": 2, "horizon": 1, "normalize": False},
                {"window": 4, "k": 2, "horizon": 1, "weights": "distance"}]
