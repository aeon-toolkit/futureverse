"""The analog forecaster on samples of the archive, searched with aeon's whole-series searches."""

import numpy as np
from aeon.base._base import _clone_estimator
from aeon.forecasting.base import BaseForecaster, SeriesToSeriesForecastingMixin
from aeon.similarity_search.whole_series import NaiveSeriesSearch
from aeon.utils.numba.general import AEON_NUMBA_STD_THRESHOLD
from numpy.lib.stride_tricks import sliding_window_view

from analogs._forecaster import _check_weights_option, _neighbour_weights, _warn_if_blown_up


def make_samples(database, window, horizon, stride=1, min_std=AEON_NUMBA_STD_THRESHOLD):
    """Cut each series of `database` (n_series, n_timepoints) into a `window` and the `horizon` after it.

    Returns shapes (n, window), the z-normalised windows; futures (n, horizon), what followed, in window units
    (c - mu) / sd; origin (n, 2), each window's (series, position). Windows start every `stride` values; those with
    std <= min_std are dropped."""
    database = np.atleast_2d(np.asarray(database, float))
    shapes, futures, origin = [], [], []
    for s, y in enumerate(database):
        n_pos = len(y) - window - horizon + 1
        if n_pos < 1:
            continue
        pos = np.arange(0, n_pos, stride)
        x = sliding_window_view(y[: n_pos + window - 1], window)[pos]
        c = y[pos[:, None] + window + np.arange(horizon)[None]]
        mu, sd = x.mean(1, keepdims=True), x.std(1, keepdims=True)
        keep = sd[:, 0] > min_std
        x, c, mu, sd, pos = x[keep], c[keep], mu[keep], sd[keep], pos[keep]    # divide by sd only where there is a shape
        shapes.append((x - mu) / sd)
        futures.append((c - mu) / sd)
        origin.append(np.stack([np.full(len(pos), s), pos], 1))
    if not shapes:
        raise ValueError("the series are too short for one sample of window + horizon values")
    return np.concatenate(shapes), np.concatenate(futures), np.concatenate(origin)


class SampleAnalogForecaster(BaseForecaster, SeriesToSeriesForecastingMixin):
    """Analog forecaster on fixed-length samples, searched with an aeon whole-series search.

    `fit` cuts the archive into z-normalised windows and what followed them (`make_samples`). The forecast is the
    mean (weighted as `weights`) of the k nearest samples' futures, rescaled to the query's mean and std. Nearly flat
    matches raise a RuntimeWarning, as in `AnalogForecaster`.

    Parameters
    ----------
    search : aeon whole-series search, default=None
        Unfitted; a clone is fitted on the samples. None: `NaiveSeriesSearch()` (exact).
    window : int, default=48
        Length of the matched windows.
    k : int, default=20
        Number of matches averaged.
    horizon : int, default=24
        Length of each sample's future, and the longest `series_to_series_forecast`.
    database : array (n_series, n_timepoints), default=None
        The archive. If None, the series passed to `fit`.
    stride : int, default=1
        Step between samples. There is no exclusion zone: overlapping samples can all be matched.
    min_std : float, default=AEON_NUMBA_STD_THRESHOLD
        Windows with std <= min_std are dropped; a query that flat is forecast at its own level.
    rerank : int, default=None
        Ask the search for `rerank` candidates and keep the k closest by exact distance (for approximate indexes
        such as SimHashIndexANN).
    weights : {"uniform", "distance"}, default="uniform"
        Weight of each match in the mean. "uniform": equal weights. "distance": 1 / d, d the exact Euclidean distance
        between the z-normalised query and the sample, not the search's own (SimHashIndexANN reports 1 / collision
        count), as scikit-learn's KNeighborsRegressor(weights="distance") and tsfknn's cf="weighted"; exact matches
        share the weight.
    """

    _tags = {"capability:horizon": True}

    def __init__(self, search=None, window=48, k=20, horizon=24, database=None, stride=1,
                 min_std=AEON_NUMBA_STD_THRESHOLD, rerank=None, weights="uniform"):
        self.search = search
        self.window = window
        self.k = k
        self.database = database
        self.stride = stride
        self.min_std = min_std
        self.rerank = rerank
        self.weights = weights
        super().__init__(horizon=horizon, axis=1)

    def _fit(self, y, exog=None):
        _check_weights_option(self.weights)
        y = np.asarray(y, float)
        db = y if self.database is None else np.asarray(self.database, float)  # the series is its own archive
        if db.ndim > 2:
            raise ValueError("database must be (n_series, n_timepoints)")
        self.shapes_, self.futures_, self.origin_ = make_samples(db, self.window, self.horizon, self.stride, self.min_std)
        search = NaiveSeriesSearch() if self.search is None else self.search
        self.search_ = _clone_estimator(search).fit(self.shapes_[:, None, :])
        return self

    def _normalised_query(self, y):
        """(shape, mu, sd) of the last `window` values of y; the shape of a flat query is all zeros."""
        q = np.asarray(y, float).ravel()[-self.window:]
        if len(q) < self.window:
            raise ValueError(f"the query needs at least window={self.window} values, got {len(q)}")
        mu, sd = q.mean(), q.std()
        return ((q - mu) / sd if sd > self.min_std else np.zeros_like(q)), mu, sd

    def neighbours(self, y, k=None):
        """(sample_ids, dist): the k samples nearest to y's last `window` values, nearest first."""
        self._check_is_fitted()
        return self._search_ids(self._normalised_query(y)[0], k or self.k)

    def _search_ids(self, shape, k):
        n = k if self.rerank is None else self.rerank
        if n < k:
            raise ValueError(f"rerank={n} must be at least k={k}")
        ids, dist = self.search_.predict(shape[None], k=n)
        ids = np.asarray(ids, int)
        if len(ids) == 0:                                                     # an approximate index can find nothing
            raise ValueError("no sample found: the search returned no candidate (try rerank, or an exact search)")
        if self.rerank is not None:                                           # exact distances for the candidates
            dist = ((self.shapes_[ids] - shape) ** 2).sum(1)
            order = np.argsort(dist, kind="stable")[:k]
            ids, dist = ids[order], dist[order]
        return ids, np.asarray(dist, float)

    def _mean_forecast(self, y, prediction_horizon):
        """Mean of the k rescaled futures, weighted as `weights`, cut to `prediction_horizon` values."""
        shape, mu, sd = self._normalised_query(y)
        ids, _ = self._search_ids(shape, self.k)
        futures = self.futures_[ids]
        _warn_if_blown_up(futures)                                            # the futures are in window units
        if self.weights == "uniform":
            mean = futures.mean(0)
        else:                                                                 # exact distances, not the search's own
            mean = _neighbour_weights(((self.shapes_[ids] - shape) ** 2).sum(1)) @ futures
        return (mean * sd + mu)[:prediction_horizon]

    def _series_to_series_forecast(self, y, prediction_horizon, exog=None):
        self._check_is_fitted()                                               # aeon's public method does not check
        if prediction_horizon > self.horizon:                                 # the futures are horizon values long
            raise ValueError(f"prediction_horizon={prediction_horizon} is more than horizon={self.horizon}, the length "
                             "of each sample's future: fit with horizon >= prediction_horizon")
        return self._mean_forecast(y, prediction_horizon)

    def _predict(self, y, exog=None):  # aeon semantics: the single value `horizon` steps ahead
        # no fitted check: aeon's predict checks before it calls _predict, and aeon's forecast runs _fit then _predict,
        # and marks the forecaster as fitted only afterwards
        return float(self._mean_forecast(y, self.horizon)[-1])

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Small settings for aeon's estimator checks, whose test series are too short for the defaults."""
        return [{"window": 4, "k": 2, "horizon": 1}, {"window": 4, "k": 2, "horizon": 1, "weights": "distance"}]
