import numpy as np
import pytest
from aeon.base._base import _clone_estimator
from aeon.similarity_search.whole_series import NaiveSeriesSearch, SimHashIndexANN
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.exceptions import NotFittedError
from sklearn.neighbors import KNeighborsRegressor

from analogs import SampleAnalogForecaster, make_samples


def walk(n_series=3, n=600, seed=0):
    return np.random.default_rng(seed).standard_normal((n_series, n)).cumsum(1)


def test_make_samples_shapes():
    db = walk(2, 200)
    shapes, futures, origin = make_samples(db, 20, 10)
    assert shapes.shape == (2 * 171, 20) and futures.shape == (2 * 171, 10) and origin.shape == (2 * 171, 2)
    np.testing.assert_allclose(shapes.mean(1), 0, atol=1e-9)
    np.testing.assert_allclose(shapes.std(1), 1)
    s, p = origin[250]
    w = db[s, p:p + 20]
    np.testing.assert_allclose(futures[250], (db[s, p + 20:p + 30] - w.mean()) / w.std())


def test_flat_windows_are_dropped():
    db = walk(1, 200)
    db[0, 50:120] = 3.0
    shapes, _, origin = make_samples(db, 20, 10)
    assert np.isfinite(shapes).all()
    assert not ((origin[:, 1] >= 50) & (origin[:, 1] <= 100)).any()      # windows entirely inside the flat run


def test_naive_equals_flat_knn():
    db = walk(3, 500, seed=1)
    window, horizon, k = 30, 12, 10
    f = SampleAnalogForecaster(window=window, k=k, horizon=horizon, database=db).fit(db[0])
    X, Y = [], []                                            # the same samples, written from the raw archive
    for y in db:
        n_pos = len(y) - window - horizon + 1
        w = sliding_window_view(y, window)[:n_pos]
        c = sliding_window_view(y[window:], horizon)[:n_pos]
        mu, sd = w.mean(1, keepdims=True), w.std(1, keepdims=True)
        X.append((w - mu) / sd)
        Y.append((c - mu) / sd)
    knn = KNeighborsRegressor(k).fit(np.concatenate(X), np.concatenate(Y))
    for q in walk(5, 200, seed=2):
        q = q[-window:]
        mu_q, sd_q = q.mean(), q.std()
        expected = knn.predict(((q - mu_q) / sd_q)[None])[0] * sd_q + mu_q
        np.testing.assert_allclose(f.series_to_series_forecast(q, horizon), expected, atol=1e-9)


def test_simhash_with_rerank():
    db = walk(3, 800, seed=3)
    f = SampleAnalogForecaster(
        SimHashIndexANN(random_state=0), window=48, k=20, horizon=24, database=db, rerank=200
    ).fit(db[0])
    q = walk(1, 100, seed=4)[0]
    ids, dist = f.neighbours(q)
    assert len(ids) == 20 and len(set(ids)) == 20 and np.isfinite(dist).all() and (np.diff(dist) >= 0).all()
    out = f.series_to_series_forecast(q, 24)
    assert out.shape == (24,) and np.isfinite(out).all()


def test_flat_query_is_finite():
    db = walk(3, 500, seed=5)
    f = SampleAnalogForecaster(window=30, k=10, horizon=12, database=db).fit(db[0])
    out = f.series_to_series_forecast(np.full(30, 2.5), 12)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, 2.5)


def test_stride():
    db = walk(3, 800, seed=6)
    n1 = len(make_samples(db, 48, 24)[0])
    n24 = len(make_samples(db, 48, 24, stride=24)[0])
    assert n24 < n1 and abs(n24 * 24 - n1) <= 24 * len(db)


def test_aeon_api_and_clone():
    y = walk(1, 600, seed=7)[0]
    f = SampleAnalogForecaster(window=48, k=10, horizon=24).fit(y)
    assert f.shapes_.shape == (600 - 48 - 24 + 1, 48)
    assert np.ndim(f.predict(y)) == 0
    f2 = SampleAnalogForecaster(SimHashIndexANN(random_state=0), rerank=50).fit(y)
    assert f2.search is not f2.search_ and not hasattr(f2.search, "n_cases_")


def test_rerank_smaller_than_k_raises():
    db = walk(2, 400, seed=8)
    f = SampleAnalogForecaster(window=20, k=10, horizon=10, database=db, rerank=5).fit(db[0])
    with pytest.raises(ValueError):
        f.neighbours(db[1, :100])


WITH_DB = pytest.mark.parametrize("with_db", [True, False], ids=["database", "own-series"])


def small(with_db, seed):
    """A small forecaster on a database of 3 walks, or on none (the series passed to fit is its own archive)."""
    return SampleAnalogForecaster(window=24, k=5, horizon=6, database=walk(3, 400, seed) if with_db else None)


@WITH_DB
def test_fit_is_not_empty(with_db):
    # as AnalogForecaster: fit cuts the archive (the database, or y) into samples and fits the search on them, so
    # aeon's tag fit_is_empty stays False
    assert not small(with_db, 9).get_tag("fit_is_empty")
    assert not _clone_estimator(small(with_db, 9)).get_tag("fit_is_empty")


@WITH_DB
def test_unfitted_forecaster_refuses(with_db):
    y = walk(1, 400, seed=14)[0]
    with pytest.raises(NotFittedError):
        small(with_db, 10).predict(y)
    with pytest.raises(NotFittedError):
        small(with_db, 10).series_to_series_forecast(y, 6)


@WITH_DB
def test_forecast_is_fit_then_predict(with_db):
    # aeon's forecast(y) runs _fit then _predict, and marks the forecaster as fitted only afterwards
    y = walk(1, 400, seed=12)[0]
    f = small(with_db, 13)
    np.testing.assert_allclose(f.forecast(y), small(with_db, 13).fit(y).predict(y))
    assert f.is_fitted


@WITH_DB
def test_prediction_horizon_beyond_horizon_raises(with_db):
    y = walk(1, 400, seed=15)[0]
    f = small(with_db, 16).fit(y)
    assert f.series_to_series_forecast(y, 4).shape == (4,)
    with pytest.raises(ValueError, match="horizon"):
        f.series_to_series_forecast(y, 7)


@WITH_DB
def test_unfitted_neighbours_refuses(with_db):
    with pytest.raises(NotFittedError):
        small(with_db, 17).neighbours(walk(1, 400, seed=18)[0])


class EmptySearch(NaiveSeriesSearch):
    """A whole-series search that finds nothing, as an approximate index can (SimHash without rerank)."""

    def _predict(self, X, k=1, **kwargs):
        return np.zeros(0, int), np.zeros(0)


def test_no_sample_found_raises():
    db = walk(2, 400, seed=19)
    f = SampleAnalogForecaster(EmptySearch(), window=20, k=5, horizon=10, database=db).fit(db[0])
    with pytest.raises(ValueError, match="no sample"):
        f.series_to_series_forecast(db[1, :100], 10)
    with pytest.raises(ValueError, match="no sample"):
        f.neighbours(db[1, :100])
