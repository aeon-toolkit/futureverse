"""weights="distance": each match's continuation weighted by 1 / d, d its Euclidean distance (soft voting)."""

import numpy as np
import pytest
from aeon.similarity_search.whole_series import SimHashIndexANN

from analogs import AnalogForecaster, SampleAnalogForecaster


def walk(n_series=3, n=600, seed=0):
    return np.random.default_rng(seed).standard_normal((n_series, n)).cumsum(1)


def inverse_distance_mean(d2, c):
    w = 1 / np.sqrt(d2)
    return np.tensordot(w / w.sum(), c, axes=1)


def test_uniform_is_the_default_and_unchanged():
    db = walk(3, 500, seed=1)
    q = walk(1, 200, seed=2)[0]
    f = AnalogForecaster(window=30, k=10, horizon=12, database=db).fit(db[0])
    assert f.weights == "uniform" and SampleAnalogForecaster().weights == "uniform"
    yhat = f.series_to_series_forecast(q, 12)
    np.testing.assert_array_equal(yhat, f.continuations(q, f.neighbours(q)[0]).mean(0))
    g = AnalogForecaster(window=30, k=10, horizon=12, database=db, weights="uniform").fit(db[0])
    np.testing.assert_array_equal(g.series_to_series_forecast(q, 12), yhat)
    s = SampleAnalogForecaster(window=30, k=10, horizon=12, database=db).fit(db[0])
    t = SampleAnalogForecaster(window=30, k=10, horizon=12, database=db, weights="uniform").fit(db[0])
    np.testing.assert_array_equal(t.series_to_series_forecast(q, 12), s.series_to_series_forecast(q, 12))


def test_distance_weights_are_inverse_distance():
    db = walk(3, 500, seed=1)
    q = walk(1, 200, seed=2)[0]
    f = AnalogForecaster(window=30, k=10, horizon=12, database=db, weights="distance").fit(db[0])
    idx, d2 = f.neighbours(q)
    c = f.continuations(q, idx)
    w = 1 / np.sqrt(d2)
    yhat = f.series_to_series_forecast(q, 12)
    np.testing.assert_allclose(yhat, (w[:, None] * c).sum(0) / w.sum())
    assert not np.allclose(yhat, c.mean(0))
    np.testing.assert_allclose(f.predict(q), yhat[-1])


def test_exact_matches_share_the_weight():
    W, H = 20, 10
    y = walk(1, 600, seed=3)[0]
    q = walk(1, W, seed=4)[0] * 3
    y[100:100 + W] = q                                                       # the query, twice, far apart
    y[400:400 + W] = q
    f = AnalogForecaster(window=W, k=5, horizon=H, weights="distance").fit(y)
    idx, d2 = f.neighbours(q)
    exact = (idx[:, 1] == 100) | (idx[:, 1] == 400)
    assert exact.sum() == 2 and (d2[exact] <= 1e-8).all() and (d2[~exact] > 1).all()
    c = f.continuations(q, idx)
    assert not np.allclose(c[exact][0], c[exact][1])                       # different continuations
    np.testing.assert_allclose(f.series_to_series_forecast(q, H), c[exact].mean(0))


def test_one_admissible_match():
    W, H = 20, 10
    db = walk(1, W + H, seed=5)                                              # one candidate window
    q = walk(1, 100, seed=6)[0]
    f = AnalogForecaster(window=W, k=5, horizon=H, database=db, weights="distance").fit(db[0])
    idx, _ = f.neighbours(q)
    assert len(idx) == 1
    np.testing.assert_allclose(f.series_to_series_forecast(q, H), f.continuations(q, idx)[0])
    s = SampleAnalogForecaster(window=W, k=5, horizon=H, database=db, weights="distance").fit(db[0])
    assert len(s.shapes_) == 1
    _, mu, sd = s._normalised_query(q)
    np.testing.assert_allclose(s.series_to_series_forecast(q, H), s.futures_[0] * sd + mu)


def test_distance_weights_multichannel_target():
    rng = np.random.default_rng(7)
    db = rng.standard_normal((2, 3, 500)).cumsum(2)
    q = rng.standard_normal((3, 100)).cumsum(1)
    f = AnalogForecaster(window=24, k=8, horizon=12, database=db, target="all", weights="distance").fit(db[0])
    idx, d2 = f.neighbours(q)
    c = f.continuations(q, idx)
    yhat = f.series_to_series_forecast(q, 12)
    assert yhat.shape == (3, 12)
    np.testing.assert_allclose(yhat, inverse_distance_mean(d2, c))


def test_distance_weights_with_covariates():
    W, H = 24, 12
    rng = np.random.default_rng(8)
    y, x, fut = walk(1, 800, seed=8)[0], rng.standard_normal((800, 2)), rng.standard_normal((H, 2))
    f = AnalogForecaster(window=W, k=6, horizon=H, weights="distance").fit(y, exog=x)
    q = y[-W:]
    idx, d2 = f.neighbours(q, exog=fut)                                      # window plus covariate distance
    yhat = f.series_to_series_forecast(q, H, exog=fut)
    np.testing.assert_allclose(yhat, inverse_distance_mean(d2, f.continuations(q, idx)))


@pytest.mark.parametrize("search, rerank", [(None, None), (SimHashIndexANN(random_state=0), 50),
                                            (SimHashIndexANN(random_state=0), None)])
def test_sample_weights_use_exact_distances(search, rerank):
    y = walk(1, 2000, seed=9)[0]
    f = SampleAnalogForecaster(search, window=48, k=10, horizon=24, rerank=rerank, weights="distance").fit(y)
    q = walk(1, 200, seed=16)[0]                                             # not in the archive: no exact match
    shape, mu, sd = f._normalised_query(q)
    ids, _ = f.neighbours(q)
    d2 = ((f.shapes_[ids] - shape) ** 2).sum(1)                              # exact, whatever the search reports
    np.testing.assert_allclose(f.series_to_series_forecast(q, 24), inverse_distance_mean(d2, f.futures_[ids]) * sd + mu)


def test_equal_distances_give_the_uniform_forecast():
    # a query with std <= min_std has an all-zero shape: every z-normalised sample is at distance sqrt(window)
    db = walk(2, 500, seed=10)
    q = 5 + 0.01 * np.random.default_rng(11).standard_normal(48)
    kw = dict(window=48, k=10, horizon=24, database=db, min_std=0.1)
    f = SampleAnalogForecaster(**kw, weights="distance").fit(db[0])
    g = SampleAnalogForecaster(**kw).fit(db[0])
    yhat = f.series_to_series_forecast(q, 24)
    np.testing.assert_allclose(yhat, g.series_to_series_forecast(q, 24))
    assert np.isfinite(yhat).all() and not np.allclose(yhat, q.mean())     # the futures still move the forecast


def test_band_ignores_weights():
    db = walk(3, 600, seed=12)
    W, H = 24, 12
    held = walk(6, W + H, seed=13)
    queries, truths = held[:, :W], held[:, W:]
    out = []
    for weights in ("uniform", "distance"):
        f = AnalogForecaster(window=W, k=10, horizon=H, database=db, weights=weights).fit(db[0])
        f.fit_interval(queries, truths, [f.neighbours(qq)[0] for qq in queries])
        out.append(f.predict_interval(walk(1, 100, seed=14)[0]))
    np.testing.assert_array_equal(out[0], out[1])


@pytest.mark.parametrize("weights", ["inverse", None, 1])
def test_invalid_weights_raise(weights):
    db = walk(2, 300, seed=15)
    with pytest.raises(ValueError, match="weights"):
        AnalogForecaster(window=20, k=5, horizon=10, database=db, weights=weights).fit(db[0])
    with pytest.raises(ValueError, match="weights"):
        SampleAnalogForecaster(window=20, k=5, horizon=10, database=db, weights=weights).fit(db[0])
