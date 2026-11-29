import warnings

import numpy as np
import pytest
from aeon.base._base import _clone_estimator
from sklearn.exceptions import NotFittedError

from analogs import SampleAnalogForecaster, causal_mask, central_range, conformal_quantile
from analogs._forecaster import AnalogForecaster


def walk(n_series=3, n=600, seed=0):
    return np.random.default_rng(seed).standard_normal((n_series, n)).cumsum(1)


def test_own_series_archive():
    y = walk(1, 600)[0]
    f = AnalogForecaster(window=24, k=5, horizon=12).fit(y)
    assert f.db_.shape == (1, 600)
    np.testing.assert_array_equal(f.db_[0], y)
    idx, _ = f.neighbours(y[:400])
    assert (idx[:, 0] == 0).all()


def test_continuation_observed():
    db = walk(3, 500, seed=1)
    f = AnalogForecaster(window=30, k=10, horizon=20, database=db).fit(db[0])
    for q in walk(5, 200, seed=2):
        idx, _ = f.neighbours(q)
        assert len(idx) == 10
        assert (idx[:, 1] + f.window + f.horizon <= db.shape[1]).all()


def test_flat_query_is_finite():
    db = walk(3, 500, seed=3)
    f = AnalogForecaster(window=30, k=10, horizon=20, database=db).fit(db[0])
    q = np.full(30, 2.5)
    idx, _ = f.neighbours(q)
    yhat = f.continuations(q, idx).mean(0)
    assert np.isfinite(yhat).all()
    np.testing.assert_allclose(yhat, 2.5)       # a flat query has no amplitude: every continuation is put at its level


def test_fewer_candidates_than_k():
    db = walk(2, 400, seed=4)
    f = AnalogForecaster(window=20, k=10, horizon=10, database=db).fit(db[0])
    n_pos = db.shape[1] - f.horizon - f.window + 1
    forbid = np.ones((2, n_pos), bool)
    forbid[0, [10, 100, 200]] = False               # three admissible windows, far apart
    q = db[1, 50:70]
    idx, dist = f.neighbours(q, forbid=forbid)
    assert len(idx) == 3 and len(dist) == 3
    assert set(map(tuple, idx)) == {(0, 10), (0, 100), (0, 200)}
    assert np.isfinite(f.continuations(q, idx).mean(0)).all()


def test_band_requires_fit_interval():
    db = walk(2, 400, seed=5)
    f = AnalogForecaster(window=20, k=5, horizon=10, database=db).fit(db[0])
    with pytest.raises(RuntimeError):
        f.predict_interval(db[1, :100])


def test_aeon_api():
    y = walk(1, 600, seed=6)[0]
    f = AnalogForecaster(window=48, k=10, horizon=24).fit(y)
    out = f.series_to_series_forecast(y, 24)
    assert out.shape == (24,) and np.isfinite(out).all()
    assert np.isscalar(f.predict(y)) or np.ndim(f.predict(y)) == 0


def test_interval_after_calibration():
    db = walk(3, 800, seed=7)
    f = AnalogForecaster(window=24, k=10, horizon=12, database=db).fit(db[0])
    qs = db[:, 400:424]
    truths = db[:, 424:436]
    forbid = causal_mask(424, 24, 12, 800 - 12 - 24 + 1)[None]     # the search sees only what ended by hour 424
    idx = [f.neighbours(q, forbid=forbid)[0] for q in qs]
    # 3 x 12 held-out values are too few for 99 %: a clear error, not a silent band
    with pytest.raises(ValueError):
        f.fit_interval(qs, truths, idx, coverage=0.99)
    f.fit_interval(qs, truths, idx, coverage=0.5)
    lo, hi = f.predict_interval(qs[0], forbid=forbid)
    assert lo.shape == hi.shape == (12,) and (lo <= hi).all()


def test_band_has_one_margin_per_hour():
    db = walk(3, 3000, seed=20)
    f = AnalogForecaster(window=24, k=10, horizon=12, database=db[:, :1500]).fit(db[0])
    origins = np.arange(1600, 2900, 24)
    qs = np.concatenate([db[:, t - 24:t] for t in origins])
    truths = np.concatenate([db[:, t:t + 12] for t in origins])
    idx = [f.neighbours(q)[0] for q in qs]
    f.fit_interval(qs, truths, idx, coverage=0.8)
    assert f.margin_.shape == (12,)
    lo, hi = central_range(np.stack([f.continuations(q, i) for q, i in zip(qs, idx)]), 0.8)
    np.testing.assert_allclose(f.margin_, conformal_quantile(np.maximum(lo - truths, truths - hi), 0.8))
    band_lo, band_hi = f.band(np.stack([f.continuations(q, i) for q, i in zip(qs, idx)]))
    inside = ((truths >= band_lo) & (truths <= band_hi)).mean(0)
    assert (inside >= 0.8).all()                    # on the held-out forecasts, every hour holds the coverage


def near_flat_database():
    """A walk with one nearly flat window (std 1e-6, above aeon's threshold) followed by a jump of 1, and a query
    with the same shape at unit scale: the match's continuation is about 1e6 of its window's stds away."""
    rng = np.random.default_rng(21)
    p = rng.standard_normal(24)
    db = walk(1, 600, seed=22)
    db[0, 100:124] = 5 + 1e-6 * p
    db[0, 124:136] = 6.0
    return db, p


def test_near_flat_match_warns():
    db, p = near_flat_database()
    f = AnalogForecaster(window=24, k=1, horizon=12, database=db).fit(db[0])
    assert tuple(f.neighbours(p)[0][0]) == (0, 100)
    with pytest.warns(RuntimeWarning, match="nearly flat"):
        f.series_to_series_forecast(p, 12)
    with pytest.warns(RuntimeWarning, match="nearly flat"):
        SampleAnalogForecaster(window=24, k=1, horizon=12, database=db).fit(db[0]).series_to_series_forecast(p, 12)
    f.set_params(min_std=1e-3).fit(db[0])           # a larger min_std leaves the window out, and the warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f.series_to_series_forecast(p, 12)


def test_ordinary_data_does_not_warn():
    db = walk(3, 800, seed=23)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for q in walk(5, 100, seed=24):
            AnalogForecaster(window=24, k=10, horizon=12, database=db).fit(db[0]).series_to_series_forecast(q, 12)
            SampleAnalogForecaster(window=24, k=10, horizon=12, database=db).fit(db[0]).series_to_series_forecast(q, 12)


WITH_DB = pytest.mark.parametrize("with_db", [True, False], ids=["database", "own-series"])


def small(with_db, seed, **kw):
    """A small forecaster on a database of 3 walks, or on none (the series passed to fit is its own archive)."""
    return AnalogForecaster(**{"window": 24, "k": 5, "horizon": 6, "database": walk(3, 600, seed) if with_db else None,
                               **kw})


@WITH_DB
def test_fit_is_not_empty(with_db):
    # fit stores and indexes the archive (the database, or y): it changes the forecaster, so aeon's tag fit_is_empty
    # stays False
    assert not small(with_db, 13).get_tag("fit_is_empty")
    assert not _clone_estimator(small(with_db, 13)).get_tag("fit_is_empty")


@WITH_DB
def test_unfitted_forecaster_refuses(with_db):
    y = walk(1, 600, seed=12)[0]
    with pytest.raises(NotFittedError):
        small(with_db, 14).predict(y)
    with pytest.raises(NotFittedError):
        small(with_db, 14).series_to_series_forecast(y, 6)


@WITH_DB
def test_forecast_is_fit_then_predict(with_db):
    # aeon's forecast(y) runs _fit then _predict, and marks the forecaster as fitted only afterwards
    y = walk(1, 600, seed=8)[0]
    f = small(with_db, 9)
    np.testing.assert_allclose(f.forecast(y), small(with_db, 9).fit(y).predict(y))
    assert f.is_fitted


@WITH_DB
def test_aeon_direct_forecast(with_db):
    # aeon's direct_forecast: a clone with horizon=j per hour ahead j, each through forecast(y)
    y = walk(1, 600, seed=10)[0]
    out = small(with_db, 11, horizon=1).direct_forecast(y, prediction_horizon=3)
    assert out.shape == (3,)
    np.testing.assert_allclose(out, [small(with_db, 11, horizon=j).fit(y).predict(y) for j in (1, 2, 3)])


def test_tags_and_params():
    f = AnalogForecaster(target=1, channel_weights=[1.0, 0.5], exog_weights=[2.0])
    assert f.target == 1 and f.channel_weights == [1.0, 0.5] and f.exog_weights == [2.0]
    assert f.get_tag("capability:multivariate") and f.get_tag("capability:horizon")


@WITH_DB
def test_prediction_horizon_beyond_horizon_raises(with_db):
    # the continuations are `horizon` values long: asking for more is an error, never a shorter forecast
    y = walk(1, 600, seed=15)[0]
    f = small(with_db, 16).fit(y)
    assert f.series_to_series_forecast(y, 4).shape == (4,)
    with pytest.raises(ValueError, match="horizon"):
        f.series_to_series_forecast(y, 7)


def test_no_admissible_window_raises():
    db = walk(2, 400, seed=17)
    f = AnalogForecaster(window=20, k=10, horizon=10, database=db).fit(db[0])
    forbid = np.ones((2, 400 - 10 - 20 + 1), bool)
    with pytest.raises(ValueError, match="no admissible window"):
        f.neighbours(db[1, 50:70], forbid=forbid)
    with pytest.raises(ValueError, match="no admissible window"):
        f.predict_interval(db[1, 50:70], forbid=forbid)


def test_threads_do_not_share_the_mask():
    # the mask goes with each call, not on the shared search: under the threading backend, every query still sees
    # only the windows whose next `horizon` values ended before its own origin
    import joblib

    db = walk(3, 1500, seed=1)
    f = AnalogForecaster(window=24, k=10, horizon=12, database=db).fit(db[0])
    n_pos = f.flat_.shape[1]
    origins = 200 + 30 * np.arange(40)
    run = joblib.delayed(lambda t: f.neighbours(db[1, t - 24:t], forbid=causal_mask(t, 24, 12, n_pos))[0])
    for _ in range(3):
        idx = joblib.Parallel(n_jobs=8, backend="threading")(run(t) for t in origins)
        for t, i in zip(origins, idx):
            assert (i[:, 1] + 24 + 12 <= t).all()


@WITH_DB
def test_unfitted_public_methods_refuse(with_db):
    y = walk(1, 600, seed=18)[0]
    for call in (lambda f: f.neighbours(y), lambda f: f.continuations(y, np.zeros((1, 2), int)),
                 lambda f: f.predict_interval(y)):
        with pytest.raises(NotFittedError):
            call(small(with_db, 19))
