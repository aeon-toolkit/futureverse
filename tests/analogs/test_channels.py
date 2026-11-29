import numpy as np
import pytest

from analogs import AnalogForecaster


def data(n_series=2, n_channels=7, n=3000, seed=0):
    return np.random.default_rng(seed).standard_normal((n_series, n_channels, n)).cumsum(-1)


def forecast(f, y, forbid=None):
    idx, dist = f.neighbours(y, forbid=forbid)
    return idx, dist, f.continuations(y, idx).mean(0)


def test_one_channel_3d_equals_2d():
    db = data(3, 1, 800, seed=1)[:, 0]
    q = data(1, 1, 300, seed=2)[0, 0]
    a = AnalogForecaster(window=48, k=10, horizon=24, database=db).fit(q)
    b = AnalogForecaster(window=48, k=10, horizon=24, database=db[:, None, :]).fit(q)
    ia, da, fa = forecast(a, q)
    ib, db_, fb = forecast(b, q[None])
    np.testing.assert_array_equal(ia, ib)
    np.testing.assert_allclose(da, db_)
    np.testing.assert_allclose(fa, fb)
    assert fa.shape == (24,)


def test_target_shapes():
    db, y = data(2, 7, 3000), data(1, 7, 600, seed=1)[0]
    for target, shape in [(6, (24,)), ("all", (7, 24)), ([0, 6], (2, 24))]:
        f = AnalogForecaster(window=48, k=10, horizon=24, database=db, target=target).fit(y)
        idx, _ = f.neighbours(y)
        assert f.continuations(y, idx).shape == (len(idx),) + shape
        assert f.series_to_series_forecast(y, 24).shape == shape
        assert np.isfinite(f.series_to_series_forecast(y, 24)).all()


def test_target_only_weight_is_univariate():
    db, y = data(2, 7, 3000), data(1, 7, 600, seed=1)[0]
    w = np.zeros(7)
    w[6] = 1.0
    multi = AnalogForecaster(window=48, k=10, horizon=24, database=db, target=6, channel_weights=w).fit(y)
    uni = AnalogForecaster(window=48, k=10, horizon=24, database=db[:, 6]).fit(y[6])
    im, dm, fm = forecast(multi, y)
    iu, du, fu = forecast(uni, y[6])
    np.testing.assert_array_equal(im, iu)
    np.testing.assert_allclose(dm, du)
    np.testing.assert_allclose(fm, fu)


def test_none_weights_equal_ones():
    db, y = data(2, 7, 3000), data(1, 7, 600, seed=1)[0]
    a = AnalogForecaster(window=48, k=10, horizon=24, database=db, target=6).fit(y)
    b = AnalogForecaster(window=48, k=10, horizon=24, database=db, target=6, channel_weights=np.ones(7)).fit(y)
    ia, da, _ = forecast(a, y)
    ib, db_, _ = forecast(b, y)
    np.testing.assert_array_equal(ia, ib)
    np.testing.assert_allclose(da, db_)


def test_flat_covariate_channel_is_finite():
    db, y = data(2, 7, 3000), data(1, 7, 600, seed=1)[0]
    y[3] = 1.5                                            # a constant covariate, not a target
    for w in (None, np.ones(7)):
        f = AnalogForecaster(window=48, k=10, horizon=24, database=db, target=6, channel_weights=w).fit(y)
        idx, dist, yhat = forecast(f, y)
        assert len(idx) == 10 and np.isfinite(dist).all() and np.isfinite(yhat).all()


def test_flat_target_channel_window_is_never_matched():
    db, y = data(1, 3, 2000), data(1, 3, 300, seed=1)[0]
    db[0, 1, 500:700] = 0.0                               # channel 1 is flat there
    f = AnalogForecaster(window=48, k=20, horizon=24, database=db, target=[0, 1]).fit(y)
    assert f.flat_[0, 520:640].all()
    idx, _ = f.neighbours(y)
    assert not ((idx[:, 1] >= 500) & (idx[:, 1] <= 652)).any()
    g = AnalogForecaster(window=48, k=20, horizon=24, database=db, target=0).fit(y)
    assert not g.flat_[0, 520:640].any()                  # a covariate may be flat


def test_channel_mismatch():
    db = data(2, 7, 1000)
    f = AnalogForecaster(window=48, k=5, horizon=24, database=db, target=6).fit(db[0])
    with pytest.raises(ValueError):
        f.neighbours(db[0, :6, :200])
    with pytest.raises(ValueError):
        f.neighbours(db[0, 0, :200])                      # a single channel on a 7-channel database
    with pytest.raises(ValueError):
        AnalogForecaster(window=48, k=5, horizon=24, database=db).fit(db[0, :6])
    with pytest.raises(ValueError):
        AnalogForecaster(window=48, k=5, horizon=24, database=db, target=7).fit(db[0])
    with pytest.raises(ValueError):
        AnalogForecaster(window=48, k=5, horizon=24, database=db, channel_weights=np.ones(6)).fit(db[0])


def test_multichannel_own_series_archive():
    y = data(1, 3, 600)[0]
    f = AnalogForecaster(window=24, k=5, horizon=12, target="all").fit(y)
    assert f.db_.shape == (1, 3, 600)
    assert f.series_to_series_forecast(y[:, :400], 12).shape == (3, 12)


def test_band_is_univariate():
    db, y = data(2, 3, 800), data(1, 3, 300, seed=1)[0]
    f = AnalogForecaster(window=24, k=5, horizon=12, database=db, target=[0, 1]).fit(y)
    with pytest.raises(NotImplementedError):
        f.fit_interval(y[None, :, -24:], np.zeros((1, 12)), [f.neighbours(y)[0]])
