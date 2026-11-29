"""Future covariates: known values over the horizon, compared with those after each candidate window."""

import numpy as np
import pytest

from analogs import AnalogForecaster


def walk(n_series=1, n=800, seed=0):
    return np.random.default_rng(seed).standard_normal((n_series, n)).cumsum(1)


def setup(seed=0, n=800, n_exog=2):
    rng = np.random.default_rng(seed)
    return walk(1, n, seed)[0], rng.standard_normal((n, n_exog)), rng.standard_normal((12, n_exog))


def zn(a):
    return (a - a.mean()) / a.std()


def test_distance_is_window_plus_scaled_covariates():
    # brute force: z-normalised window distance + squared distance of the covariates over the horizon, each
    # covariate divided by its std over the archive; the best match is the argmin over every admissible window
    y, x, fut = setup(1)
    W, H = 24, 12
    f = AnalogForecaster(window=W, k=5, horizon=H).fit(y, exog=x)
    q = y[-W:]
    sd = x.std(0)
    n_pos = len(y) - W - H + 1
    d = np.array([((zn(q) - zn(y[p:p + W])) ** 2).sum() + (((fut - x[p + W:p + W + H]) / sd) ** 2).sum()
                  for p in range(n_pos)])
    idx, dist = f.neighbours(q, exog=fut)
    assert idx[0, 1] == np.argmin(d)
    np.testing.assert_allclose(dist, d[idx[:, 1]], rtol=1e-6, atol=1e-6)


def test_distance_with_channel_and_covariate_weights():
    # brute force: sum_c w_c * (z-normalised distance of channel c) + sum_e v_e * ((future_e - x_e) / sd_e)^2
    rng = np.random.default_rng(13)
    W, H, n = 24, 12, 700
    db = rng.standard_normal((2, n)).cumsum(1)                 # 2 channels: the target, then a past covariate
    x = rng.standard_normal((n, 2))
    fut = rng.standard_normal((H, 2))
    w, v = np.array([1.0, 0.3]), np.array([2.0, 0.5])
    f = AnalogForecaster(window=W, k=5, horizon=H, channel_weights=w, exog_weights=v).fit(db, exog=x)
    q, sd = db[:, -W:], x.std(0)
    d = np.array([sum(w[c] * ((zn(q[c]) - zn(db[c, p:p + W])) ** 2).sum() for c in range(2))
                  + (v * ((fut - x[p + W:p + W + H]) / sd) ** 2).sum() for p in range(n - W - H + 1)])
    idx, dist = f.neighbours(q, exog=fut)
    assert idx[0, 1] == np.argmin(d)
    np.testing.assert_allclose(dist, d[idx[:, 1]], rtol=1e-6, atol=1e-6)


def test_zero_exog_weight_leaves_the_covariate_out():
    y, x, fut = setup(14)
    a = AnalogForecaster(window=24, k=5, horizon=12, exog_weights=[1.0, 0.0]).fit(y, exog=x)
    b = AnalogForecaster(window=24, k=5, horizon=12).fit(y, exog=x[:, :1])
    ia, da = a.neighbours(y, exog=fut)
    ib, db = b.neighbours(y, exog=fut[:, :1])
    np.testing.assert_array_equal(ia, ib)
    np.testing.assert_allclose(da, db)


@pytest.mark.parametrize("weights", [[1.0], [1.0, -1.0], [0.0, 0.0], [1.0, np.nan]])
def test_exog_weights_must_be_valid(weights):
    y, x, _ = setup(15)
    with pytest.raises(ValueError, match="exog_weights"):
        AnalogForecaster(window=24, k=5, horizon=12, exog_weights=weights).fit(y, exog=x)


def test_exog_weights_need_covariates():
    y, _, _ = setup(16)
    with pytest.raises(ValueError, match="no covariates"):
        AnalogForecaster(window=24, k=5, horizon=12, exog_weights=[1.0]).fit(y)


def test_covariates_change_the_matches():
    y, x, fut = setup(2)
    f = AnalogForecaster(window=24, k=5, horizon=12).fit(y, exog=x)
    g = AnalogForecaster(window=24, k=5, horizon=12).fit(y)
    assert not np.array_equal(f.neighbours(y, exog=fut)[0], g.neighbours(y)[0])


def test_a_known_future_decides_the_forecast():
    # days of a sine wave; a day's level is 3 if its flag is set, and the flags are known in advance. Raw windows
    # find days with the same flag as today; only the covariate tells which of them had tomorrow's flag
    rng = np.random.default_rng(3)
    n_days, P = 200, 24
    flags = rng.integers(0, 2, n_days)
    x = np.repeat(flags, P).astype(float)
    y = np.tile(np.sin(2 * np.pi * np.arange(P) / P), n_days) + 3 * x + 0.01 * rng.standard_normal(n_days * P)
    end = 150 * P                                                     # the archive: the first 150 days
    with_x = AnalogForecaster(window=P, k=5, horizon=P, normalize=False, database=y[None, :end],
                              database_exog=x[None, :end]).fit(y[:end])
    without = AnalogForecaster(window=P, k=5, horizon=P, normalize=False, database=y[None, :end]).fit(y[:end])
    err_with, err_without = [], []
    for day in range(151, n_days - 1):
        t = day * P
        truth = y[t:t + P]
        err_with.append(((with_x.series_to_series_forecast(y[:t], P, exog=x[t:t + P]) - truth) ** 2).mean())
        err_without.append(((without.series_to_series_forecast(y[:t], P) - truth) ** 2).mean())
    assert np.mean(err_with) < 0.01 < 0.5 < np.mean(err_without)


def test_own_series_equals_database():
    y, x, fut = setup(4)
    a = AnalogForecaster(window=24, k=5, horizon=12).fit(y, exog=x)
    b = AnalogForecaster(window=24, k=5, horizon=12, database=y[None], database_exog=x.T[None]).fit(y)
    ia, da = a.neighbours(y, exog=fut)
    ib, db = b.neighbours(y, exog=fut)
    np.testing.assert_array_equal(ia, ib)
    np.testing.assert_allclose(da, db)


def test_one_covariate_as_a_1d_array():
    y, x, fut = setup(5, n_exog=1)
    a = AnalogForecaster(window=24, k=5, horizon=12).fit(y, exog=x[:, 0])
    b = AnalogForecaster(window=24, k=5, horizon=12).fit(y, exog=x)
    np.testing.assert_allclose(a.predict(y, exog=fut[:, 0]), b.predict(y, exog=fut))
    np.testing.assert_allclose(a.series_to_series_forecast(y, 12, exog=fut[:, 0]),
                               b.series_to_series_forecast(y, 12, exog=fut))


def test_aeon_forecast_takes_the_rows_ahead_too():
    y, x, fut = setup(6)
    f = AnalogForecaster(window=24, k=5, horizon=12)
    got = f.forecast(y, exog=np.vstack([x, fut]))
    assert f.is_fitted
    assert got == AnalogForecaster(window=24, k=5, horizon=12).fit(y, exog=x).predict(y, exog=fut)
    with pytest.raises(ValueError, match="ahead"):
        AnalogForecaster(window=24, k=5, horizon=12).forecast(y, exog=x)


def test_aeon_direct_forecast_with_covariates():
    y, x, fut = setup(7)
    got = AnalogForecaster(window=24, k=5, horizon=1).direct_forecast(y, 3, exog=np.vstack([x, fut[:3]]))
    want = [AnalogForecaster(window=24, k=5, horizon=j).fit(y, exog=x).predict(y, exog=fut[:j]) for j in (1, 2, 3)]
    np.testing.assert_allclose(got, want)


def test_aeon_iterative_forecast_with_covariates():
    y, x, fut = setup(8)
    got = AnalogForecaster(window=24, k=5, horizon=1).iterative_forecast(y, 4, exog=x, future_exog=fut[:4])
    f = AnalogForecaster(window=24, k=5, horizon=1).fit(y, exog=x)
    want, z = [], y
    for i in range(4):
        want.append(f.predict(z, exog=fut[i:i + 1]))
        z = np.append(z, want[-1])
    np.testing.assert_allclose(got, want)


def test_band_with_covariates():
    y, x, fut = setup(9, n=1500)
    f = AnalogForecaster(window=24, k=10, horizon=12, database=y[None, :1000],
                         database_exog=x.T[None, :, :1000]).fit(y[:1000])
    origins = np.arange(1100, 1480, 12)
    qs = [y[t - 24:t] for t in origins]
    idx = [f.neighbours(q, exog=x[t:t + 12])[0] for q, t in zip(qs, origins)]
    f.fit_interval(qs, [y[t:t + 12] for t in origins], idx, coverage=0.8)
    lo, hi = f.predict_interval(y, exog=fut)
    assert lo.shape == hi.shape == (12,) and (lo <= hi).all()


def test_multichannel_query_with_covariates():
    rng = np.random.default_rng(10)
    db = rng.standard_normal((2, 3, 900)).cumsum(-1)
    xdb = rng.standard_normal((2, 2, 900))
    f = AnalogForecaster(window=24, k=5, horizon=12, database=db, database_exog=xdb, target="all").fit(db[0])
    assert f.series_to_series_forecast(db[1, :, :500], 12, exog=xdb[1, :, 500:512].T).shape == (3, 12)


def test_constant_covariate_is_finite():
    y, x, fut = setup(11)
    x[:, 1], fut[:, 1] = 2.0, 2.0
    f = AnalogForecaster(window=24, k=5, horizon=12).fit(y, exog=x)
    assert f.exog_scale_[1] == 1.0
    assert np.isfinite(f.neighbours(y, exog=fut)[1]).all()


def test_covariate_errors():
    y, x, fut = setup(12)
    plain = AnalogForecaster(window=24, k=5, horizon=12).fit(y)
    with pytest.raises(ValueError, match="without covariates"):
        plain.neighbours(y, exog=fut)
    f = AnalogForecaster(window=24, k=5, horizon=12).fit(y, exog=x)
    with pytest.raises(ValueError, match="pass exog"):
        f.predict(y)
    with pytest.raises(ValueError, match="exog must be"):
        f.neighbours(y, exog=fut[:6])                                   # 6 rows, not the horizon's 12
    with pytest.raises(ValueError, match="exog must be"):
        f.neighbours(y, exog=fut[:, :1])                                # 1 covariate, not 2
    with pytest.raises(ValueError, match="exog must be"):
        AnalogForecaster(window=24, k=5, horizon=12).fit(y, exog=x[:-1])  # not aligned with y
    with pytest.raises(ValueError, match="finite"):
        AnalogForecaster(window=24, k=5, horizon=12).fit(y, exog=np.where(x > 2, np.nan, x))
    with pytest.raises(ValueError, match="needs a database"):
        AnalogForecaster(window=24, k=5, horizon=12, database_exog=x.T[None]).fit(y)
    with pytest.raises(ValueError, match="database_exog"):
        AnalogForecaster(window=24, k=5, horizon=12, database=y[None]).fit(y, exog=x)
    with pytest.raises(ValueError, match="database_exog must be"):
        AnalogForecaster(window=24, k=5, horizon=12, database=y[None], database_exog=x.T[None, :, :-1]).fit(y)
