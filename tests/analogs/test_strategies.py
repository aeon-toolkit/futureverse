import numpy as np

from analogs import AnalogForecaster


def walk(n_series=3, n=600, seed=0):
    return np.random.default_rng(seed).standard_normal((n_series, n)).cumsum(1)


def setup(seed=0):
    db = walk(4, 700, seed=seed)
    return db, db[0, 300:450]


def test_aeon_iterative_feeds_its_own_forecasts_back():
    # aeon's iterative_forecast: one fit with horizon=1, then each one-step forecast is appended to y
    db, y = setup(1)
    got = AnalogForecaster(window=24, k=8, horizon=1, database=db).iterative_forecast(y, 6)
    f = AnalogForecaster(window=24, k=8, horizon=1, database=db).fit(y)
    want, z = [], y
    for _ in range(6):
        want.append(f.series_to_series_forecast(z, 1)[0])
        z = np.append(z, want[-1])
    assert got.shape == (6,) and np.isfinite(got).all()
    np.testing.assert_allclose(got, want)


def test_direct_equals_mimo_on_same_candidates():
    db, y = setup(4)
    W, H = 24, 24
    mimo = AnalogForecaster(window=W, k=8, horizon=H, database=db).fit(y)
    want = mimo.series_to_series_forecast(y, H)
    direct = np.empty(H)
    for h in range(1, H + 1):
        f = AnalogForecaster(window=W, k=8, horizon=h, database=db).fit(y)
        forbid = np.zeros((1, db.shape[1] - h - W + 1), bool)
        forbid[:, db.shape[1] - H - W + 1:] = True         # hide the windows invalid for horizon 24
        idx, _ = f.neighbours(y, forbid=forbid)
        np.testing.assert_array_equal(idx, mimo.neighbours(y)[0])
        direct[h - 1] = f.continuations(y, idx).mean(0)[-1]
    np.testing.assert_allclose(direct, want)
