import numpy as np
import pytest
from aeon.similarity_search.subsequence import MASS, NaiveSubsequenceSearch
from aeon.similarity_search.whole_series import NaiveSeriesSearch

import analogs
from analogs import AnalogForecaster, MaskedMASS, causal_mask


def test_mask_never_returned():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3, 1, 300))
    q = X[1, :, 100:120]
    model = MaskedMASS(20).fit(X)
    top = model.predict(q, k=5, dist_threshold=np.finfo(float).max)[0]
    assert (1, 100) in map(tuple, top)             # without the mask, the query's own window is the best match
    mask = np.zeros((3, 281), bool)
    mask[1, 100] = True
    got = model.predict(q, k=5, dist_threshold=np.finfo(float).max, mask=mask)[0]
    assert (1, 100) not in map(tuple, got)


@pytest.mark.parametrize("normalize", [False, True])
def test_unmasked_profile_equals_aeon(normalize):
    X = np.random.default_rng(1).standard_normal((4, 3, 200))
    q = np.random.default_rng(2).standard_normal((3, 20))
    ref = MASS(20, normalize=normalize).fit(X).compute_distance_profile(q)
    got = MaskedMASS(20, normalize=normalize).fit(X).compute_distance_profile(q)
    assert got.shape == ref.shape == (4, 181)
    np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("normalize", [False, True])
def test_ones_weights_equal_aeon(normalize):
    X = np.random.default_rng(1).standard_normal((4, 3, 200))
    q = np.random.default_rng(2).standard_normal((3, 20))
    ref = MASS(20, normalize=normalize).fit(X).compute_distance_profile(q)
    got = MaskedMASS(20, normalize=normalize, channel_weights=np.ones(3)).fit(X).compute_distance_profile(q)
    np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("normalize", [False, True])
def test_zero_weight_ignores_channel(normalize):
    X = np.random.default_rng(3).standard_normal((4, 3, 200))
    q = np.random.default_rng(4).standard_normal((3, 20))
    ref = MASS(20, normalize=normalize).fit(X[:, :1]).compute_distance_profile(q[:1])
    got = MaskedMASS(20, normalize=normalize, channel_weights=np.array([1.0, 0, 0])).fit(X).compute_distance_profile(q)
    np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-8)


def test_weights_scale_each_channel():
    X = np.random.default_rng(5).standard_normal((2, 2, 100))
    q = np.random.default_rng(6).standard_normal((2, 10))
    per = [MASS(10).fit(X[:, c:c + 1]).compute_distance_profile(q[c:c + 1]) for c in range(2)]
    got = MaskedMASS(10, channel_weights=np.array([0.7, 0.3])).fit(X).compute_distance_profile(q)
    np.testing.assert_allclose(got, 0.7 * per[0] + 0.3 * per[1], rtol=1e-8, atol=1e-8)


def test_weights_length_must_match_channels():
    X = np.random.default_rng(8).standard_normal((2, 3, 50))
    with pytest.raises(ValueError):
        MaskedMASS(10, channel_weights=np.ones(2)).fit(X)


@pytest.mark.parametrize("weights", [[1.0, -5.0, 0.0], [1.0, np.nan, 0.0], [0.0, 0.0, 0.0], [1.0, np.inf, 0.0]])
def test_channel_weights_must_be_valid(weights):
    X = np.random.default_rng(14).standard_normal((2, 3, 100))
    with pytest.raises(ValueError):
        MaskedMASS(10, channel_weights=np.array(weights)).fit(X)


@pytest.mark.parametrize("weights", [None, np.array([1.0, 0.0])])
def test_masked_candidates_are_inf(weights):
    X = np.random.default_rng(7).standard_normal((2, 2, 100))
    q = X[0, :, 10:20]
    model = MaskedMASS(10, channel_weights=weights).fit(X)
    mask = np.zeros((2, 91), bool)
    mask[0, 10] = True
    prof = model.compute_distance_profile(q, mask=mask)
    assert np.isinf(prof[0, 10]) and np.isfinite(prof).sum() == prof.size - 1


def test_extra_profile_is_added_before_the_top_k():
    X = np.random.default_rng(15).standard_normal((2, 1, 300))
    q = X[0, :, 50:70]
    model = MaskedMASS(20, normalize=True).fit(X)
    extra = np.zeros((2, 281))
    extra[1, 200] = -1e6                                        # makes one far window the best by a mile
    idx, dist = model.predict(q, k=3, extra=extra)
    assert tuple(idx[0]) == (1, 200)
    np.testing.assert_allclose(dist[0], model.compute_distance_profile(q)[1, 200] - 1e6)
    with pytest.raises(ValueError, match="extra"):
        model.predict(q, k=3, extra=np.zeros((2, 280)))


def test_exclusion_zone_kept():
    X = np.random.default_rng(9).standard_normal((1, 1, 400))
    q = X[0, :, 50:70]
    model = MaskedMASS(20, normalize=True).fit(X)
    idx, _ = model.predict(q, k=10, dist_threshold=np.finfo(float).max)
    pos = np.sort(idx[:, 1])
    assert len(pos) > 1 and np.diff(pos).min() > 20 // 2


def test_causal_mask_depends_on_horizon():
    m168 = causal_mask(1000, 48, 168, 1200)
    assert m168.dtype == bool and m168.shape == (1200,)
    assert m168[785] and not m168[784]
    m24 = causal_mask(1000, 48, 24, 1200)
    assert not m24[928] and m24[929]


@pytest.mark.parametrize("weights", [None, np.array([1.0, 0.5])])
@pytest.mark.parametrize("shape", ["1d", "row", "full"])
def test_broadcastable_causal_mask(weights, shape):
    X = np.random.default_rng(10).standard_normal((3, 2, 100))
    q = X[0, :, 10:20]
    n = 91
    m1 = causal_mask(60, 10, 5, n)
    mask = {"1d": m1, "row": m1[None, :], "full": np.broadcast_to(m1, (3, n)).copy()}[shape]
    prof = MaskedMASS(10, channel_weights=weights).fit(X).compute_distance_profile(q, mask=mask)
    assert prof.shape == (3, n)
    assert np.isinf(prof[:, m1]).all() and np.isfinite(prof[:, ~m1]).all()


def test_mask_of_wrong_shape_raises():
    X = np.random.default_rng(11).standard_normal((3, 1, 100))
    model = MaskedMASS(10).fit(X)
    with pytest.raises(ValueError):     # n_cases values, not n_candidates: must not silently mask rows
        model.compute_distance_profile(X[0, :, :10], mask=np.zeros(3, bool))


def _three_admissible():
    """A MaskedMASS on one random series whose mask leaves three admissible windows, far apart, and a query."""
    X = np.random.default_rng(12).standard_normal((1, 1, 400))
    mask = np.ones((1, 381), bool)
    mask[0, [10, 150, 300]] = False
    return MaskedMASS(20, normalize=True).fit(X), mask, X[0, :, 60:80]


@pytest.mark.parametrize("inverse", [False, True])
def test_masked_never_returned_with_aeon_defaults(inverse):
    # aeon keeps a candidate unless its distance is above dist_threshold (default inf), and with inverse_distance a
    # masked candidate (inf) would rank first: with k larger than the admissible count, only those three come back
    model, mask, q = _three_admissible()
    idx, dist = model.predict(q, k=10, inverse_distance=inverse, mask=mask)
    assert set(map(tuple, idx.tolist())) == {(0, 10), (0, 150), (0, 300)} and np.isfinite(dist).all()


def test_mask_per_call():
    # predict(..., mask=m) hides the windows of this call only: no shared state
    model, mask, q = _three_admissible()
    idx, _ = model.predict(q, k=10, mask=mask)
    assert set(map(tuple, idx.tolist())) == {(0, 10), (0, 150), (0, 300)}
    assert len(model.predict(q, k=10)[0]) == 10                     # the next call, without a mask, sees every window


def test_x_index_still_hides_the_query():
    X = np.random.default_rng(13).standard_normal((1, 1, 300))
    model = MaskedMASS(20, normalize=True).fit(X)
    idx, _ = model.predict(X[0, :, 100:120], k=5, X_index=(0, 100))
    assert (np.abs(idx[:, 1] - 100) > 10).all()


def held(obj):
    """The attribute values of obj, lists and tuples unpacked one level."""
    for v in vars(obj).values():
        yield from v if isinstance(v, (list, tuple)) else [v]


def test_searches_are_mass():
    # the package supports AnalogForecaster on aeon's MASS only: no naive subsequence or whole-series search anywhere
    rng = np.random.default_rng(0)
    y = rng.standard_normal(400).cumsum()
    db3 = rng.standard_normal((2, 3, 300)).cumsum(-1)
    plain = AnalogForecaster(window=24, k=5, horizon=12).fit(y)
    weighted = AnalogForecaster(window=24, k=5, horizon=12, database=db3, channel_weights=[1.0, 2.0, 0.5]).fit(db3[0])
    covariate = AnalogForecaster(window=24, k=5, horizon=12).fit(y, exog=rng.standard_normal((400, 2)))
    for f in (plain, weighted, covariate):
        assert isinstance(f.search_, MASS) and isinstance(f.search_, MaskedMASS)
        for obj in (f, f.search_):
            assert not any(isinstance(v, (NaiveSubsequenceSearch, NaiveSeriesSearch)) for v in held(obj))
    assert len(weighted.search_.channels_) == 3 and all(type(m) is MASS for m in weighted.search_.channels_)
    assert type(covariate.exog_search_) is MASS
    assert "SampleAnalogForecaster" not in analogs.__all__ and "make_samples" not in analogs.__all__
