import numpy as np
import pytest

from analogs import central_range, conformal_quantile


def test_conformal_quantile_rank():
    assert conformal_quantile(np.arange(1, 11), 0.8) == 9


@pytest.mark.parametrize("coverage", [0, 1])
def test_coverage_bounds(coverage):
    with pytest.raises(ValueError):
        conformal_quantile(np.arange(10), coverage)
    with pytest.raises(ValueError):
        central_range(np.zeros((20, 5)), coverage)


def test_nan_score_rejected():
    with pytest.raises(ValueError):
        conformal_quantile(np.array([1.0, np.nan, 3.0]), 0.5)


def test_too_few_scores_rejected():
    with pytest.raises(ValueError):
        conformal_quantile(np.arange(3), 0.9)


def test_conformal_quantile_per_column():
    # scores (n, H): one threshold per hour ahead, each from the n scores of its own column
    scores = np.stack([np.arange(1, 11), 10 * np.arange(1, 11), np.arange(10, 0, -1)], 1)
    np.testing.assert_array_equal(conformal_quantile(scores, 0.8), [9, 90, 9])


def test_identical_futures_have_zero_width():
    lo, hi = central_range(np.tile(np.linspace(0, 1, 24), (20, 1)), 0.8)
    np.testing.assert_array_equal(hi - lo, 0)
