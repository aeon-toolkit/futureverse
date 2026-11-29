"""aeon's MASS with a candidate mask and optional per-channel weights, and the causal mask of a forecast origin."""

import numpy as np
from aeon.similarity_search.subsequence import MASS
from aeon.similarity_search.subsequence._commons import _extract_top_k_from_dist_profile
from aeon.utils.numba.general import AEON_NUMBA_STD_THRESHOLD


def check_weights(weights, n, name):
    """weights as a float array of n values: finite, non-negative, not all zero."""
    w = np.asarray(weights, float).ravel()
    if len(w) != n:
        raise ValueError(f"{name} has {len(w)} values, expected {n}")
    if not (np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0):
        raise ValueError(f"{name} must be finite and non-negative, not all zero, got {weights!r}")
    return w


class MaskedMASS(MASS):
    """aeon's MASS with a per-call candidate mask, an added distance profile and per-channel weights.

    `predict(X, k, mask=m, extra=d)`: candidates flagged by m (broadcastable to (n_cases, n_candidates)) are never
    returned, even with `inverse_distance=True`; d (n_cases, n_candidates) is added to the distance before the top
    k. Fewer than k matches come back when fewer are admissible. aeon's exclusion zone is kept.

    Parameters
    ----------
    length : int
        Length of the query.
    normalize : bool, default=False
        Use the z-normalised distance.
    channel_weights : array (n_channels,), default=None
        The profile is sum_c w_c * profile_c. None: aeon's multichannel profile (all weights 1).
    """

    def __init__(self, length, normalize=False, channel_weights=None):
        self.channel_weights = channel_weights
        super().__init__(length, normalize)

    def _fit(self, X, y=None):
        super()._fit(X, y)
        if self.channel_weights is None:
            return self
        self.weights_ = check_weights(self.channel_weights, X.shape[1], "channel_weights")
        self.channels_ = [MASS(self.length, self.normalize).fit(X[:, [c]]) for c in range(X.shape[1])]
        return self

    def _profile(self, X):
        """The distance profile, (n_cases, n_candidates), before any mask."""
        if self.channel_weights is None:
            return super().compute_distance_profile(X)
        return sum(w * m.compute_distance_profile(X[[c]])
                   for c, (w, m) in enumerate(zip(self.weights_, self.channels_)))

    @staticmethod
    def _masked(dist, mask=None):
        """dist with the candidates flagged by `mask` set to inf (in place)."""
        if mask is not None:
            dist[np.broadcast_to(mask, dist.shape)] = np.inf
        return dist

    def compute_distance_profile(self, X, mask=None):
        return self._masked(self._profile(X), mask)

    def _predict(self, X, k=1, dist_threshold=np.inf, allow_trivial_matches=False, exclusion_factor=0.5,
                 inverse_distance=False, X_index=None, mask=None, extra=None):
        # aeon's BaseDistanceProfileSearch._predict, with the mask applied after the optional inverse transform (aeon
        # ranks 1 / (d + eps), where a masked d = inf would rank first) and a threshold below inf (aeon keeps any
        # candidate whose distance is not above the threshold, so inf would fill up k)
        self._check_query_length(X)
        dist = self._profile(X)
        if extra is not None:
            if np.shape(extra) != dist.shape:
                raise ValueError(f"extra must be a distance profile of shape {dist.shape}, got {np.shape(extra)}")
            dist = dist + extra
        if inverse_distance:
            dist = 1.0 / (dist + AEON_NUMBA_STD_THRESHOLD)
        dist = self._masked(dist, mask)
        exclusion_size = int(self.length * exclusion_factor)
        if X_index is not None:                                       # the query's own place and its exclusion zone
            self._check_X_index(X_index)
            i_case, i_timepoint = X_index
            dist[i_case, max(0, i_timepoint - exclusion_size): i_timepoint + exclusion_size + 1] = np.inf
        k = dist.size if k == np.inf else min(k, dist.size)
        return _extract_top_k_from_dist_profile(dist, k, min(dist_threshold, np.finfo(float).max),
                                                allow_trivial_matches, exclusion_size)


def causal_mask(origin, window, horizon, n_positions):
    """(n_positions,) bool, True where a window's `horizon` continuation ends after `origin`.

    p + window + horizon > origin, so build one mask per horizon."""
    return np.arange(n_positions) + window + horizon > origin
