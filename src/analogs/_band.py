"""The two building blocks of the prediction band: the central range of the continuations, and the conformal margin."""

import numpy as np


def central_range(futures, coverage):
    """(lower, upper): at each step, the range that holds the central share `coverage` of the futures (..., k, H)."""
    if not 0 < coverage < 1:
        raise ValueError("coverage must be strictly between 0 and 1")
    return np.quantile(futures, [(1 - coverage) / 2, (1 + coverage) / 2], axis=-2)


def conformal_quantile(scores, coverage):
    """Split-conformal threshold: the ceil((n + 1) * coverage)-th smallest of n scores along the first axis.

    Scores (n, H) give one threshold per column, shape (H,)."""
    if not 0 < coverage < 1:
        raise ValueError("coverage must be strictly between 0 and 1")
    s = np.sort(np.asarray(scores, float), axis=0)
    if s.ndim == 0:
        raise ValueError("scores must hold one value per held-out forecast along the first axis")
    if not np.isfinite(s).all():
        raise ValueError("the held-out scores must be finite (no missing value)")
    rank = int(np.ceil((len(s) + 1) * coverage))
    if rank > len(s):
        raise ValueError(f"{len(s)} held-out values are too few for a coverage of {coverage:.2%}")
    return s[rank - 1]
