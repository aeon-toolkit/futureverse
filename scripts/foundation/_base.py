"""Shared base for the wrapped forecasters (pretrained foundation models and neuralforecast)."""

from __future__ import annotations

from abc import abstractmethod

import numpy as np
from aeon.forecasting.base import BaseForecaster

# One loaded network per (class, model id, device): clones and refits reuse it.
_MODELS: dict[tuple, object] = {}


def default_device(device: str | None) -> str:
    if device is not None:
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class WrappedForecaster(BaseForecaster):
    """aeon forecaster around an external model that forecasts a whole path at once.

    ``predict(y)`` returns the forecast ``horizon`` steps ahead of ``y``, as every aeon
    forecaster does. ``forecast_path(y, steps)`` returns the model's own multi-step
    forecast (steps 1..``steps``), and ``predict_batch(ys, steps)`` does the same for a
    list of series of any lengths, batched on the device where the model allows it.

    Subclasses implement ``_paths(contexts, steps) -> ndarray (n_series, steps)``.

    Parameters
    ----------
    horizon : int, default=1
        Steps ahead of the value ``predict`` returns.
    context_length : int or None, default=None
        Most recent points passed to the model; ``None`` passes the whole series and
        leaves any truncation to the model.
    quantile : float or None, default=0.5
        Quantile used as the point forecast; ``None`` uses the model's mean, where it
        has one.
    device : str or None, default=None
        ``"cuda"``, ``"cpu"``, ...; ``None`` picks CUDA when available.
    """

    _tags = {
        "capability:horizon": True,
        "fit_is_empty": False,
        "y_inner_type": "np.ndarray",
    }

    def __init__(self, horizon=1, context_length=None, quantile=0.5, device=None):
        self.context_length = context_length
        self.quantile = quantile
        self.device = device
        super().__init__(horizon=horizon, axis=1)

    # aeon interface -----------------------------------------------------------------
    def _fit(self, y, exog=None):
        self.device_ = default_device(self.device)
        self.model_ = self._load()
        return self

    def _predict(self, y, exog=None):
        return float(self._paths([self._context(y)], self.horizon)[0, -1])

    # multi-step and batched ---------------------------------------------------------
    def forecast_path(self, y, steps=None) -> np.ndarray:
        """Fit to ``y`` and return the forecasts 1..``steps`` (default ``horizon``) ahead."""
        self.fit(y)
        return self._paths([self._context(y)], self._steps(steps))[0]

    def predict_batch(self, ys, steps=None) -> np.ndarray:
        """Zero-shot forecasts 1..``steps`` ahead of each series in ``ys``, shape (n, steps).

        Zero-shot models load their weights here if needed; a model that trains in
        ``fit`` (fine-tuning) must be fitted first and uses the weights from that fit.
        """
        if self._trains_in_fit():
            self._check_is_fitted()
        elif not getattr(self, "is_fitted", False):
            self.device_ = default_device(self.device)
            self.model_ = self._load()
            self.is_fitted = True
        return self._paths([self._context(y) for y in ys], self._steps(steps))

    # helpers ------------------------------------------------------------------------
    def _trains_in_fit(self) -> bool:
        return False

    def _steps(self, steps) -> int:
        steps = self.horizon if steps is None else int(steps)
        if steps < 1:
            raise ValueError(f"steps must be at least 1, saw {steps}")
        return steps

    def _context(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        if y.ndim > 2 or (y.ndim == 2 and min(y.shape) != 1):
            raise ValueError(f"univariate series only, saw shape {y.shape}")
        y = y.ravel()
        if self.context_length is not None:
            y = y[-int(self.context_length) :]
        return y

    def _cached(self, key, loader):
        key = (type(self).__name__, *key)
        if key not in _MODELS:
            _MODELS[key] = loader()
        return _MODELS[key]

    @abstractmethod
    def _load(self): ...

    @abstractmethod
    def _paths(self, contexts: list[np.ndarray], steps: int) -> np.ndarray: ...
