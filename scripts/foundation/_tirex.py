"""TiRex (NX-AI, tirex-ts) as an aeon forecaster."""

from __future__ import annotations

import numpy as np

from foundation._base import WrappedForecaster

_LEVELS = np.round(np.arange(0.1, 1.0, 0.1), 1)  # TiRex's nine output quantiles


class TiRexForecaster(WrappedForecaster):
    """TiRex, zero-shot. The point forecast is one of its quantiles 0.1..0.9 or its mean.

    Series are passed one at a time (TiRex batches need equal lengths), as in the
    2026-11-23 runs.

    Parameters
    ----------
    model : str, default="NX-AI/TiRex"
    horizon, context_length, quantile, device
        See ``WrappedForecaster``; ``quantile`` must be one of 0.1, 0.2, ..., 0.9.
    """

    def __init__(self, model="NX-AI/TiRex", horizon=1, context_length=None, quantile=0.5,
                 device=None):
        self.model = model
        super().__init__(horizon, context_length, quantile, device)

    def _load(self):
        if self.quantile is not None and not np.isclose(_LEVELS, self.quantile).any():
            raise ValueError(f"TiRex gives quantiles 0.1..0.9 only, saw {self.quantile}")
        from tirex import load_model

        return self._cached((self.model, self.device_),
                            lambda: load_model(self.model, device=self.device_))

    def _paths(self, contexts, steps):
        import torch

        out = []
        for c in contexts:
            quant, mean = self.model_.forecast(
                context=torch.tensor(c, dtype=torch.float32)[None], prediction_length=steps
            )
            if self.quantile is None:
                out.append(np.asarray(mean, dtype=np.float64)[0])
            else:
                k = int(np.argmin(np.abs(_LEVELS - self.quantile)))
                out.append(np.asarray(quant, dtype=np.float64)[0, :, k])
        return np.stack(out)
