"""Moirai 2.0 (Salesforce, uni2ts 2.0) as an aeon forecaster.

uni2ts pins torch < 2.5 and numpy 1.26, so it has its own environment
(``envs/moirai-requirements.txt``).
"""

from __future__ import annotations

import numpy as np

from foundation._base import WrappedForecaster


class MoiraiForecaster(WrappedForecaster):
    """Moirai 2.0, zero-shot. The point forecast is one of its quantiles or their median.

    Moirai 2.0 reads a fixed-length context: longer series are cut to the last
    ``context_length`` points and shorter ones padded (flagged as padding), as in
    ``Moirai2Forecast.predict``.

    Parameters
    ----------
    model : str, default="Salesforce/moirai-2.0-R-small"
    context_length : int, default=1680
        The model card's setting.
    batch_size : int, default=128
    horizon, quantile, device
        See ``WrappedForecaster``; ``quantile`` must be one of the model's levels
        (0.1, ..., 0.9). ``None`` also gives the 0.5 quantile (Moirai 2.0 has no mean).
    """

    def __init__(self, model="Salesforce/moirai-2.0-R-small", context_length=1680,
                 batch_size=128, horizon=1, quantile=0.5, device=None):
        self.model = model
        self.batch_size = batch_size
        super().__init__(horizon, context_length, quantile, device)

    def _load(self):
        def load():
            from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

            net = Moirai2Forecast(
                module=Moirai2Module.from_pretrained(self.model),
                prediction_length=1,
                context_length=int(self.context_length),
                target_dim=1,
                feat_dynamic_real_dim=0,
                past_feat_dynamic_real_dim=0,
            )
            return net.to(self.device_).eval()

        net = self._cached((self.model, int(self.context_length), self.device_), load)
        levels = np.asarray(net.module.quantile_levels, dtype=float)
        q = 0.5 if self.quantile is None else self.quantile
        if not np.isclose(levels, q).any():
            raise ValueError(f"Moirai quantile levels are {levels.tolist()}, saw {q}")
        self.quantile_index_ = int(np.argmin(np.abs(levels - q)))
        return net

    def _paths(self, contexts, steps):
        out = []
        with self.model_.hparams_context(prediction_length=steps):
            for i in range(0, len(contexts), self.batch_size):
                chunk = [c.astype(np.float32) for c in contexts[i : i + self.batch_size]]
                pred = self.model_.predict(past_target=chunk)  # (batch, quantiles, steps)
                out.append(np.asarray(pred, dtype=np.float64)[:, self.quantile_index_, :steps])
        return np.concatenate(out)
