"""neuralforecast models (Nixtla), trained on the series, as aeon forecasters."""

from __future__ import annotations

import logging
import warnings

import numpy as np

from foundation._base import WrappedForecaster, default_device

MODELS = ("DLinear", "NLinear", "PatchTST", "NHITS", "NBEATS")


class NeuralForecastForecaster(WrappedForecaster):
    """A neuralforecast model trained on the series passed to ``fit``.

    Settings fixed in advance (the paper protocol, ``lssh98-deep-neuralforecast/
    defaults-standard-scaling``): neuralforecast's defaults for training steps and
    learning rate (5,000 at 1e-4 for DLinear, NLinear and PatchTST; 1,000 at 1e-3 for
    NBEATS and NHITS), standard scaling, seed 0. Departures from the defaults: the input
    window ``min(512, max(48, 4 * period), max(8, n // 4))`` (no default exists); NBEATS
    with three identity stacks (its default stacks fail one step ahead); DLinear's moving
    average cut to the largest odd number below a window of 25 points or fewer.
    ``predict(y)`` applies the trained network to the last input window of ``y`` without
    retraining.

    Parameters
    ----------
    model : {"DLinear", "NLinear", "PatchTST", "NHITS", "NBEATS"}, default="NBEATS"
    period : int, default=1
        Seasonal period, used only to size the input window.
    input_size : int or None
        Overrides the input window rule.
    max_steps, learning_rate : int, float or None, default=None
        ``None`` keeps neuralforecast's default for the model.
    model_kwargs : dict or None
        Extra keyword arguments for the neuralforecast model.
    random_state : int, default=0
    horizon, device
        See ``WrappedForecaster``. The forecast is neuralforecast's point output.
    """

    def __init__(self, model="NBEATS", period=1, input_size=None, max_steps=None,
                 learning_rate=None, model_kwargs=None, random_state=0, horizon=1, device=None):
        self.model = model
        self.period = period
        self.input_size = input_size
        self.max_steps = max_steps
        self.learning_rate = learning_rate
        self.model_kwargs = model_kwargs
        self.random_state = random_state
        super().__init__(horizon=horizon, context_length=None, quantile=None, device=device)

    def _load(self):
        return None

    def _network(self, n):
        import neuralforecast.models as nfm

        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, saw {self.model!r}")
        inp = self.input_size or int(min(512, max(48, 4 * int(self.period)), max(8, n // 4)))
        kw = dict(h=self.horizon, input_size=inp, scaler_type="standard",
                  random_seed=self.random_state,
                  enable_progress_bar=False, enable_model_summary=False, logger=False,
                  accelerator="gpu" if self.device_.startswith("cuda") else "cpu", devices=1)
        if self.max_steps is not None:
            kw["max_steps"] = self.max_steps
        if self.learning_rate is not None:
            kw["learning_rate"] = self.learning_rate
        if self.model == "DLinear" and inp <= 25:
            kw["moving_avg_window"] = inp - 1 if (inp - 1) % 2 else inp - 2
        elif self.model == "NBEATS":
            kw["stack_types"] = ["identity"] * 3
        kw.update(self.model_kwargs or {})
        self.input_size_ = inp
        return getattr(nfm, self.model)(**kw)

    @staticmethod
    def _frame(y):
        import pandas as pd

        return pd.DataFrame({"unique_id": "s", "ds": np.arange(y.size), "y": y})

    def _fit(self, y, exog=None):
        from neuralforecast import NeuralForecast

        warnings.filterwarnings("ignore")
        for name in ("pytorch_lightning", "lightning", "lightning.pytorch", "neuralforecast"):
            logging.getLogger(name).setLevel(logging.ERROR)
        self.device_ = default_device(self.device)
        y = self._context(y)
        self.model_ = NeuralForecast(models=[self._network(y.size)], freq=1)
        self.model_.fit(self._frame(y))
        return self

    def _paths(self, contexts, steps):
        if steps > self.horizon:
            raise ValueError(f"trained for {self.horizon} steps, asked for {steps}")
        out = [self.model_.predict(df=self._frame(c)).iloc[:steps, -1].to_numpy(np.float64)
               for c in contexts]
        return np.stack(out)

    def predict_batch(self, ys, steps=None):
        raise NotImplementedError("neuralforecast models are trained per series; use forecast")
