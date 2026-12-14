"""Chronos-2 (Amazon, chronos-forecasting >= 2.0) as an aeon forecaster."""

from __future__ import annotations

import shutil
import tempfile

import numpy as np

from foundation._base import WrappedForecaster


class Chronos2Forecaster(WrappedForecaster):
    """Chronos-2, zero-shot or fine-tuned on the series passed to ``fit``.

    Zero-shot (``finetune=None``), ``fit`` only loads the pretrained weights (cached
    across instances) and the forecast is the ``quantile`` of Chronos-2's predictive
    distribution. With ``finetune="full"`` or ``"lora"``, ``fit(y)`` fine-tunes a copy of
    the pretrained model on ``y`` with ``pipeline.fit`` (library defaults unless set in
    ``finetune_kwargs``) and ``predict`` uses the fine-tuned copy.

    Parameters
    ----------
    model : str, default="amazon/chronos-2"
        Hugging Face id or local path.
    finetune : {None, "full", "lora"}, default=None
    finetune_kwargs : dict or None
        Passed to ``pipeline.fit``; the 2026-11-23 runs used ``batch_size=16,
        context_length=2048``.
    batch_size : int, default=256
        Series per forward pass in ``predict_batch``.
    horizon, context_length, quantile, device
        See ``WrappedForecaster``. Chronos-2 truncates contexts to 8,192 points itself.
        With ``quantile=None`` the forecast is the pipeline's ``mean`` output, which for
        Chronos-2 (chronos-forecasting 2.3.2) is its median.

    Examples
    --------
    >>> import numpy as np
    >>> from foundation import Chronos2Forecaster
    >>> y = np.sin(np.arange(200) / 5)
    >>> f = Chronos2Forecaster(device="cpu").forecast(y)  # doctest: +SKIP
    """

    def __init__(
        self,
        model="amazon/chronos-2",
        finetune=None,
        finetune_kwargs=None,
        batch_size=256,
        horizon=1,
        context_length=None,
        quantile=0.5,
        device=None,
    ):
        self.model = model
        self.finetune = finetune
        self.finetune_kwargs = finetune_kwargs
        self.batch_size = batch_size
        super().__init__(horizon, context_length, quantile, device)

    def _load(self):
        from chronos import BaseChronosPipeline

        return self._cached(
            (self.model, self.device_),
            lambda: BaseChronosPipeline.from_pretrained(
                self.model, device_map=self.device_
            ),
        )

    def _fit(self, y, exog=None):
        super()._fit(y, exog)
        if self.finetune is None:
            return self
        if self.finetune not in ("full", "lora"):
            raise ValueError(f"finetune must be None, 'full' or 'lora', saw {self.finetune!r}")
        if self.finetune == "lora":
            try:
                import peft  # noqa: F401
            except ImportError as e:  # chronos would warn and silently fine-tune fully
                raise ImportError("finetune='lora' needs the peft package") from e
        import torch

        out = tempfile.mkdtemp(prefix="chronos2-ft-")
        try:
            self.model_ = self.model_.fit(
                [torch.tensor(self._context(y), dtype=torch.float32)],
                prediction_length=self.horizon,
                finetune_mode=self.finetune,
                output_dir=out,
                **(self.finetune_kwargs or {}),
            )
        finally:
            shutil.rmtree(out, ignore_errors=True)
        return self

    def _trains_in_fit(self):
        return self.finetune is not None

    def _paths(self, contexts, steps):
        import torch

        q = 0.5 if self.quantile is None else self.quantile
        out = []
        for i in range(0, len(contexts), self.batch_size):
            chunk = [torch.tensor(c, dtype=torch.float32) for c in contexts[i : i + self.batch_size]]
            quant, mean = self.model_.predict_quantiles(
                chunk, prediction_length=steps, quantile_levels=[q]
            )
            src = mean if self.quantile is None else [a[..., 0] for a in quant]
            out += [np.asarray(a, dtype=np.float64).reshape(-1)[:steps] for a in src]
        return np.stack(out)
