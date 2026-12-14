"""External forecasters wrapped as aeon forecasters.

Pretrained foundation models (zero-shot, optionally fine-tuned) and neuralforecast's
networks, each a subclass of aeon's ``BaseForecaster``: ``fit(y)``, ``predict(y)``
(``horizon`` steps ahead) and ``forecast(y)`` work as for aeon's own forecasters. Each
also has ``forecast_path(y, steps)`` for the model's native multi-step forecast and
``predict_batch(ys, steps)`` for many series in one pass.

The heavy dependencies are imported only when a model is loaded, and they live in
separate environments (``envs/``): Chronos-2, TiRex and neuralforecast in
``wind-fm``; Moirai, which pins torch < 2.5, in ``wind-moirai``.
"""

from foundation._base import WrappedForecaster
from foundation._chronos import Chronos2Forecaster
from foundation._moirai import MoiraiForecaster
from foundation._neuralforecast import NeuralForecastForecaster
from foundation._tirex import TiRexForecaster

__all__ = [
    "WrappedForecaster",
    "Chronos2Forecaster",
    "TiRexForecaster",
    "MoiraiForecaster",
    "NeuralForecastForecaster",
]
