"""The analog (k-nearest-window) forecaster as the ``Analog`` entry of the M4 and LSSH-99 runs.

``AnalogForecaster`` (``src/analogs``) finds the k windows of the training
series closest to its last ``window`` values and forecasts the weighted mean of
the ``h`` values that followed each. Settings per series:

- window: the seasonal period m if m > 1, else 5 (tsfknn 0.7.1's default lags,
  1:m or 1:5; its PACF-selected lags are not contiguous, so they are not used),
  capped at n - h so the series holds one window and its continuation.
- k = 20 (the class default; fewer come back when fewer windows are
  admissible), weights="distance": each continuation weighted by 1 / d, d the
  Euclidean distance of its match (tsfknn's cf = "weighted").
- z-normalised matching (kNN-TSPI), continuations rescaled to the last window;
  MIMO: one search gives all h values (``series_to_series_forecast``).
- The raw series and its period, as SCUM and AutoETS: ``--deseasonalise`` has no
  effect on it. A series with no admissible window (too short or flat) is a
  failed fit, as for the other entries.

Importing this module registers ``Analog`` with ``m_comp_experiments`` (also for
the numba warm-up, as the search is aeon's MASS):

    PYTHONPATH=<aeon worktree> python scripts/analog_forecaster.py m4 --datasets M4 --forecasters Analog ...
    PYTHONPATH=<aeon worktree> python scripts/analog_forecaster.py aaltd --forecasters Analog --out <dir> ...
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # analogs, without an install

import m_comp_experiments as mc  # noqa: E402
from analogs import AnalogForecaster  # noqa: E402

NAME = "Analog"
K = 20


def analog_window(n: int, h: int, period: int) -> int:
    """The window: the period if seasonal, else 5, capped at n - h."""
    return min(period if period > 1 else 5, n - h)


def build_analog(y, h, period) -> AnalogForecaster:
    """The Analog forecaster for a series y, horizon h and seasonal period."""
    return AnalogForecaster(window=analog_window(y.size, h, period), k=K, horizon=h, weights="distance")


_build = mc._build_aeon_forecaster


def _build_with_analog(name, y, h, period):
    if name == NAME:
        return build_analog(y, h, period)
    return _build(name, y, h, period)


mc._build_aeon_forecaster = _build_with_analog
mc.FORECASTER_ALIASES[NAME] = NAME
mc.NUMBA_WARMUP_FORECASTERS |= {NAME}

if __name__ == "__main__":
    mode = sys.argv.pop(1) if len(sys.argv) > 1 else None
    if mode == "m4":
        raise SystemExit(mc.main())
    elif mode == "aaltd":
        import aaltd_experiments
        aaltd_experiments.main()
    else:
        sys.exit("usage: analog_forecaster.py {m4,aaltd} [arguments of m_comp_experiments or aaltd_experiments]")
