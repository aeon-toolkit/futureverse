r"""``Analog``, the analog forecaster (``src/analogs``), in the M4 and LSSH-99 runs.

Settings per series (n values, horizon h, period m):

- window = m if m > 1, else 5, capped at n - h;
- k = 20, weights="distance";
- one search gives all h values; ``--deseasonalise`` has no effect;
- no admissible window (too short or flat): a failed fit.

Importing this module registers ``Analog`` with ``m_comp_experiments`` and its
numba warm-up:

    PYTHONPATH=<aeon worktree> python scripts/analog_forecaster.py m4 \
        --datasets M4 --forecasters Analog ...
    PYTHONPATH=<aeon worktree> python scripts/analog_forecaster.py aaltd \
        --forecasters Analog --out <dir> ...
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
# analogs, without an install
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import m_comp_experiments as mc  # noqa: E402
from analogs import AnalogForecaster  # noqa: E402

NAME = "Analog"
K = 20


def analog_window(n: int, h: int, period: int) -> int:
    """The window: the period if seasonal, else 5, capped at n - h."""
    return min(period if period > 1 else 5, n - h)


def build_analog(y, h, period) -> AnalogForecaster:
    """The Analog forecaster for a series y, horizon h and seasonal period."""
    window = analog_window(y.size, h, period)
    return AnalogForecaster(window=window, k=K, horizon=h, weights="distance")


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
    sys.argv[0] = f"{sys.argv[0]} {mode}"  # the recorded command keeps the mode
    if mode == "m4":
        raise SystemExit(mc.main())
    elif mode == "aaltd":
        import aaltd_experiments
        aaltd_experiments.main()
    else:
        sys.exit("usage: analog_forecaster.py {m4,aaltd} "
                 "[arguments of m_comp_experiments or aaltd_experiments]")
