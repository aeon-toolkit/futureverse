"""aeon's own estimator checks, run on the forecaster with the settings of their _get_test_params."""

from aeon.testing.estimator_checking import parametrize_with_checks

from analogs import AnalogForecaster


@parametrize_with_checks([AnalogForecaster])
def test_aeon_compatible_estimator(check):
    check()
