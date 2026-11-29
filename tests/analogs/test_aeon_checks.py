"""aeon's own estimator checks, run on both forecasters with the settings of their _get_test_params."""

from aeon.testing.estimator_checking import parametrize_with_checks

from analogs import AnalogForecaster, SampleAnalogForecaster


@parametrize_with_checks([AnalogForecaster, SampleAnalogForecaster])
def test_aeon_compatible_estimator(check):
    check()
