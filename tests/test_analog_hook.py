"""scripts/analog_forecaster.py: the Analog entry of the M4 and LSSH-99 harnesses."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analog_forecaster as af  # noqa: E402

mc = af.mc


def _seasonal(n, m, seed=0):
    t = np.arange(n, dtype=float)
    noise = np.random.default_rng(seed).normal(0, 1, n)
    return 50 + 0.1 * t + 10 * np.sin(2 * np.pi * t / m) + noise


def test_window_rule():
    assert af.analog_window(700, 48, 24) == 24
    assert af.analog_window(13, 6, 1) == 5
    assert af.analog_window(16, 8, 4) == 4
    assert af.analog_window(9, 6, 1) == 3
    assert af.analog_window(10_000, 1, 1440) == 1440


@pytest.mark.parametrize("n, h, m", [(300, 18, 12), (13, 6, 1), (2000, 1, 48)],
                         ids=["seasonal", "yearly-like", "one-step"])
def test_fit_forecaster_analog(n, h, m):
    y = _seasonal(n, max(m, 2))
    res = mc.fit_forecaster("aeon", af.NAME, y, h, m)
    assert res.status == "ok", res.error
    assert res.forecast.shape == (h,)
    assert np.isfinite(res.forecast).all()
    assert res.model == "AnalogForecaster"
    assert res.params["weights"] == "distance"
    mc._json_dumps(res.params)


@pytest.mark.parametrize("y", [_seasonal(7, 2), np.full(50, 100.0)], ids=["too-short", "constant"])
def test_short_or_constant_series_is_an_error_row(y):
    res = mc.fit_forecaster("aeon", af.NAME, y, 6, 1)
    assert res.status == "error"
    assert res.forecast is None


def test_deseasonalise_flag_is_ignored(monkeypatch):
    y = _seasonal(300, 12)
    monkeypatch.delenv(mc.DESEASONALISE_ENV_VAR, raising=False)
    plain = mc.fit_forecaster("aeon", af.NAME, y, 18, 12)
    monkeypatch.setenv(mc.DESEASONALISE_ENV_VAR, "1")
    flagged = mc.fit_forecaster("aeon", af.NAME, y, 18, 12)
    assert plain.status == flagged.status == "ok"
    np.testing.assert_array_equal(flagged.forecast, plain.forecast)
    assert "deseasonalised" not in flagged.params


def test_m4_end_to_end_in_spawned_workers(tmp_path):
    rows = []
    for i in range(3):
        values = 100 + 5 * i + np.arange(20) * (1 + i) + 3 * np.sin(np.arange(20) * (i + 1))
        rows.append(f"Y{i + 1}:1990:" + ",".join(f"{v:.3f}" for v in values))
    (tmp_path / "m4_yearly_dataset.tsf").write_text(
        "@frequency yearly\n@horizon 6\n@data\n" + "\n".join(rows) + "\n")
    out = tmp_path / "out"
    cmd = [sys.executable, "scripts/analog_forecaster.py", "m4", "--datasets", "M4",
           "--m4-home", str(tmp_path), "--types", "yearly", "--limit-per-type", "3",
           "--backends", "aeon", "--forecasters", af.NAME, "--n-jobs", "2",
           "--output-dir", str(out)]
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr
    lines = (out / "aeon" / af.NAME / f"M4_{af.NAME}_Test.csv").read_text(encoding="utf-8").splitlines()
    table = list(csv.DictReader(lines[lines.index("@results") + 1:]))
    assert [r["SeriesID"] for r in table] == ["M4:1", "M4:2", "M4:3"]
    assert all(r["status"] == "ok" for r in table), [r["error"] for r in table]
