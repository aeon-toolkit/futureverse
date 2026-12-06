"""Simulated long series for the window experiment: when do windows help or cost?

Five scenarios, ``--n`` series each of length ``--length`` (default 40 x 2,000),
written to one ``.npz`` (keys ``<scenario>_<k>``) for ``series_source`` with
``WINDOW_BENCHMARK=sim``. All series are positive (level 50) so that
multiplicative decomposition and ETS models are available, as on real data.

- ``stable``: AR(1), phi = 0.7, unit noise. Nothing changes: the whole series
  is the right window and windows can only add variance.
- ``break``: AR(1) with one break 400 points before the end (370 before the
  first test origin): phi 0.3 -> 0.8 and the mean shifts up by three standard
  deviations of the pre-break process.
- ``break_<k>``: the same break, k points before the first test origin (n - 30),
  to test whether WIND adapts to different amounts of post-break data.
- ``drift``: AR(1) whose coefficient and mean drift smoothly,
  phi_t = 0.5 + 0.35 sin(2 pi t / 1200), mean_t = 50 + 3 sin(2 pi t / 1700 + 1).
- ``seasonal_stable``: period 24, fixed two-harmonic profile plus AR(1)
  (phi = 0.5) noise.
- ``seasonal_drift``: the same, but the amplitudes and phase of the profile
  drift over the series (the daily profile of the latest year differs from the
  average one).

Seeds are fixed per series (``--seed`` + index), so the file is reproducible.

    python scripts/simulate_series.py --out /local/ajb2u23/Results/Forecasting/sim-series.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SCENARIOS = ["stable", "break", "drift", "seasonal_stable", "seasonal_drift"]
PERIOD = {"stable": 1, "break": 1, "drift": 1, "seasonal_stable": 24, "seasonal_drift": 24}


def ar(phi: np.ndarray, rng: np.random.Generator, burn: int = 200) -> np.ndarray:
    """AR(1) with time-varying coefficient ``phi`` (length n), unit noise, zero mean."""
    n = phi.size
    e = rng.standard_normal(n + burn)
    x = np.zeros(n + burn)
    p = np.concatenate([np.full(burn, phi[0]), phi])
    for t in range(1, n + burn):
        x[t] = p[t] * x[t - 1] + e[t]
    return x[burn:]


def simulate(scenario: str, n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n)
    if scenario == "stable":
        return 50 + ar(np.full(n, 0.7), rng)
    if scenario.startswith("break_"):   # break k observations before the first test origin (n - 30)
        b = n - 30 - int(scenario.split("_")[1])
        phi = np.where(t < b, 0.3, 0.8)
        shift = 3 / np.sqrt(1 - 0.3 ** 2)
        return 50 + ar(phi, rng) + np.where(t < b, 0.0, shift)
    if scenario == "break":
        b = n - 400
        phi = np.where(t < b, 0.3, 0.8)
        shift = 3 / np.sqrt(1 - 0.3 ** 2)
        return 50 + ar(phi, rng) + np.where(t < b, 0.0, shift)
    if scenario == "drift":
        phi = 0.5 + 0.35 * np.sin(2 * np.pi * t / 1200)
        return 50 + 3 * np.sin(2 * np.pi * t / 1700 + 1) + ar(phi, rng)
    noise = ar(np.full(n, 0.5), rng)
    if scenario == "seasonal_stable":
        a1, a2, ph = 4.0, 2.0, 0.0
    else:  # seasonal_drift: amplitudes and phase drift slowly
        a1 = 4 + 2.5 * np.sin(2 * np.pi * t / 1500)
        a2 = 2 + 1.5 * np.cos(2 * np.pi * t / 1100)
        ph = 1.2 * np.sin(2 * np.pi * t / 1900)
    s = a1 * np.sin(2 * np.pi * t / 24 + ph) + a2 * np.sin(4 * np.pi * t / 24 + 2 * ph)
    return 50 + s + noise


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--length", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS,
                    help="e.g. break_100 break_300 break_600 break_1000 (break k points before the first test origin)")
    args = ap.parse_args()
    data = {}
    for i, sc in enumerate(args.scenarios):
        for k in range(args.n):
            # break_<k> reuse the noise of the original break scenario (index 1): only the break timing differs
            j = SCENARIOS.index("break") if sc.startswith("break_") else SCENARIOS.index(sc)
            rng = np.random.default_rng(args.seed + 1000 * j + k)
            data[f"{sc}_{k:02d}"] = simulate(sc, args.length, rng)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    print(f"wrote {len(data)} series to {args.out}; min value {min(v.min() for v in data.values()):.2f}")


if __name__ == "__main__":
    main()
