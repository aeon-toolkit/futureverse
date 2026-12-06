"""Where the rolling-origin window experiment gets its series.

``WINDOW_BENCHMARK`` (environment, so spawned workers see it) selects the
collection: ``lssh99`` (default, ``aaltd_experiments``) or ``m4long``, long M4
series in the LSSH-99 protocol (full series = M4 training + test parts, as the
Monash files hold them; the last 60 points are the origins). The M4 seasonal
periods follow the LSSH-99 (Monash) conventions: hourly 24, daily 7, weekly 52,
monthly 12.

``sim``: simulated series from ``simulate_series.py`` (``SIM_SERIES``).

``elecd``: GIFT-Eval electricity/D (daily totals of the UCI electricity clients,
2011-2014), each series from its first nonzero value; kept if at least 600 points, no
missing values and not constant over its last 500 (338 of 370). Period 7.
``build-elecd`` writes them from the GIFT-Eval arrow file (``ELECD_SERIES``).

``giftsub``: long sub-daily GIFT-Eval series from datasets in neither LSSH-99 nor M4
(``GIFTSUB_CONFIGS``). Each variate of a multivariate dataset is a series. Per series,
the last 10,000 points (the LSSH-99 cap), or the stretch after the last missing value;
kept if at least 1,000 points, not constant over the last 500, nonzero naive error over
the last 30 and under half zeros. Then up to ``--per-config`` (8) series per
configuration at random (seed 0). Period from the sampling frequency (GIFT-Eval's:
10S 360, 5T 288, 10T 144, 15T 96, H 24). ``build-giftsub`` (``GIFTSUB_SERIES``).

``fevsub``: long sub-daily fev-bench series (Shchur et al. 2025, ``autogluon/fev_datasets``)
from tasks outside its GIFT-Eval block, one frequency per dataset (``FEVSUB_CONFIGS``):
the target only (covariates dropped). Gaps of up to 3 points filled by linear interpolation
(daylight-saving hours in ERCOT, KDD Cup outages), then the ``giftsub`` per-series rules;
UCI Air Quality left out (17% missing, in long blocks); up to
``--per-config`` (12) series per configuration at random (seed 0). ``build-fevsub``
(``FEVSUB_SERIES``); the last timestamp of each kept series goes to ``<out>.dates.csv``.

``m4long`` series are chosen once and saved (``build``): every M4 series with
at least ``--min-length`` points except daily ones, plus a random
``--daily-sample`` of the daily ones.

    python scripts/series_source.py build --min-length 1000 --daily-sample 300 \\
        --out /local/ajb2u23/Results/Forecasting/m4long-series.npz
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
sys.path.insert(0, str(Path(__file__).parent))

M4LONG = Path(os.environ.get("M4LONG_SERIES",
                             "/local/ajb2u23/Results/Forecasting/m4long-series.npz"))
ELECD = Path(os.environ.get("ELECD_SERIES",
                            "/local/ajb2u23/Results/Forecasting/elecd-series.npz"))
GIFT_ELECD = Path("/local/ajb2u23/Data/Forecasting/gift-eval/electricity/D/data-00000-of-00001.arrow")
GIFTSUB = Path(os.environ.get("GIFTSUB_SERIES",
                              "/local/ajb2u23/Results/Forecasting/giftsub-series.npz"))
GIFT_HOME = Path("/local/ajb2u23/Data/Forecasting/gift-eval")
GIFTSUB_CONFIGS = ["bizitobs_service", "bizitobs_application", "bizitobs_l2c/5T",
                   "bizitobs_l2c/H", "LOOP_SEATTLE/5T", "LOOP_SEATTLE/H", "ett1/15T", "ett1/H",
                   "ett2/15T", "ett2/H", "jena_weather/10T", "jena_weather/H", "M_DENSE/H",
                   "bitbrains_rnd/5T", "bitbrains_fast_storage/5T", "SZ_TAXI/15T"]
GIFT_PERIOD = {"10S": 360, "5T": 288, "10T": 144, "15T": 96, "H": 24}
FEVSUB = Path(os.environ.get("FEVSUB_SERIES",
                             "/local/ajb2u23/Results/Forecasting/fevsub-series.npz"))
FEV_HOME = Path("/local/ajb2u23/Data/Forecasting/fev")
# configuration -> target column(s); one frequency per dataset
FEVSUB_CONFIGS = {"entsoe/1H": ["target"], "epf_be": ["target"], "epf_de": ["target"],
                  "epf_fr": ["target"], "epf_np": ["target"], "epf_pjm": ["target"],
                  "ercot/1H": ["target"], "proenfo_gfc12": ["target"], "proenfo_gfc14": ["target"],
                  "proenfo_gfc17": ["target"], "solar_with_weather/1H": ["target"],
                  "kdd_cup_2022/10T": ["Patv"], "redset/5T": ["target"]}
SIM = Path(os.environ.get("SIM_SERIES", "/local/ajb2u23/Results/Forecasting/sim-series.npz"))
M4_PERIOD = {"H": 24, "D": 7, "W": 52, "M": 12}
M4_FREQ = {"hourly": "H", "daily": "D", "weekly": "W", "monthly": "M"}
# LSSH-99 problem name prefix of each M4 frequency (Monash names, T<index>)
LSSH_PREFIX = {"H": "m4_hourly_dataset_T", "D": "m4_daily_dataset_T",
               "W": "m4_weekly_dataset_T", "M": "m4_monthly_dataset_T"}


def benchmark() -> str:
    return os.environ.get("WINDOW_BENCHMARK", "lssh99")


@lru_cache(maxsize=1)
def _m4long() -> dict[str, np.ndarray]:
    with np.load(M4LONG) as d:
        return {k: d[k] for k in d.files}


@lru_cache(maxsize=1)
def _elecd() -> dict[str, np.ndarray]:
    with np.load(ELECD) as d:
        return {k: d[k] for k in d.files}


@lru_cache(maxsize=1)
def _giftsub() -> dict[str, np.ndarray]:
    with np.load(GIFTSUB) as d:
        return {k: d[k] for k in d.files}


@lru_cache(maxsize=1)
def _fevsub() -> dict[str, np.ndarray]:
    with np.load(FEVSUB) as d:
        return {k: d[k] for k in d.files}


@lru_cache(maxsize=1)
def _sim() -> dict[str, np.ndarray]:
    with np.load(SIM) as d:
        return {k: d[k] for k in d.files}


def problems() -> list[str]:
    if benchmark() == "sim":
        return sorted(_sim())
    if benchmark() == "m4long":
        return sorted(_m4long())
    if benchmark() == "elecd":
        return sorted(_elecd())
    if benchmark() == "giftsub":
        return sorted(_giftsub())
    if benchmark() == "fevsub":
        return sorted(_fevsub())
    from aaltd_experiments import problems as p
    return p()


def load(problem: str) -> np.ndarray:
    if benchmark() == "sim":
        return _sim()[problem]
    if benchmark() == "m4long":
        return _m4long()[problem]
    if benchmark() == "elecd":
        return _elecd()[problem]
    if benchmark() == "giftsub":
        return _giftsub()[problem]
    if benchmark() == "fevsub":
        return _fevsub()[problem]
    from aaltd_experiments import load as ld
    return ld(problem)


def period_of(problem: str) -> int:
    if benchmark() == "sim":
        return 24 if problem.startswith("seasonal") else 1
    if benchmark() == "m4long":
        return M4_PERIOD[problem[0]]
    if benchmark() == "elecd":
        return 7
    if benchmark() in ("giftsub", "fevsub"):
        return GIFT_PERIOD[problem.split("__")[1]]
    from aaltd_experiments import period_of as po
    return po(problem)


def sub_daily(problem: str) -> bool:
    return period_of(problem) not in (7, 12, 52)


def in_lssh99(problem: str) -> bool:
    """Whether an M4 series id (e.g. ``D130``) is also an LSSH-99 problem."""
    from aaltd_experiments import DATA
    return (DATA / (LSSH_PREFIX[problem[0]] + problem[1:])).is_dir()


def build(min_length: int, daily_sample: int, seed: int, out: Path) -> None:
    from m4_score import M4_HOME

    rng = np.random.default_rng(seed)
    keep = {}
    for freq, prefix in M4_FREQ.items():
        series = {}
        with (M4_HOME / f"m4_{freq}_dataset.tsf").open(encoding="cp1252") as fh:
            in_data = False
            for line in fh:
                line = line.strip()
                if not in_data:
                    in_data = line.lower() == "@data"
                    continue
                if line:
                    y = np.array(line.split(":", 2)[2].split(","), dtype=float)
                    sid = prefix + str(len(series) + 1)
                    series[sid] = y
        long = sorted((k for k, y in series.items() if y.size >= min_length),
                      key=lambda k: int(k[1:]))
        if freq == "daily" and daily_sample < len(long):
            long = sorted(rng.choice(long, daily_sample, replace=False), key=lambda k: int(k[1:]))
        keep |= {k: series[k] for k in long}
        print(f"{freq}: {len(long)} series")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **keep)
    print(f"{len(keep)} series -> {out}")


def build_elecd(min_length: int, out: Path) -> None:
    import pyarrow as pa

    t = pa.ipc.open_stream(GIFT_ELECD).read_all()
    keep = {}
    for k, y in zip(t["item_id"].to_pylist(), t["target"].to_pylist()):
        y = np.asarray(y, dtype=float)
        nz = np.flatnonzero(np.nan_to_num(y) != 0)
        y = y[nz[0]:] if nz.size else y[:0]
        if y.size >= min_length and not np.isnan(y).any() and np.std(y[-500:]) > 0:
            keep[f"elecd_{k}"] = y
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **keep)
    print(f"{len(keep)} of {t.num_rows} series -> {out}")


def build_giftsub(per_config: int, seed: int, out: Path) -> None:
    import pyarrow as pa

    rng = np.random.default_rng(seed)
    keep = {}
    for cfg in GIFTSUB_CONFIGS:
        t = pa.ipc.open_stream(GIFT_HOME / cfg / "data-00000-of-00001.arrow").read_all()
        freq = t["freq"][0].as_py()
        ok = {}
        for item, tg in zip(t["item_id"].to_pylist(), t["target"].to_pylist()):
            variates = tg if isinstance(tg[0], list) else [tg]
            for v, y in enumerate(variates):
                y = np.asarray(y, dtype=float)[-10000:]
                nan = np.flatnonzero(np.isnan(y))
                if nan.size:
                    y = y[nan[-1] + 1:]
                if (y.size >= 1000 and np.std(y[-500:]) > 0 and np.abs(np.diff(y[-31:])).sum() > 0
                        and (y == 0).mean() < 0.5):
                    name = f"{cfg.split('/')[0]}__{freq}__{item}" + (f"_v{v}" if len(variates) > 1 else "")
                    ok[name] = y
        names = sorted(ok)
        pick = sorted(rng.choice(names, min(per_config, len(names)), replace=False)) if names else []
        keep |= {k: ok[k] for k in pick}
        print(f"{cfg}: {len(names)} eligible, {len(pick)} kept, lengths "
              f"{min((ok[k].size for k in pick), default=0)}-{max((ok[k].size for k in pick), default=0)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **keep)
    print(f"{len(keep)} series -> {out}")


def _keep(y: np.ndarray, fill: int = 0) -> np.ndarray | None:
    """The giftsub per-series rules: last 10,000 points after the last missing value (gaps of
    up to ``fill`` points first filled by linear interpolation)."""
    y = np.asarray(y, dtype=float)[-10000:]
    if fill:
        import pandas as pd
        s = pd.Series(y)
        run = s.isna().groupby(s.notna().cumsum()).transform("sum")
        short = s.isna() & (run <= fill)
        y = np.where(short, s.interpolate(limit_area="inside").to_numpy(), y)
    nan = np.flatnonzero(np.isnan(y))
    if nan.size:
        y = y[nan[-1] + 1:]
    if (y.size >= 1000 and np.std(y[-500:]) > 0 and np.abs(np.diff(y[-31:])).sum() > 0
            and (y == 0).mean() < 0.5):
        return y
    return None


def build_fevsub(per_config: int, seed: int, out: Path) -> None:
    import pandas as pd

    rng = np.random.default_rng(seed)
    keep, dates = {}, []
    for cfg, targets in FEVSUB_CONFIGS.items():
        d = pd.read_parquet(next((FEV_HOME / cfg).glob("*.parquet")))
        ts = pd.to_datetime(d.timestamp.iloc[0])
        freq = {"h": "H", "10min": "10T", "5min": "5T"}[pd.infer_freq(ts[:100]).lower()]
        ok, last = {}, {}
        for _, r in d.iterrows():
            for tg in targets:
                y = _keep(r[tg], fill=3)
                if y is not None:
                    name = (f"{cfg.split('/')[0]}__{freq}__{r['id']}"
                            + (f"_{tg.split('(')[0]}" if len(targets) > 1 else ""))
                    ok[name], last[name] = y, pd.Timestamp(r.timestamp[-1])
        names = sorted(ok)
        pick = sorted(rng.choice(names, min(per_config, len(names)), replace=False)) if names else []
        keep |= {k: ok[k] for k in pick}
        dates += [(k, cfg.split("/")[0], last[k]) for k in pick]
        print(f"{cfg} ({freq}): {len(names)} eligible, {len(pick)} kept, lengths "
              f"{min((ok[k].size for k in pick), default=0)}-{max((ok[k].size for k in pick), default=0)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **keep)
    pd.DataFrame(dates, columns=["problem", "dataset", "last"]).to_csv(f"{out}.dates.csv", index=False)
    print(f"{len(keep)} series -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--min-length", type=int, default=1000)
    b.add_argument("--daily-sample", type=int, default=300)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", type=Path, default=M4LONG)
    e = sub.add_parser("build-elecd")
    e.add_argument("--min-length", type=int, default=600)
    e.add_argument("--out", type=Path, default=ELECD)
    g = sub.add_parser("build-giftsub")
    g.add_argument("--per-config", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", type=Path, default=GIFTSUB)
    f = sub.add_parser("build-fevsub")
    f.add_argument("--per-config", type=int, default=12)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", type=Path, default=FEVSUB)
    args = ap.parse_args()
    if args.cmd == "build-fevsub":
        build_fevsub(args.per_config, args.seed, args.out)
    elif args.cmd == "build-giftsub":
        build_giftsub(args.per_config, args.seed, args.out)
    elif args.cmd == "build-elecd":
        build_elecd(args.min_length, args.out)
    else:
        build(args.min_length, args.daily_sample, args.seed, args.out)


if __name__ == "__main__":
    main()
