"""WIND main results (whole series vs the median over windows) and the ablation ranking.

One fixed design for the main experiments: each forecaster fitted to every window of
the grid (plus the whole series), forecasts combined by the median at each step. The
ablation ranks every other variant against that default.

Collections (one-step protocol, per-series relative MAE from ``lssh99_window_score``):
LSSH-98, long M4, the simulation (seasonal-drift scenario excluded). Forecasters:
SCUM (fitted to each window), AutoARIMA, AutoETS, AutoTAR, SETAR (when scored); ``--forecasters`` to change
(``--out results/aeon-8585c7bf/wind-sail6`` for the six SAIL members).

Outputs (``--out``):
- ``main.csv``: per collection and forecaster, geometric-mean relative MAE of the whole
  series and WIND, change, series better/worse, Wilcoxon p, Holm over the forecasters.
- ``main_groups.csv``: the same within sampling-frequency groups (simulation: scenarios),
  to find anywhere WIND is significantly worse.
- ``ablation_rank.csv``: per collection, every variant's mean rank (ranked per forecaster
  and series), geometric-mean relative MAE averaged over forecasters, and the number of
  forecasters where it is significantly better / worse than WIND (Wilcoxon, Holm over the
  variants within each forecaster), plus the Friedman p over the variants.

    python paper/wind_main.py --out results/aeon-8585c7bf/wind
"""
from __future__ import annotations

import os

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_collections import filt, keep  # noqa: E402  (long M4 without its daily series)

RES = Path(__file__).resolve().parents[1] / "results" / "aeon-8585c7bf"
COLL = {"LSSH-98": [RES / "lssh99-window-all/per_problem.csv", RES / "lssh99-window-setar/per_problem.csv",
                    RES / "lssh99-window-arlongdiff/per_problem.csv",
                    RES / "lssh99-window-autotar-resid/per_problem.csv"],
        "Long M4": [RES / "m4long-window/per_problem.csv", RES / "m4long-window-setar/per_problem.csv",
                    RES / "m4long-window-arlongdiff/per_problem.csv",
                    RES / "m4long-window-autotar-resid/per_problem.csv"],
        "Simulation": [RES / "sim-window/per_problem.csv"]}
FORECASTERS = ["SCUM", "AutoARIMA", "AutoETS", "AutoTAR", "SETAR"]
DEFAULT = "median"
# variants with no in-sample statistics: available for every forecaster
ERROR_VARIANTS = {"full": "whole series", "median": "WIND (median)", "average": "mean", "trimmed": "trimmed mean (20%)",
                  "median_best_half": "median of better half (recent errors)", "inv_oos_mse": "inverse recent MSE",
                  "validation": "choose per series (validation)", "rolling": "choose at each origin (rolling)",
                  "global": "one window for all series"}
INSAMPLE_VARIANTS = {"inv_mse": "inverse in-sample MSE", "inv_rel_mae": "inverse in-sample relative MAE",
                     "inv_rel_mae2": "inverse squared in-sample relative MAE", "akaike_n100": "Akaike-style weights",
                     "best_insample": "best in-sample window"}
LSSH_PERIOD_NAME = {7: "daily", 12: "monthly", 24: "hourly", 48: "half-hourly", 52: "weekly",
                    144: "10-minute", 1440: "minutely"}
M4_FREQ = {"H": "hourly", "D": "daily", "W": "weekly", "M": "monthly"}


def gmean(x) -> float:
    x = np.asarray(x, float)
    return float(np.exp(np.log(x).mean()))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def test(a, b) -> tuple[int, int, float]:
    r = np.log(np.asarray(a) / np.asarray(b))
    p = wilcoxon(r).pvalue if np.any(r != 0) else 1.0
    return int((r < 0).sum()), int((r > 0).sum()), float(p)


def load(coll: str) -> pd.DataFrame:
    d = pd.concat(pd.read_csv(p) for p in COLL[coll] if p.exists())
    # AutoTAR rerun with in-sample statistics (``<bm>-window-autotar-resid``, same forecasts) listed last wins
    d = d.drop_duplicates(["forecaster", "problem"], keep="last")
    d = filt(d[d.forecaster.isin(FORECASTERS)], coll)
    if coll == "Simulation":
        d = d[~d.problem.str.startswith("seasonal_drift")]
        d["group"] = d.problem.str.rsplit("_", n=1).str[0]
    elif coll == "Long M4":
        d["group"] = d.problem.str[0].map(M4_FREQ)
    else:
        per = pd.read_csv(f"{os.environ.get('RESULTS', '/local/ajb2u23/Results/Forecasting')}/lssh99-window-fitstats-8585c7bf/AutoETS.csv",
                          usecols=["problem", "period"]).drop_duplicates("problem").set_index("problem").period
        d["group"] = d.problem.map(per).map(LSSH_PERIOD_NAME)
    ok = np.isfinite(d[["full", DEFAULT]]).all(axis=1) & (d[["full", DEFAULT]] > 0).all(axis=1)
    return d[ok]


def main_table(coll, d):
    rows = []
    for f in FORECASTERS:
        x = d[d.forecaster == f]
        if x.empty:
            continue
        b, w, p = test(x[DEFAULT], x.full)
        rows.append(dict(collection=coll, forecaster=f, series=len(x), whole=gmean(x.full), wind=gmean(x[DEFAULT]),
                         better=b, worse=w, p=p))
    t = pd.DataFrame(rows)
    t["change_%"] = 100 * (t.wind / t.whole - 1)
    t["p_holm"] = holm(t.p)
    return t


def group_table(coll, d):
    rows = []
    for (f, g), x in d.groupby(["forecaster", "group"]):
        if len(x) < 5:
            continue
        b, w, p = test(x[DEFAULT], x.full)
        rows.append(dict(collection=coll, forecaster=f, group=g, series=len(x), whole=gmean(x.full),
                         wind=gmean(x[DEFAULT]), better=b, worse=w, p=p))
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for f, i in t.groupby("forecaster").groups.items():   # Holm over the groups, per forecaster
        t.loc[i, "p_holm"] = holm(t.loc[i, "p"])
    return t


def ablation(coll, d, variants: dict, tag: str):
    cols = list(variants)
    d = d.dropna(subset=cols)
    d = d[(d[cols] > 0).all(axis=1)]
    fs = [f for f in FORECASTERS if (d.forecaster == f).any()]
    if not fs:
        return pd.DataFrame()
    ranks = np.vstack([rankdata(r) for r in d[cols].to_numpy()])
    fried = friedmanchisquare(*ranks.T).pvalue
    rows = []
    per_f = {f: d[d.forecaster == f] for f in fs}
    sig = {v: [0, 0] for v in cols}
    for f, x in per_f.items():
        others = [v for v in cols if v != DEFAULT]
        res = [test(x[v], x[DEFAULT]) for v in others]
        adj = holm([r[2] for r in res])
        for v, (b, w, _), pa in zip(others, res, adj):
            if pa < 0.05:
                sig[v][0 if b > w else 1] += 1
    for k, v in enumerate(cols):
        rows.append(dict(collection=coll, set=tag, variant=variants[v], key=v, forecasters=len(fs),
                         mean_rank=ranks[:, k].mean(),
                         rel_mae=np.mean([gmean(x[v]) for x in per_f.values()]),
                         sig_better_than_wind=sig[v][0] if v != DEFAULT else np.nan,
                         sig_worse_than_wind=sig[v][1] if v != DEFAULT else np.nan,
                         friedman_p=fried))
    return pd.DataFrame(rows).sort_values("mean_rank")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--forecasters", nargs="+", default=FORECASTERS,
                    help="e.g. the six SAIL members: AutoARIMA AutoCES AutoETS AutoTAR DOTM ARLongDiff")
    args = ap.parse_args()
    FORECASTERS[:] = args.forecasters
    args.out.mkdir(parents=True, exist_ok=True)
    mains, groups, abl = [], [], []
    for coll in COLL:
        d = load(coll)
        mains.append(main_table(coll, d))
        groups.append(group_table(coll, d))
        abl.append(ablation(coll, d, ERROR_VARIANTS, "error-based"))
        have = d.dropna(subset=list(INSAMPLE_VARIANTS))
        if not have.empty:
            abl.append(ablation(coll, have, {"full": "whole series", "median": "WIND (median)", **INSAMPLE_VARIANTS},
                                "in-sample"))
    m, g, a = pd.concat(mains), pd.concat(groups), pd.concat(abl)
    m.to_csv(args.out / "main.csv", index=False)
    g.to_csv(args.out / "main_groups.csv", index=False)
    a.to_csv(args.out / "ablation_rank.csv", index=False)
    pd.set_option("display.width", 220)
    print(m.round(4).to_string(index=False), "\n")
    worse = g[(g.worse > g.better) & (g.p < 0.05)]
    print("groups where WIND is worse than the whole series with raw p < 0.05:")
    print(worse.round(4).to_string(index=False) if len(worse) else "  none", "\n")
    print(a.drop(columns=["key"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
