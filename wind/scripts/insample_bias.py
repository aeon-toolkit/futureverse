"""Optimism of the in-sample error estimates: training (residual) error vs test error, per forecaster.

For every fit in the window stores (problem, origin 30..59, window) the in-sample statistics come from
<name>.trainstats.csv (window_resid.STATS on the fitted one-step residuals, relative to the naive
one-step error on the same training data). Per (problem, window):

- in-sample: geometric mean over origins 30..59 of rel_mse, rel_mse_last50 and rel_mae;
- test: sum of squared (absolute) one-step errors over origins 30..59 / the same for naive;
- optimism = test / in-sample (> 1: the training error flatters the forecaster).

Summaries per benchmark and forecaster (geometric means over series, the median ratio and the share of
series with test > in-sample), for the whole series (window 0) and by window length. Also, per series,
the Spearman correlation between the in-sample rel_mse_last50 ranking of the SAIL-6 members and their
test ranking (what SAIL's weights rely on).

    python scripts/insample_bias.py --out results/aeon-8585c7bf/insample-bias
"""
import argparse
import os
from pathlib import Path

import numpy as np
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
from paper_collections import keep as _keep  # noqa: E402
import pandas as pd
from scipy.stats import spearmanr

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from window_resid import fit_stats  # noqa: E402

RES = Path("/local/ajb2u23/Results/Forecasting")
BMS = ["lssh99", "m4long", "giftsub", "fevsub"]
SAIL = ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "DOTM", "ARLongDiff"]
SKIP = {"Naive", "TVP", "TVPDiff"}
STATS = ["rel_mse", "rel_mse_last50", "rel_mae"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)


def gm(x):
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


rows, per = [], []
for bm in BMS:
    os.environ["WINDOW_BENCHMARK"] = bm   # series_source.load reads the benchmark's series
    store = RES / f"{bm}-window-resid-8585c7bf"
    for f in sorted(store.glob("*.trainstats.csv")):
        m = f.name.split(".")[0]
        if m in SKIP or (bm == "m4long" and m == "TBATS"):   # long M4 TBATS still running
            continue
        k = ["problem", "origin", "window"]
        d = pd.read_csv(store / f"{m}.csv", usecols=k + ["pred", "actual", "naive"])
        t = fit_stats(store, m, STATS)   # cached in <name>.trainstats.csv
        d = d[(d.origin >= 30) & (d.origin < 60)].merge(t[k + STATS], on=k, how="inner")
        if bm == "m4long":   # long M4 without its daily series and LSSH-98's (paper/paper_collections.py)
            d = d[[_keep(p, "m4long") for p in d.problem]]
        # WIND (window -1), as stew_train.py: the median forecast over all windows (whole series
        # included) and the mean of the windows' training statistics
        w = d.groupby(["problem", "origin"]).agg(pred=("pred", "median"), actual=("actual", "first"),
                                                 naive=("naive", "first"), **{s: (s, "mean") for s in STATS})
        d = pd.concat([d, w.reset_index().assign(window=-1)], ignore_index=True)
        d = d.assign(se=(d.pred - d.actual) ** 2, sn=(d.naive - d.actual) ** 2,
                     ae=(d.pred - d.actual).abs(), an=(d.naive - d.actual).abs())
        for s in STATS:
            d[s] = np.log(d[s].where(d[s] > 0))
        g = d.groupby(["problem", "window"])
        a = g[["se", "sn", "ae", "an"]].sum()
        p = pd.DataFrame({"test_rel_mse": a.se / a.sn, "test_rel_mae": a.ae / a.an,
                          **{f"ins_{s}": np.exp(g[s].mean()) for s in STATS},
                          "n_origins": g.size()}).reset_index()
        p = p[(p.n_origins == 30) & (a.sn.to_numpy() > 0)]
        p.insert(0, "forecaster", m)
        p.insert(0, "bm", bm)
        per.append(p)
per = pd.concat(per, ignore_index=True)
per["opt_mse"] = per.test_rel_mse / per.ins_rel_mse
per["opt_mse_last50"] = per.test_rel_mse / per.ins_rel_mse_last50
per["opt_mae"] = per.test_rel_mae / per.ins_rel_mae
per.to_csv(args.out / "per_series.csv.gz", index=False, float_format="%.5g")


def summary(x):
    return pd.Series({"n": len(x), "ins_rel_mse": gm(x.ins_rel_mse), "test_rel_mse": gm(x.test_rel_mse),
                      "optimism_mse": gm(x.opt_mse), "median_opt_mse": x.opt_mse.median(),
                      "share_test_worse": float((x.opt_mse > 1).mean()),
                      "optimism_mse_last50": gm(x.opt_mse_last50), "ins_rel_mae": gm(x.ins_rel_mae),
                      "test_rel_mae": gm(x.test_rel_mae), "optimism_mae": gm(x.opt_mae)})


whole = per[per.window == 0].groupby(["bm", "forecaster"]).apply(summary, include_groups=False)
whole.to_csv(args.out / "whole_series.csv", float_format="%.4g")
wind = per[per.window == -1].groupby(["bm", "forecaster"]).apply(summary, include_groups=False)
wind.to_csv(args.out / "wind.csv", float_format="%.4g")
byw = per.groupby(["bm", "forecaster", "window"]).apply(summary, include_groups=False)
byw.to_csv(args.out / "by_window.csv", float_format="%.4g")

# does the in-sample ranking of the SAIL-6 members predict the test ranking? (per series, window 0)
rho = []
for lvl, win in (("whole", 0), ("WIND", -1)):
    w0 = per[(per.window == win) & per.forecaster.isin(SAIL)]
    for (bm, prob), x in w0.groupby(["bm", "problem"]):
        if len(x) == len(SAIL):
            rho.append((lvl, bm, prob, spearmanr(x.ins_rel_mse_last50, x.test_rel_mse).statistic))
rho = pd.DataFrame(rho, columns=["level1", "bm", "problem", "spearman"])
rho.to_csv(args.out / "rank_agreement_sail6.csv", index=False, float_format="%.4g")

pd.set_option("display.width", 250, "display.max_rows", 500)
cols = ["n", "ins_rel_mse", "test_rel_mse", "optimism_mse", "median_opt_mse", "share_test_worse",
        "optimism_mse_last50", "optimism_mae"]
print("whole series (window 0):")
print(whole[cols].round(3).to_string())
print("\nWIND (median forecast over windows; mean training statistic over windows):")
print(wind[cols].round(3).to_string())
print("\noptimism (MSE) by window, SAIL-6 members:")
print(byw.loc[byw.index.get_level_values("forecaster").isin(SAIL) & (byw.index.get_level_values("window") >= 0), "optimism_mse"].unstack("window").round(2).to_string())
print("\nSpearman, in-sample rel_mse_last50 vs test rel_mse ranking of SAIL-6:")
print(rho.groupby(["level1", "bm"]).spearman.agg(["count", "mean", "median"]).round(3).to_string())
