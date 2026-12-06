"""Extra WIND / SAIL comparisons for the paper (test origins 30..59, relative MAE per series = test MAE /
naive MAE, geometric mean over series, Wilcoxon signed-rank on per-series log ratios, Holm):

- ``scum.csv``: each of the six SAIL members with WIND (and fitted to the whole series) against SCUM fitted to
  the whole series, LSSH-98 and long M4 (Holm over the six within each collection and level);
- ``avew_2x2.csv``: AutoARIMA and AutoETS, windows (AveW's evenly spaced windows or the WIND grid) crossed with
  the combination (mean or median), against WIND (Holm over the three within forecaster and collection);
- ``sail_combiners.csv``: WIND-SAIL against the unweighted mean and median of the six WIND members, the four
  collections (Holm over the two within each collection).

    python paper/wind_extra.py --out results/aeon-8585c7bf/wind-extra
"""
from __future__ import annotations

import os

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import avew_score  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_collections import filt, keep  # noqa: E402  (long M4 without its daily series)

RAW = Path(os.environ.get("RESULTS", "/local/ajb2u23/Results/Forecasting"))
RES = Path(__file__).resolve().parents[1] / "results" / "aeon-8585c7bf"
SAIL = ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "DOTM", "ARLongDiff"]
BMS = ["lssh99", "m4long", "giftsub", "fevsub"]
SCUM_DIR = {"lssh99": "lssh99-window-all", "m4long": "m4long-window"}
K = ["problem", "origin"]


def gm(x):
    return float(np.exp(np.log(np.asarray(x, float)).mean()))


def relmae(d: pd.DataFrame) -> pd.Series:
    d = d[(d.origin >= 30) & (d.origin < 60)]
    g = d.assign(e=(d.pred - d.actual).abs(), n=(d.naive - d.actual).abs()).groupby("problem")
    s = g.e.sum() / g.n.sum()
    return s[np.isfinite(s) & (s > 0)]


def windows(bm, f, path=None):
    p = path or RAW / f"{bm}-window-resid-8585c7bf" / f"{f}.csv"
    d = pd.read_csv(p, usecols=K + ["window", "pred", "actual", "naive"])
    return filt(d[(d.origin >= 30) & (d.origin < 60)], bm)


def combine(d, how):
    return d.groupby(K).agg(pred=("pred", how), actual=("actual", "first"), naive=("naive", "first")).reset_index()


def compare(a: pd.Series, ref: pd.Series):
    c = a.index.intersection(ref.index)
    r = np.log(a[c] / ref[c])
    return dict(n=len(c), score=gm(a[c]), ref=gm(ref[c]), better=int((r < 0).sum()), worse=int((r > 0).sum()),
                p=wilcoxon(r).pvalue if (r != 0).any() else 1.0)


def holm(rows, by):
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for _, i in t.groupby(by).groups.items():
        t.loc[i, "p_holm"] = multipletests(t.loc[i, "p"], method="holm")[1]
    return t


def avew_combos(f: str, c: dict, bm: str):
    """AveW's windows exactly as ``avew_score.avew_predictions`` selects them; their mean (AveW) and median."""
    a = pd.read_csv(c["avew"] / f"{f}.csv")
    w = pd.read_csv(c["whole"] / f"{f}.csv")
    w = w[(w.window == 0) & ~w.problem.isin(c["exclude"])]
    rows = pd.concat([a, w])
    look = rows[(rows.status == "ok") & rows.pred.notna()].set_index(["problem", "origin", "window"]).pred
    cuts = filt(w.drop_duplicates(["problem", "origin"]), bm)
    mean, med = [], []
    for r in cuts.itertuples():
        cut, m = int(r.n_train), avew_score.wind_window_count(int(r.n_train))
        vals = np.array([look.get((r.problem, r.origin, W if W < cut else 0), np.nan)
                         for W in avew_score.avew_windows(cut, m)])
        mean.append((r.problem, r.origin, float(np.mean(vals)), r.actual, r.naive))
        med.append((r.problem, r.origin, float(np.median(vals)), r.actual, r.naive))
    cols = ["problem", "origin", "pred", "actual", "naive"]
    return pd.DataFrame(mean, columns=cols), pd.DataFrame(med, columns=cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wind = {}
    for bm in BMS:
        for f in SAIL:
            d = windows(bm, f)
            wind[bm, f] = combine(d, "median")
            wind[bm, f, "whole"] = d[d.window == 0]

    # 1. against SCUM fitted to the whole series
    rows = []
    for bm, dr in SCUM_DIR.items():
        pp = pd.read_csv(RES / dr / "per_problem.csv")
        scum = filt(pp[pp.forecaster == "SCUM"], bm).set_index("problem")
        for lvl, col in (("whole", "full"), ("WIND", "median")):
            rows.append(dict(bm=bm, level=lvl, forecaster="SCUM", **compare(scum[col].dropna(), scum["full"].dropna())))
        for f in SAIL:
            for lvl, d in (("WIND", wind[bm, f]), ("whole", wind[bm, f, "whole"])):
                rows.append(dict(bm=bm, level=lvl, forecaster=f, **compare(relmae(d), scum["full"].dropna())))
    t = holm([r for r in rows if r["forecaster"] != "SCUM"], ["bm", "level"])
    t = pd.concat([pd.DataFrame([r for r in rows if r["forecaster"] == "SCUM"]), t])
    t.to_csv(args.out / "scum.csv", index=False, float_format="%.4g")
    print(t.round(3).to_string(index=False), "\n")

    # 2. AveW 2x2
    rows = []
    for bm in ["lssh99", "m4long"]:
        for f in ["AutoARIMA", "AutoETS"]:
            ref = relmae(wind[bm, f])
            mean, med = avew_combos(f, avew_score.CFG[bm], bm)
            g = windows(bm, f)
            for lab, d in (("AveW windows, mean (AveW)", mean), ("AveW windows, median", med),
                           ("WIND grid, mean", combine(g, "mean"))):
                rows.append(dict(bm=bm, forecaster=f, variant=lab, **compare(relmae(d), ref)))
    t = holm(rows, ["bm", "forecaster"])
    t.to_csv(args.out / "avew_2x2.csv", index=False, float_format="%.4g")
    print(t.round(3).to_string(index=False), "\n")

    # 3. SAIL against the unweighted mean and median of the six WIND members
    rows, per = [], []
    for bm in BMS:
        sail = pd.read_csv(RES / f"stew-train/audit/stew/{bm}/SAIL-6/per_problem_windows_from30.csv",
                           index_col=0)["rel_mse_last50 a=4"].dropna()
        sail = filt(sail, bm, col=None)
        allm = pd.concat([wind[bm, f].assign(member=f) for f in SAIL])
        for lab, how in (("mean", "mean"), ("median", "median")):
            c = allm.groupby(K).agg(pred=("pred", how), actual=("actual", "first"), naive=("naive", "first"),
                                    m=("member", "size")).reset_index()
            r = relmae(c)
            per.append(pd.DataFrame({"bm": bm, "combiner": lab, "problem": r.index, "rel_mae": r.values}))
            rows.append(dict(bm=bm, variant=f"{lab} of the six WIND members", **compare(r, sail)))
    pd.concat(per).to_csv(args.out / "sail_combiners_per_series.csv", index=False, float_format="%.6g")
    t = holm(rows, ["bm"])
    t.to_csv(args.out / "sail_combiners.csv", index=False, float_format="%.4g")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
