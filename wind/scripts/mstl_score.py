"""Score MSTL-SCUM / WIND-MSTL-SCUM (``mstl_scum.py``) against SCUM and WIND-SCUM on LSSH-98 test origins.

    python scripts/mstl_score.py                      # LSSH-98
    MSTL_BENCH=m4long python scripts/mstl_score.py    # the 761 long M4 series
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import os
BENCH = os.environ.get("MSTL_BENCH", "lssh99")
RES = Path(os.environ.get("MSTL_RES", f"/local/ajb2u23/Results/Forecasting/{BENCH}-mstl-scum-v2-8585c7bf/MSTL-SCUM.csv"))
SCUM_WIN = {"lssh99": "lssh99-window-fitstats-8585c7bf", "m4long": "m4long-window-8585c7bf"}[BENCH]
REF = {"lssh99": "lssh99-window-all", "m4long": "m4long-window"}[BENCH]
HERE = Path(__file__).parents[1]
EXCL = {"wind_farms_minutely_dataset_without_missing_values_T2", "wind_farms_minutely_dataset_without_missing_values_T5"}


def gm(x):
    return float(np.exp(np.log(np.asarray(x, float)).mean()))


def main() -> None:
    d = pd.read_csv(RES)
    d = d[(d.origin >= 30) & ~d.problem.isin(EXCL) & (d.status == "ok")]
    wide = d.pivot_table(index=["problem", "origin"], columns="window", values="pred")
    truth = d.drop_duplicates(["problem", "origin"]).set_index(["problem", "origin"])[["actual", "naive"]].loc[wide.index]
    # per-window SCUM forecasts from the window runs, same origins (for the ensembles, fixed in advance:
    # primary = median over the pooled windows of both versions; secondary = mean of the two WIND forecasts)
    sc = pd.read_csv(f"/local/ajb2u23/Results/Forecasting/{SCUM_WIN}/SCUM.csv",
                     usecols=["problem", "origin", "window", "pred", "status"])
    sc = sc[(sc.origin >= 30) & (sc.status == "ok")]
    sw = sc.pivot_table(index=["problem", "origin"], columns="window", values="pred").reindex(wide.index)
    pooled = pd.concat([wide, sw], axis=1).median(axis=1)
    f = pd.DataFrame({"whole": wide[0], "wind": wide.median(axis=1), "pooled": pooled,
                      "pair": (wide.median(axis=1) + sw.median(axis=1)) / 2}, index=wide.index).join(truth)
    g = f.groupby("problem")
    full = g.size()
    keep = full[full == 30].index
    nm = g.apply(lambda x: np.abs(x.actual - x.naive).mean())
    t = pd.DataFrame({"MSTL-SCUM": g.apply(lambda x: np.abs(x.whole - x.actual).mean()) / nm,
                      "WIND-MSTL-SCUM": g.apply(lambda x: np.abs(x.wind - x.actual).mean()) / nm,
                      "pooled median": g.apply(lambda x: np.abs(x.pooled - x.actual).mean()) / nm,
                      "mean of the two WIND": g.apply(lambda x: np.abs(x.pair - x.actual).mean()) / nm}).loc[keep]
    r = pd.read_csv(HERE / f"results/aeon-8585c7bf/{REF}/per_problem.csv")
    r = r[r.forecaster == "SCUM"].set_index("problem")
    t["SCUM"], t["WIND-SCUM"] = r["full"], r["median"]
    t = t.dropna()
    t["periods"] = d.groupby("problem").periods.first()
    cols = ["SCUM", "MSTL-SCUM", "WIND-SCUM", "WIND-MSTL-SCUM", "pooled median", "mean of the two WIND"]
    print(f"{len(t)} series")
    for c in cols:
        print(f"  {c:16s} geo {gm(t[c]):.3f}  median {t[c].median():.3f}")
    for a, b in [("MSTL-SCUM", "SCUM"), ("WIND-MSTL-SCUM", "WIND-SCUM"), ("WIND-MSTL-SCUM", "SCUM"),
                 ("pooled median", "WIND-SCUM"), ("mean of the two WIND", "WIND-SCUM")]:
        x = np.log(t[a] / t[b])
        print(f"  {a} vs {b}: better {(x < 0).sum()}/{(x > 0).sum()}, ratio {np.exp(x.mean()):.3f}, p={wilcoxon(x).pvalue:.3g}")
    t["ds"] = [re.sub(r"_dataset.*", "", p) for p in t.index]
    by = t.groupby("ds").agg(n=("SCUM", "size"), periods=("periods", "first"), **{c: (c, gm) for c in cols})
    by["mstl/scum"] = by["MSTL-SCUM"] / by["SCUM"]
    by["wind-mstl/wind"] = by["WIND-MSTL-SCUM"] / by["WIND-SCUM"]
    by["pooled/wind"] = by["pooled median"] / by["WIND-SCUM"]
    print(by.sort_values("wind-mstl/wind").round(3).to_string())
    o = HERE / "results/aeon-8585c7bf" / RES.parent.name.replace("lssh99-", "").replace("-8585c7bf", "")
    o.mkdir(parents=True, exist_ok=True)
    t.to_csv(o / "per_problem.csv")
    # every series of the collection: where MSTL is not run, MSTL-SCUM = SCUM and pooled = WIND-SCUM
    a = r[["full", "median"]].rename(columns={"full": "SCUM", "median": "WIND-SCUM"})
    a = a[~a.index.isin(EXCL)].dropna()
    a["pooled WIND-SCUM"] = t["pooled median"].reindex(a.index).fillna(a["WIND-SCUM"])
    a["MSTL run"] = a.index.isin(t.index)
    print(f"all {len(a)} series ({a['MSTL run'].sum()} with MSTL):")
    for c in ["SCUM", "WIND-SCUM", "pooled WIND-SCUM"]:
        print(f"  {c:18s} geo {gm(a[c]):.3f}")
    a.to_csv(o / "pooled_all_series.csv")
    by.to_csv(o / "by_dataset.csv")


if __name__ == "__main__":
    main()
