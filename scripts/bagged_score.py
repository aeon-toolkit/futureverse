"""Score bagged ETS (``bagged_ets.py``) against AutoETS (whole series) and WIND-AutoETS.

Bagged forecast at a test origin: the mean of the members' forecasts (published), and the
median (revised working paper) for reference; members whose fit failed are left out and
counted. Relative MAE per series over the 30 test origins; references from the window runs'
``per_problem.csv`` (``full``, ``median``). Series with any origin missing are left out.

    python scripts/bagged_score.py --benchmark lssh99
"""
from __future__ import annotations

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

RES = Path(os.path.expandvars("$RESULTS"))
HERE = Path(__file__).parents[1]
CFG = {
    "lssh99": ("lssh99-alternatives-8585c7bf", "lssh99-window-all",
               ("wind_farms_minutely_dataset_without_missing_values_T2",
                "wind_farms_minutely_dataset_without_missing_values_T5")),
    "sim": ("sim-alternatives-8585c7bf", "sim-window", ()),
    "m4long": ("m4long-alternatives-8585c7bf", "m4long-window", ()),
}


def gmean(x):
    return float(np.exp(np.log(np.asarray(x, float)).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=list(CFG), default="lssh99")
    a = ap.parse_args()
    alt, ref_dir, excl = CFG[a.benchmark]
    b = pd.read_csv(RES / alt / "bagged_ets" / "BaggedETS.csv")
    b = b[~b.problem.isin(excl)]
    ok = b[(b.status == "ok") & b.pred.notna()]
    g = ok.groupby(["problem", "origin"])
    f = pd.DataFrame({"mean": g.pred.mean(), "median": g.pred.median(), "n": g.size(),
                      "actual": g.actual.first(), "naive": g.naive.first()}).reset_index()
    full = f.groupby("problem").origin.nunique()
    f = f[f.problem.isin(full[full == 30].index)]
    gp = f.groupby("problem")
    nm = gp.apply(lambda x: np.abs(x.actual - x.naive).mean())
    rel = {k: (gp.apply(lambda x, k=k: np.abs(x[k] - x.actual).mean()) / nm)[nm > 0] for k in ("mean", "median")}
    r = pd.read_csv(HERE / "results/aeon-8585c7bf" / ref_dir / "per_problem.csv")
    r = r[r.forecaster == "AutoETS"].set_index("problem")
    tab = pd.DataFrame({"AutoETS (whole)": r["full"], "WIND-AutoETS": r["median"],
                        "Bagged ETS (mean)": rel["mean"], "Bagged ETS (median)": rel["median"]}).dropna()
    ranks = pd.DataFrame(rankdata(tab.to_numpy(), axis=1), index=tab.index, columns=tab.columns)
    out = []
    for m in tab.columns:
        row = dict(method=m, n=len(tab), geo=gmean(tab[m]), median=float(tab[m].median()),
                   avg_rank=float(ranks[m].mean()))
        for base in ("WIND-AutoETS", "AutoETS (whole)"):
            if m != base:
                d = np.log(tab[m] / tab[base])
                row[f"b/w vs {base}"] = f"{int((d < 0).sum())}/{int((d > 0).sum())}"
                row[f"p vs {base}"] = float(wilcoxon(d).pvalue) if (d != 0).any() else np.nan
        out.append(row)
    s = pd.DataFrame(out)
    s["members_failed"] = int(len(b) - len(ok))
    s["member_fits"] = int(len(b))
    s["cpu_h"] = float(b.fit_seconds.sum() / 3600)
    o = HERE / "results/aeon-8585c7bf/alternatives" / a.benchmark
    o.mkdir(parents=True, exist_ok=True)
    s.to_csv(o / "bagged_summary.csv", index=False)
    tab.to_csv(o / "bagged_per_problem.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
