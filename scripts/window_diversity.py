"""How diverse are forecasts from different training windows? (WIND paper)

On the 30 one-step test origins (window-run origins 30..59) of LSSH-98 and the long
M4 collection, from the stored window runs:

1. Model diversity (automatic forecasters that record the selected model): per
   series and origin, the number of distinct models chosen across the windows, and
   the share of windows whose model differs from the whole-series model, by window.
2. Error correlation: per series, the mean pairwise correlation of the one-step
   errors (30 test origins) between the windows of one forecaster, against the mean
   pairwise correlation between the whole-series fits of different forecasters.
3. Ambiguity decomposition (Krogh & Vedelsby 1995) for the equal-weight mean:
   mean member MSE = ensemble MSE + mean squared deviation of members from the
   ensemble mean. "Diversity share" = the deviation term / mean member MSE, i.e. the
   fraction of the average member's squared error that averaging removes. For
   windows of one forecaster (homogeneous) and for the whole-series fits of the
   forecasters (heterogeneous). Per series, then the median over series.

    python scripts/window_diversity.py --out results/aeon-8585c7bf/window-diversity
"""
from __future__ import annotations

import os
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
from paper_collections import keep as _keep  # noqa: E402
import pandas as pd

RES = Path(os.path.expandvars("$RESULTS"))
COLL = {"LSSH-98": RES / "lssh99-window-fitstats-8585c7bf", "Long M4": RES / "m4long-window-8585c7bf"}
FORECASTERS = ["AutoARIMA", "AutoETS", "AutoCES", "DOTM", "ARIMA", "Theta", "CES", "ETS", "SCUM"]
TEST0, NORIG = 30, 60


def load(d: Path, f: str) -> pd.DataFrame | None:
    p = d / f"{f}.csv"
    if not p.exists():
        return None
    cols = pd.read_csv(p, nrows=0).columns
    use = [c for c in ["problem", "origin", "window", "actual", "pred", "status", "model"] if c in cols]
    x = pd.read_csv(p, usecols=use)
    if d == COLL["Long M4"]:   # long M4 without its daily series and LSSH-98's (paper/paper_collections.py)
        x = x[[_keep(p, "m4long") for p in x.problem]]
    x = x[x.origin >= TEST0]
    x.loc[x.status != "ok", "pred"] = np.nan
    x["e"] = x.pred - x.actual
    # series whose test values are constant (LSSH-98 wind farms T2, T5): relative MAE is
    # undefined and the paper drops them (98 series); drop them here too
    const = x.groupby("problem").actual.transform("std") == 0
    return x[~const]


def model_diversity(x: pd.DataFrame) -> tuple[dict, pd.Series]:
    x = x.dropna(subset=["model"])
    g = x.groupby(["problem", "origin"])
    n_models = g.model.nunique()
    n_win = g.model.size()
    whole = x[x.window == 0].set_index(["problem", "origin"]).model
    x = x[x.window > 0].join(whole.rename("whole_model"), on=["problem", "origin"])
    x["differs"] = x.model != x.whole_model
    by_w = x.groupby("window").differs.mean()
    summ = {"windows per origin (median)": float(n_win.median()),
            "distinct models per origin (mean)": float(n_models.mean()),
            "origins with >1 model (%)": float(100 * (n_models > 1).mean()),
            "windows differing from whole (%)": float(100 * x.differs.mean())}
    return summ, by_w


def errors_matrix(x: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """problem -> origins x windows error matrix, windows complete over the test origins."""
    out = {}
    for p, g in x.groupby("problem"):
        m = g.pivot_table(index="origin", columns="window", values="e", aggfunc="first")
        m = m.loc[:, m.notna().all()]
        if m.shape[1] >= 2:
            out[p] = m
    return out


def mean_corr(m: pd.DataFrame) -> float:
    c = np.corrcoef(m.to_numpy().T)
    iu = np.triu_indices_from(c, 1)
    return float(np.nanmean(c[iu]))


def ambiguity(m: pd.DataFrame) -> float:
    e = m.to_numpy()
    member = (e ** 2).mean()
    ens = (e.mean(axis=1) ** 2).mean()
    return float((member - ens) / member) if member > 0 else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mod_rows, byw_rows, err_rows = [], [], []
    for coll, d in COLL.items():
        whole = {}
        for f in FORECASTERS:
            x = load(d, f)
            if x is None:
                continue
            if "model" in x and x.model.notna().any() and x.model.nunique() > 1:
                s, by_w = model_diversity(x)
                mod_rows.append({"collection": coll, "forecaster": f, **s})
                byw_rows += [{"collection": coll, "forecaster": f, "window": w, "differs": v} for w, v in by_w.items()]
            em = errors_matrix(x)
            err_rows.append({"collection": coll, "pool": f"windows of {f}", "series": len(em),
                             "members (median)": float(np.median([m.shape[1] for m in em.values()])),
                             "error correlation": float(np.nanmedian([mean_corr(m) for m in em.values()])),
                             "diversity share": float(np.nanmedian([ambiguity(m) for m in em.values()]))})
            w0 = x[x.window == 0].set_index(["problem", "origin"]).e
            whole[f] = w0
        het = pd.DataFrame(whole)
        ms = {p: g.droplevel(0).dropna(axis=1, how="any") for p, g in het.groupby(level=0)}
        ms = {p: m for p, m in ms.items() if m.shape[1] >= 2 and len(m) >= 10}
        err_rows.append({"collection": coll, "pool": "whole-series fits of the different forecasters",
                         "series": len(ms), "members (median)": float(np.median([m.shape[1] for m in ms.values()])),
                         "error correlation": float(np.nanmedian([mean_corr(m) for m in ms.values()])),
                         "diversity share": float(np.nanmedian([ambiguity(m) for m in ms.values()]))})
    mod, byw, err = pd.DataFrame(mod_rows), pd.DataFrame(byw_rows), pd.DataFrame(err_rows)
    mod.to_csv(args.out / "model_diversity.csv", index=False)
    byw.to_csv(args.out / "model_differs_by_window.csv", index=False)
    err.to_csv(args.out / "error_diversity.csv", index=False)
    pd.set_option("display.width", 200)
    print(mod.round(2).to_string(index=False), "\n")
    print(byw.pivot_table(index=["collection", "forecaster"], columns="window", values="differs").mul(100).round(0)
          .to_string(), "\n")
    print(err.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
