"""Score AveW (``avew_window.py``) and Pesaran-Timmermann (2007) cross-validation and
inverse-MSFE combination over the same windows against the existing whole-series, WIND-Median and
WIND-Mean results, on the 30 test origins (30..59).

AveW forecast at an origin = arithmetic mean of the forecasts from the windows
``avew.avew_windows(T, wind_window_count(T))``; the whole-series member (``window == 0``) is
read from the existing window results (same code and commit). Relative MAE per series:
test MAE / naive MAE (as ``lssh99_window_score.py``). Reference methods are read from that
script's ``per_problem.csv`` (``full``, ``median`` = WIND-Median, ``average`` = WIND-Mean).

Reports per forecaster: geometric mean and median relative MAE, average rank among the four
methods, wins/ties/losses against WIND-Median, % difference in geometric mean relative MAE
against WIND-Median, Wilcoxon signed-rank p (log ratios) against WIND-Median Holm-corrected
over the three comparisons within each forecaster, fits and failures, and fit CPU time.

    python scripts/avew_score.py --benchmark lssh99
"""

from __future__ import annotations

import os

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from avew import avew_windows, avew_windows_abs, wind_window_count  # noqa: E402

RES = Path(os.environ.get("RESULTS", "/local/ajb2u23/Results/Forecasting"))
HERE = Path(__file__).parents[1]
CFG = {
    "lssh99": dict(avew=RES / "lssh99-alternatives-8585c7bf/avew", whole=RES / "lssh99-window-fitstats-8585c7bf",
                   ref=HERE / "results/aeon-8585c7bf/lssh99-window-all/per_problem.csv",
                   out=HERE / "results/aeon-8585c7bf/alternatives/lssh99",
                   exclude=("wind_farms_minutely_dataset_without_missing_values_T2",
                            "wind_farms_minutely_dataset_without_missing_values_T5")),
    "m4long": dict(avew=RES / "m4long-alternatives-8585c7bf/avew", whole=RES / "m4long-window-8585c7bf",
                   ref=HERE / "results/aeon-8585c7bf/m4long-window/per_problem.csv",
                   out=HERE / "results/aeon-8585c7bf/alternatives/m4long", exclude=()),
    "giftsub": dict(avew=RES / "giftsub-alternatives-8585c7bf/avew", whole=RES / "giftsub-window-resid-8585c7bf",
                    ref=HERE / "results/aeon-8585c7bf/giftsub-window/per_problem.csv",
                    out=HERE / "results/aeon-8585c7bf/alternatives/giftsub", exclude=()),
    "fevsub": dict(avew=RES / "fevsub-alternatives-8585c7bf/avew", whole=RES / "fevsub-window-resid-8585c7bf",
                   ref=HERE / "results/aeon-8585c7bf/fevsub-window/per_problem.csv",
                   out=HERE / "results/aeon-8585c7bf/alternatives/fevsub", exclude=()),
    "sim": dict(avew=RES / "sim-alternatives-8585c7bf/avew", whole=RES / "sim-window-8585c7bf",
                ref=HERE / "results/aeon-8585c7bf/sim-window/per_problem.csv",
                out=HERE / "results/aeon-8585c7bf/alternatives/sim", exclude=()),
}
TEST0 = 30
MIN_WINDOW = None  # --variant avew15: Pesaran and Pick's absolute minimum window
M = None  # --m: fixed number of windows (default: the WIND window count at that history length)
ROLL = 30  # P-T evaluation window (their omega-tilde): the preceding 30 origins


def gmean(x) -> float:
    return float(np.exp(np.log(np.asarray(x, dtype=float)).mean()))


def holm(p: list[float]) -> list[float]:
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return list(adj)


def avew_predictions(f: str, c: dict) -> tuple[pd.DataFrame, dict]:
    a = pd.read_csv(c["avew"] / f"{f}.csv")
    w = pd.read_csv(c["whole"] / f"{f}.csv")
    w = w[w.window == 0]
    w = w[~w.problem.isin(c["exclude"])]
    rows = pd.concat([a, w])
    ok = rows[(rows.status == "ok") & rows.pred.notna()]
    look = ok.set_index(["problem", "origin", "window"]).pred
    cuts = w.drop_duplicates(["problem", "origin"]).set_index(["problem", "origin"])  # history length
    out, missing, members = [], 0, {}
    for (p, o), r in cuts.iterrows():
        cut = int(r.n_train)
        m = M or wind_window_count(cut)
        vals = np.array([look.get((p, o, W if W < cut else 0), np.nan)
                         for W in (avew_windows(cut, m) if MIN_WINDOW is None
                          else avew_windows_abs(cut, m, MIN_WINDOW))])
        missing += int(np.isnan(vals).sum())
        members[(p, o)] = vals
        out.append((p, o, float(np.mean(vals)), float(r.actual), float(r.naive)))
    d = pd.DataFrame(out, columns=["problem", "origin", "pred", "actual", "naive"])
    # Pesaran and Timmermann (2007) without a break test, on the same (thinned) start dates:
    # cross-validation (their eq. 21) and inverse-MSFE weights (eq. 23), MSFE over the preceding
    # ROLL origins (their omega-tilde). Their pooled forecast (eq. 25) is the AveW mean above.
    actual = d.set_index(["problem", "origin"]).actual
    cv, wt = [], []
    for (p, o), vals in members.items():
        if o < TEST0:
            cv.append(np.nan), wt.append(np.nan)
            continue
        # if the window count changed between origins (the history crossed a WIND grid length),
        # match each candidate to the earlier origin's window with the nearest fraction w_i
        m = vals.size
        err = []
        for k in range(o - ROLL, o):
            v = members[(p, k)]
            idx = np.round(np.arange(m) * (v.size - 1) / max(m - 1, 1)).astype(int)
            err.append((v[idx] - actual[(p, k)]) ** 2)
        msfe = np.nanmean(np.array(err), axis=0)
        # ties: the longest window (last), as for the existing rolling selection
        best = vals.size - 1 - int(np.nanargmin(msfe[::-1]))
        cv.append(vals[best])
        iw = 1 / np.maximum(msfe, 1e-300)
        wt.append(float(np.nansum(iw * vals) / np.nansum(iw)))
    d["pt_cv"], d["pt_weighted"] = cv, wt
    stats = dict(fits=int(len(a)), failures=int(((a.status != "ok") | a.pred.isna()).sum()),
                 missing_members=missing, avew_cpu_h=float(a.fit_seconds.sum() / 3600),
                 whole_cpu_h=float(w.fit_seconds.sum() / 3600))
    return d, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=list(CFG), default="lssh99")
    ap.add_argument("--forecasters", nargs="+", default=["AutoARIMA", "AutoETS", "SCUM"])
    ap.add_argument("--variant", choices=["avew", "avew15"], default="avew")
    ap.add_argument("--m", type=int, help="fixed window count (results dir <variant>-m<m>)")
    args = ap.parse_args()
    global MIN_WINDOW, M
    c = dict(CFG[args.benchmark])
    if args.variant == "avew15":
        MIN_WINDOW = 15
        c["avew"] = c["avew"].parent / "avew15"
        c["out"] = c["out"] / "avew15"
    if args.m:
        M = args.m
        c["avew"] = c["avew"].parent / f"{c['avew'].name}-m{args.m}"
        c["out"] = c["out"].parent / f"{c['out'].name}-m{args.m}" if args.variant == "avew15" \
            else c["out"] / f"avew-m{args.m}"
    c["out"].mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(c["ref"])
    summ, per = [], []
    for f in args.forecasters:
        if not (c["avew"] / f"{f}.csv").exists():
            print("no AveW results for", f)
            continue
        d, st = avew_predictions(f, c)
        d.to_csv(c["out"] / f"avew_predictions_{f}.csv", index=False)
        t = d[d.origin >= TEST0]
        g = t.groupby("problem")
        nm = g.apply(lambda x: np.abs(x.actual - x.naive).mean())
        def rel(col):
            return (g.apply(lambda x: np.abs(x[col] - x.actual).mean()) / nm)[nm > 0].dropna()
        r = ref[ref.forecaster == f].set_index("problem")
        tab = pd.DataFrame({"whole": r["full"], "WIND-Median": r["median"], "WIND-Mean": r["average"],
                            "AveW (= P-T pooled)": rel("pred"), "P-T cross-validation": rel("pt_cv"),
                            "P-T inverse MSFE": rel("pt_weighted")}).dropna()
        tab = tab[~tab.index.isin(c["exclude"])]
        per.append(tab.assign(forecaster=f))
        ranks = pd.DataFrame(rankdata(tab.to_numpy(), axis=1), index=tab.index, columns=tab.columns)
        others = [m for m in tab.columns if m != "WIND-Median"]
        ps = [wilcoxon(np.log(tab[m] / tab["WIND-Median"])).pvalue for m in others]
        padj = dict(zip(others, holm(ps)))
        for m in tab.columns:
            row = dict(forecaster=f, method=m, n=len(tab), geo=gmean(tab[m]), median=float(tab[m].median()),
                       avg_rank=float(ranks[m].mean()))
            if m != "WIND-Median":
                dlt = np.log(tab[m] / tab["WIND-Median"])
                row.update(wins=int((dlt < -1e-12).sum()), ties=int((dlt.abs() <= 1e-12).sum()),
                           losses=int((dlt > 1e-12).sum()),
                           pct_vs_wind=100 * (gmean(tab[m]) / gmean(tab["WIND-Median"]) - 1), p_holm=padj[m])
            if m.startswith("AveW"):
                row.update(st)
            summ.append(row)
    s = pd.DataFrame(summ)
    s.to_csv(c["out"] / "avew_summary.csv", index=False)
    pd.concat(per).to_csv(c["out"] / "avew_per_problem.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
