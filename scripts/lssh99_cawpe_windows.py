"""CAWPE over statistical forecasters with training windows, on LSSH-99.

Pool (10): AutoARIMA, AutoCES, AutoETS, AutoTAR, CES, DOTM, Theta (window runs:
whole series and the last 50 ... 7,500 points, 60 origins, in
``lssh99-window-fitstats-8585c7bf``); SETAR (``lssh99-window-setar-8585c7bf``); TVP
(windows <= 2,000 in ``lssh99-window-tvp-8585c7bf``, whole series from the AALTD runs,
whose origins 0..29 are window origins 30..59, checked equal for AutoETS); TVPDiff,
TVP on first differences with 100 lags (whole series and every window, in
``lssh99-window-tvpdiff-8585c7bf``). Members without window runs enter as whole series.

Scored like ``lssh99_cawpe.py``: on window origins 30..59 (= AALTD 0..29), the first
10 as warm-up, test on the last 20; weights use only earlier origins (the windowed
member combination may also use validation origins 0..29, which are earlier still).

- ``whole``: each forecaster fitted to the whole series (reproduces lssh99_cawpe);
- ``windowed``: each windowed forecaster replaced by its window combination:
  ``--level1 wind`` (default) is WIND, the median of every window (grid windows
  shorter than the series plus the whole series); ``--level1 better-half`` is the
  earlier STEW level 1, the median of the better half by MSE on the previous 30 origins;
- ``flat``: every (forecaster, window) forecast is a separate member.

For each, CAWPE a=4 (weights ∝ (1/MSE so far)^4), select-best, top-3 median, and the
unweighted median and mean of the members.
SCUM (whole) and SCUM windowed (same level 1) are scored alone for reference.

    python scripts/lssh99_cawpe_windows.py --out results/aeon-8585c7bf/lssh99-cawpe-windows
"""
from __future__ import annotations

import os
import argparse
import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from series_source import sub_daily  # noqa: E402

RES = Path(os.path.expandvars("$RESULTS"))
WIN_DIRS = [RES / "lssh99-window-fitstats-8585c7bf", RES / "lssh99-window-setar-8585c7bf",
            RES / "lssh99-window-tvp-8585c7bf", RES / "lssh99-window-tvpdiff-8585c7bf"]
AALTD = RES / "aaltd-8585c7bf"
POOL = ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "CES", "DOTM", "Theta", "SETAR", "TVP",
        "TVPDiff"]
T0, WARM, NVAL = 30, 10, 30


def load():
    """Array preds[problem] -> dict member -> (60,) one-step forecasts (nan where missing)."""
    rows = []
    def whole(f):   # whole series, from the AALTD runs (origins shifted by 30)
        a = pd.concat(pd.read_csv(p, usecols=["forecaster", "problem", "origin", "actual", "pred", "status"])
                      for p in AALTD.glob(f"*/{f}.csv")).drop_duplicates(["problem", "origin"])
        a["origin"] += T0
        a["window"] = 0
        return a

    for f in dict.fromkeys(POOL + ["SCUM", "AutoETS"]):   # AutoETS rows carry actual/naive
        for d in WIN_DIRS:
            p = d / f"{f}.csv"
            if p.exists():
                w = pd.read_csv(p, usecols=["forecaster", "problem", "origin", "window", "actual",
                                            "naive", "pred", "status"])
                rows.append(w)
                if not (w.window == 0).any():   # capped runs (TVP <= 2,000) lack the whole-series fit
                    rows.append(whole(f))
                break
        else:
            rows.append(whole(f))
    d = pd.concat(rows)
    d.loc[d.status != "ok", "pred"] = np.nan
    truth = d[d.forecaster == "AutoETS"].drop_duplicates(["problem", "origin"]).set_index(["problem", "origin"])
    return d, truth


def better_half(F, e2, t):
    """Median of the better half of the windows (rows of F) by MSE over the previous 30 origins."""
    ok = np.isfinite(F[:, t])
    mse = np.nanmean(e2[:, max(0, t - NVAL):t], axis=1)
    ok &= np.isfinite(mse)
    if not ok.any():
        return np.nan
    idx = np.where(ok)[0]
    idx = idx[np.argsort(mse[idx])][: max(1, (len(idx) + 1) // 2)]
    return float(np.median(F[idx, t]))


def wind(F, t):
    """WIND: median of every window's forecast at origin t (failed windows dropped)."""
    v = F[:, t][np.isfinite(F[:, t])]
    return float(np.median(v)) if v.size else np.nan


def ensembles(M, y, t):
    """CAWPE a=4, select, top-3 median over members (rows of M) at origin t, using origins T0..t-1."""
    e2 = (M[:, T0:t] - y[T0:t]) ** 2
    mse = np.nanmean(e2, axis=1) + 1e-12
    ok = np.isfinite(M[:, t]) & np.isfinite(mse)
    f, mse = M[ok, t], mse[ok]
    order = np.argsort(mse)
    w = (1 / mse) ** 4
    return {"CAWPE a=4": float(w @ f / w.sum()), "select": float(f[order[0]]),
            "top-3 median": float(np.median(f[order[:3]])), "median": float(np.median(f)),
            "mean": float(f.mean())}


def main():
    warnings.simplefilter("ignore", RuntimeWarning)  # nanmean over all-missing windows
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", nargs="+", default=POOL)
    ap.add_argument("--level1", choices=["wind", "better-half"], default="wind")
    args = ap.parse_args()
    POOL[:] = args.pool
    args.out.mkdir(parents=True, exist_ok=True)
    d, truth = load()
    windowed = sorted(d[d.window > 0].forecaster.unique())
    print("windowed:", ", ".join(w for w in windowed if w in POOL), "| whole only:",
          ", ".join(f for f in POOL if f not in windowed))
    res = {}
    for prob, g in d.groupby("problem"):
        y = truth.loc[prob].actual.reindex(range(60)).to_numpy()
        nv = truth.loc[prob].naive.reindex(range(60)).to_numpy()
        if not np.isfinite(nv).all():   # AALTD-only naive not needed: AutoETS window runs carry it
            continue
        per = {}
        for (f, w), s in g.groupby(["forecaster", "window"]):
            per[(f, w)] = s.set_index("origin").pred.reindex(range(60)).to_numpy()
        comb = {}
        for f in POOL + ["SCUM"]:
            ws = sorted(w for (ff, w) in per if ff == f)
            F = np.stack([per[(f, w)] for w in ws])
            e2 = (F - y) ** 2
            if args.level1 == "wind":
                comb[f] = np.array([wind(F, t) for t in range(60)])
            else:
                comb[f] = np.array([better_half(F, e2, t) if t >= 1 else np.nan for t in range(60)])
        whole = np.stack([per[(f, 0)] for f in POOL])
        win = np.stack([comb[f] for f in POOL])
        flat = np.stack([per[k] for k in per if k[0] in POOL])
        out = {}
        for t in range(T0 + WARM, 60):
            for name, M in (("whole", whole), ("windowed", win), ("flat", flat)):
                for k, v in ensembles(M, y, t).items():
                    out.setdefault(f"{name}: {k}", []).append(abs(v - y[t]))
            out.setdefault("SCUM (whole)", []).append(abs(per[("SCUM", 0)][t] - y[t]))
            out.setdefault("SCUM windowed", []).append(abs(comb["SCUM"][t] - y[t]))
        n_mae = np.abs(nv[T0 + WARM:] - y[T0 + WARM:]).mean()
        res[prob] = {k: np.mean(v) / n_mae for k, v in out.items()}
    rel = pd.DataFrame(res).T.dropna()
    sd = rel.index.map(sub_daily).to_numpy(bool)
    gm = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
    s = pd.DataFrame({c: dict(sub_daily=gm(rel[c][sd]), daily_or_slower=gm(rel[c][~sd]), all=gm(rel[c]))
                      for c in rel}).T.sort_values("all")
    s.round(6).to_csv(args.out / "summary.csv")
    rel.to_csv(args.out / "per_problem.csv")
    pd.set_option("display.width", 200)
    print(f"\n{len(rel)} series, test origins {T0 + WARM}..59\n", s.round(3).to_string())
    for ref in ("SCUM (whole)", "SCUM windowed", "whole: CAWPE a=4"):
        for m in ("windowed: CAWPE a=4", "flat: CAWPE a=4"):
            a, b = rel[m], rel[ref]
            print(f"{m} vs {ref}: better {(a < b).sum()}, worse {(a > b).sum()}, p={wilcoxon(a, b).pvalue:.2g}")


if __name__ == "__main__":
    main()
