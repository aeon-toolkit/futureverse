"""STEW with level-2 weights from training-fit statistics, against past-error weights.

One-step rolling protocol, 60 origins (0-29 validation, 30-59 test), on LSSH-99
(``--benchmark lssh99``) or the 761 long M4 series (``--benchmark m4long``), from the
window runs with a residual store (``window_resid.py``). Level 1 is WIND: per member
and origin, the median of its forecasts over every window. Level 2 at test origin t,
over the members with a forecast:

- ``rolling a=<a>``: CAWPE, w ∝ (1 / MSE)^a, MSE of the member's WIND forecasts over
  test origins 30..t-1 (STEW);
- ``<stat> a=<a>``: w ∝ (1 / s)^a, s the member's training statistic at origin t
  (``window_resid.STATS``; fits to data before t only), averaged over its windows
  (``--over windows``, default) or from the whole-series fit (``--over whole``);
- ``gain <stat> a=<a>``: for a statistic relative to naive (``rel_*``),
  w ∝ max(0, 1 - s)^a, the fit's improvement over naive (equal weights where no
  member improves on naive);
- ``median``: unweighted median.

``--level1 whole`` replaces WIND by each member's whole-series forecast (STEW without WIND).

Members without a training statistic at an origin (no residuals, or a relative
statistic on training data with no naive error) get the median weight of the others;
where no member has one, the unweighted median. Scored on origins 40..59 (``--warm 0``: 30..59); relative MAE (naive = last value),
geometric mean; series with zero naive MAE dropped; Wilcoxon against ``rolling a=4``.

    python scripts/stew_train.py --benchmark lssh99 --stats rel_mse mse \\
        --out results/aeon-8585c7bf/stew-train/lssh99
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from window_resid import STATS, fit_stats  # noqa: E402

RES = Path("/local/ajb2u23/Results/Forecasting")
STORE = {"lssh99": RES / "lssh99-window-resid-8585c7bf",
         "m4long": RES / "m4long-window-resid-8585c7bf",
         "elecd": RES / "elecd-window-resid-8585c7bf",
         "giftsub": RES / "giftsub-window-resid-8585c7bf",
         "fevsub": RES / "fevsub-window-resid-8585c7bf"}
POOL = ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "CES", "DOTM", "Theta", "SETAR", "TVP",
        "TVPDiff"]
T0, WARM = 30, 10
A = [1, 2, 4]


def weighted(f, w):
    ok = np.isfinite(f) & np.isfinite(w)
    if not ok.any():   # no member has the statistic here (e.g. constant training data)
        return float(np.nanmedian(f))
    w = w[ok]
    if w.sum() <= 0:
        return float(np.mean(f[ok]))
    return float(w @ f[ok] / w.sum())


def fill(s):
    """Members without a statistic get the median of the others' (NaN if none)."""
    s = s.copy()
    if np.isfinite(s).any():
        s[~np.isfinite(s)] = np.nanmedian(s)
    return s


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", choices=list(STORE), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", nargs="+", default=POOL)
    ap.add_argument("--stats", nargs="+", default=["rel_mse", "mse"], choices=list(STATS))
    ap.add_argument("--over", choices=["windows", "whole"], default="windows")
    ap.add_argument("--override-store", type=Path,
                    help="a rerun of some members on some series (run_nolagmax.sh): its rows replace "
                         "the store's for those members and series")
    ap.add_argument("--level1", choices=["wind", "whole", "both"], default="wind",
                    help="whole: each member's whole-series forecast instead of WIND (implies --over "
                         "whole); both: each member twice, as WIND and as <member>@whole")
    ap.add_argument("--warm", type=int, default=WARM,
                    help="score from test origin 30 + warm (default 10, the warm-up of the rolling weights; "
                         "0 scores all 30 test origins, rolling a=4 then starting from the median)")
    ap.add_argument("--save-forecasts", nargs="*", default=[],
                    help="also write the test forecasts of these combinations (e.g. 'rel_mse_last50 a=4') to "
                         "forecasts_<tag>.csv: problem, origin, method, pred, actual, naive")
    ap.add_argument("--alphas", nargs="+", type=float, default=list(A),
                    help="weight exponents a (default 1 2 4); a = 0 gives the unweighted mean")
    args = ap.parse_args()
    A[:] = [int(a) if float(a).is_integer() else a for a in args.alphas]
    if args.level1 == "whole":
        args.over = "whole"
    os.environ["WINDOW_BENCHMARK"] = args.benchmark
    from series_source import sub_daily  # noqa: E402

    store = STORE[args.benchmark]
    pool = [m for m in args.pool if (store / f"{m}.csv").exists()]
    if missing := sorted(set(args.pool) - set(pool)):
        print("not in the store, left out:", ", ".join(missing))
    args.out.mkdir(parents=True, exist_ok=True)
    preds, stat = [], []
    if args.level1 == "both":
        pool = pool + [f"{m}@whole" for m in pool]
    for m in pool:
        src, whole = m.split("@")[0], m.endswith("@whole")
        d = pd.read_csv(store / f"{src}.csv", usecols=["problem", "origin", "window", "actual",
                                                    "naive", "pred", "status"])
        d.loc[d.status != "ok", "pred"] = np.nan
        s = fit_stats(store, src, args.stats)
        ov = args.override_store
        if ov is not None and (ov / f"{src}.csv").exists():
            d2 = pd.read_csv(ov / f"{src}.csv", usecols=list(d.columns))
            d2.loc[d2.status != "ok", "pred"] = np.nan
            d = pd.concat([d[~d.problem.isin(d2.problem)], d2])
            s2 = fit_stats(ov, src, args.stats)
            s = pd.concat([s[~s.problem.isin(d2.problem)], s2])
        if args.level1 == "whole" or whole:
            d = d[d.window == 0]
        preds.append(d.assign(member=m))
        s = s.assign(member=m)
        stat.append(s[s.window == 0] if args.over == "whole" or whole else s)
    d, s = pd.concat(preds), pd.concat(stat)
    F_all = d.groupby(["problem", "member", "origin"]).pred.median()
    S_all = s.groupby(["problem", "member", "origin"])[args.stats].mean()
    truth = d.drop_duplicates(["problem", "origin"]).set_index(["problem", "origin"])
    idx = pd.MultiIndex.from_product([pool, range(60)])
    res, saved = {}, []
    for prob in sorted(d.problem.unique()):
        t = truth.loc[prob].reindex(range(60))
        y, nv = t.actual.to_numpy(), t.naive.to_numpy()
        n_mae = np.abs(nv[T0 + args.warm:] - y[T0 + args.warm:]).mean()
        if not n_mae > 0:
            continue
        F = F_all.loc[prob].reindex(idx).to_numpy().reshape(len(pool), 60)
        S = {k: S_all.loc[prob][k].reindex(idx).to_numpy().reshape(len(pool), 60)
             for k in args.stats}
        out = {}
        for o in range(T0 + args.warm, 60):
            past = np.nanmean((F[:, T0:o] - y[T0:o]) ** 2, axis=1)
            f = F[:, o]
            fc = {"median": float(np.nanmedian(f))}
            for a in A:
                fc[f"rolling a={a}"] = weighted(f, (1 / (past + 1e-12)) ** a)
                for k in args.stats:
                    v = fill(S[k][:, o])
                    fc[f"{k} a={a}"] = weighted(f, (1 / (v + 1e-12)) ** a)
                    if k.startswith("rel_"):
                        fc[f"gain {k} a={a}"] = weighted(f, np.maximum(0, 1 - v) ** a)
            for k, v in fc.items():
                out.setdefault(k, []).append(abs(v - y[o]))
            for k in args.save_forecasts:
                saved.append((prob, o, k, fc[k], y[o], nv[o]))
        res[prob] = {k: np.mean(v) / n_mae for k, v in out.items()}
    rel = pd.DataFrame(res).T.dropna()
    sd = rel.index.map(sub_daily).to_numpy(bool)
    gm = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
    tab = pd.DataFrame({c: dict(sub_daily=gm(rel[c][sd]), daily_or_slower=gm(rel[c][~sd]),
                                all=gm(rel[c])) for c in rel}).T.sort_values("all")
    rk = "rolling a=4" if "rolling a=4" in rel else "median"
    ref = rel[rk]
    tab[f"better than {rk}"] = [(rel[c] < ref).sum() for c in tab.index]
    tab["worse"] = [(rel[c] > ref).sum() for c in tab.index]
    tab["p"] = [np.nan if c == rk else wilcoxon(rel[c], ref).pvalue for c in tab.index]
    tag = f"level1_{args.level1}" if args.level1 != "wind" else args.over
    if args.warm != WARM:
        tag += f"_from{T0 + args.warm}"
    tab.round(6).to_csv(args.out / f"summary_{tag}.csv")
    rel.to_csv(args.out / f"per_problem_{tag}.csv")
    if saved:
        pd.DataFrame(saved, columns=["problem", "origin", "method", "pred", "actual", "naive"]).to_csv(
            args.out / f"forecasts_{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{args.benchmark}: {len(rel)} series ({sd.sum()} sub-daily), pool {len(pool)}: "
          f"{', '.join(pool)}; statistics over {args.over}; test origins {T0 + args.warm}..59")
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
