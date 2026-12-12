"""STEW on M4 against FFORMA (official entry 245 and our reproduction) and SCUM.

STEW on M4 (holdout protocol, as FFORMA): per series and member,
- level 1: WIND, the step-wise median of the member's forecasts over every
  window (default grid, windows shorter than the series, plus the whole series)
  on the 5,070 series with >= 500 points; the whole-series forecast elsewhere.
  Applied separately to the holdout forecast (``split=val``: fitted to the
  training series less its last h points) and the test forecast;
- level 2: CAWPE a=4, weights proportional to (1 / holdout MSE of the level-1
  forecast) ** 4, weighted mean of the level-1 test forecasts.

Pool: AutoARIMA, AutoCES, AutoETS, AutoTAR, CES, DOTM, Theta, SETAR (TVP is left
out: it has no whole-series holdout run on M4). ``--pool ... TVPDiff`` adds TVP on first
differences (runs exist); on M4 it lowers OWA from 0.881 to 0.887, so it is not in
the default pool (results/aeon-8585c7bf/m4-stew-tvpdiff). ``CAWPE whole`` is the same
level 2 over whole-series members only. All members M4-deseasonalised.

Guard: AutoTAR and SETAR iterate explosive regimes over M4 horizons (forecasts
up to 1e50 on a few thousand series; never an issue one step ahead). A member's
level-1 forecast that leaves [min - r, max + r] of its training data
(r = max - min) counts as a failure of that member on that series, in either
split.

Scored with the M4 OWA against Naive2, on all 100,000 series and on the 5,070
long ones; paired Wilcoxon on per-series sMAPE and MASE against FFORMA.

    python scripts/m4_stew.py --out results/aeon-8585c7bf/m4-stew
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
from m4_score import FREQS, read_tsf_train  # noqa: E402
from m4_window_score import M4_HOME, load_truth, read_wide  # noqa: E402

RES = Path(os.path.expandvars("$RESULTS"))
HOLDOUT = RES / "m4-holdout-8585c7bf"
WINDOWS = [RES / "m4-window-8585c7bf", RES / "m4-window-stew-8585c7bf",
           RES / "m4-window-tvpdiff-8585c7bf"]
FFORMA_REPRO = RES / "fforma/reproduced_submission.csv"
POOL = ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "CES", "DOTM", "Theta", "SETAR"]


def read_runs(path):
    """{(id, split): {window: forecast}} for ok rows."""
    d = pd.read_csv(path, usecols=["id", "split", "window", "status", "pred"])
    d = d[(d.status == "ok") & d.pred.notna()]
    out = {}
    for i, s, w, p in zip(d.id, d.split, d.window, d.pred):
        f = np.asarray(json.loads(p), float)
        if np.isfinite(f).all():
            out.setdefault((i, s), {})[int(w)] = f
    return out


def member_forecasts(name):
    """{(id, split): (whole forecast, WIND forecast)}; WIND = whole where not windowed."""
    whole = read_runs(HOLDOUT / f"{name}.csv")
    win = next((read_runs(d / f"{name}.csv") for d in WINDOWS if (d / f"{name}.csv").exists()), {})
    out = {}
    for k, v in whole.items():
        w = win.get(k)
        out[k] = (v[0], np.median(np.stack(list(w.values())), axis=0) if w else v[0])
    return out, {k[0] for k in win}


def sane(f, y):
    lo, hi = y.min(), y.max()
    r = hi - lo
    return bool(np.all((f >= lo - r) & (f <= hi + r)))


def cawpe(F, mse, a=4):
    w = (1 / (mse + 1e-12)) ** a
    return (w / w.sum()) @ F


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", nargs="+", default=POOL)
    ap.add_argument("--no-guard", action="store_true")
    args = ap.parse_args()
    POOL[:] = args.pool
    args.out.mkdir(parents=True, exist_ok=True)
    train = {f: read_tsf_train(f) for f in FREQS}
    truth = load_truth({f: sorted(train[f]) for f in FREQS})
    mem, long_ids = {}, set()
    for n in POOL:
        mem[n], ids = member_forecasts(n)
        long_ids |= ids
        print(f"{n}: {len(mem[n]):,} (id, split) whole, {len(ids):,} windowed series", flush=True)
    preds = {"STEW": {}, "CAWPE whole": {}, "Naive2": {}}
    for i, t in truth.items():
        preds["Naive2"][i] = t["naive2"]
        hold, y = t["holdout"], train[t["freq"]][i]
        for j, name in ((1, "STEW"), (0, "CAWPE whole")):
            ok = [n for n in POOL if (i, "val") in mem[n] and (i, "test") in mem[n]
                  and (args.no_guard or (sane(mem[n][(i, "val")][j], y[:-hold.size])
                                         and sane(mem[n][(i, "test")][j], y)))]
            if not ok:
                continue
            F = np.stack([mem[n][(i, "test")][j] for n in ok])
            mse = np.array([np.mean((mem[n][(i, "val")][j] - hold) ** 2) for n in ok])
            preds[name][i] = cawpe(F, mse)
    for name, p in (("FFORMA (M4 entry 245)", M4_HOME / "official/submission-245.csv"),
                    ("FFORMA (our reproduction)", FFORMA_REPRO),
                    ("SCUM (M4 entry 036)", M4_HOME / "official/submission-036.csv")):
        w = read_wide(p)
        preds[name] = {i: w.loc[i].to_numpy(float)[: t["test"].size] for i, t in truth.items()}
    rows = []
    for m, p in preds.items():
        for i, t in truth.items():
            if i in p:
                e = np.abs(t["test"] - p[i])
                rows.append(dict(method=m, id=i, frequency=t["freq"], long=i in long_ids,
                                 smape=np.mean(200 * e / (np.abs(t["test"]) + np.abs(p[i]))),
                                 mase=e.mean() / t["scale"]))
    d = pd.DataFrame(rows)
    n_by = d.groupby("method").id.nunique()
    print("series per method:", n_by.to_dict())
    d.to_csv(args.out / "per_series.csv.gz", index=False)
    nv = d[d.method == "Naive2"].set_index("id")
    out = {}
    for m, g in d.groupby("method"):
        g = g.set_index("id")
        r = {}
        for f in FREQS + ["all", "long (>= 500)"]:
            ids = (g.index if f == "all" else g.index[g.long] if f.startswith("long")
                   else g.index[g.frequency == f])
            r[f] = 0.5 * (g.loc[ids].smape.mean() / nv.loc[ids].smape.mean()
                          + g.loc[ids].mase.mean() / nv.loc[ids].mase.mean())
        r["n"] = len(g)
        out[m] = r
    tab = pd.DataFrame(out).T.sort_values("all")
    tab.round(4).to_csv(args.out / "owa.csv")
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string())
    lines = []
    for ref in ("FFORMA (M4 entry 245)", "FFORMA (our reproduction)"):
        for sub, sel in (("all", slice(None)), ("long", True)):
            a = d[d.method == "STEW"].set_index("id")
            b = d[d.method == ref].set_index("id")
            ids = a.index.intersection(b.index)
            if sub == "long":
                ids = ids[a.loc[ids].long.to_numpy()]
            for met in ("smape", "mase"):
                x, y = a.loc[ids, met], b.loc[ids, met]
                lines.append(dict(ref=ref, subset=sub, metric=met, n=len(ids), stew_better=int((x < y).sum()),
                                  stew_worse=int((x > y).sum()), p=wilcoxon(x, y).pvalue))
    w = pd.DataFrame(lines)
    w.to_csv(args.out / "wilcoxon_vs_fforma.csv", index=False)
    print(w.to_string())


if __name__ == "__main__":
    main()
