"""STEW on M4 with in-sample weights vs holdout weights, against FFORMA.

Members: the five with stored in-sample one-step errors (AutoARIMA, AutoCES,
AutoETS, CES, DOTM; AutoTAR, Theta, SETAR and TVP record none). Level 1 as in
``m4_stew.py`` (WIND on the series with >= 500 points, whole series elsewhere).
Level 2, CAWPE a=4 with the member's score being either
- ``holdout``: MSE of its level-1 forecast of the last h training points, from
  fits to the training series less those points (then refitted for the test);
- ``in-sample``: in-sample one-step MSE of the fits to the full training series,
  averaged over its windows (every member has the same windows on a series).
Same explosion guard as ``m4_stew.py``. Also WIND-SCUM (median of SCUM over the
windows on the long series, ``m4-window-scum``; whole-series SCUM elsewhere) and
aeon's whole-series SCUM. Scored with M4 OWA on all M4, the 5,070
long series and the paper's 761 long M4 series.

    python scripts/m4_stew_insample.py --out results/aeon-8585c7bf/m4-stew-insample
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
from m4_stew import cawpe, sane  # noqa: E402
from m4_window_score import M4_HOME, load_truth, read_wide  # noqa: E402

RES = Path(os.path.expandvars("$RESULTS"))
HOLDOUT = RES / "m4-holdout-8585c7bf"
WINDOWS = [RES / "m4-window-fitstats-8585c7bf", RES / "m4-window-stew-8585c7bf"]
POOL = ["AutoARIMA", "AutoCES", "AutoETS", "CES", "DOTM"]


def read_runs(path):
    """{(id, split): {window: (forecast, insample_mse)}}."""
    d = pd.read_csv(path, usecols=["id", "split", "window", "status", "pred", "insample_mse"])
    d = d[(d.status == "ok") & d.pred.notna()]
    out = {}
    for i, s, w, p, e in zip(d.id, d.split, d.window, d.pred, d.insample_mse):
        f = np.asarray(json.loads(p), float)
        if np.isfinite(f).all():
            out.setdefault((i, s), {})[int(w)] = (f, e)
    return out


def member(name):
    """{(id, split): (WIND forecast, mean in-sample MSE over the windows)}."""
    whole = read_runs(HOLDOUT / f"{name}.csv")
    win = next(read_runs(d / f"{name}.csv") for d in WINDOWS if (d / f"{name}.csv").exists())
    out = {}
    for k, v in whole.items():
        w = win.get(k) or v
        out[k] = (np.median(np.stack([f for f, _ in w.values()]), axis=0),
                  float(np.nanmean([e for _, e in w.values()])))
    return out, {k[0] for k in win}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train = {f: read_tsf_train(f) for f in FREQS}
    truth = load_truth({f: sorted(train[f]) for f in FREQS})
    mem, long_ids = {}, set()
    for n in POOL:
        mem[n], ids = member(n)
        long_ids |= ids
        print(n, len(mem[n]), flush=True)
    with np.load(RES / "m4long-series.npz") as d:
        m761 = set(d.files)
    preds = {"STEW holdout weights": {}, "STEW in-sample weights": {}, "Naive2": {}}
    fallback = []
    for i, t in truth.items():
        preds["Naive2"][i] = t["naive2"]
        hold, y = t["holdout"], train[t["freq"]][i]
        ok = [n for n in POOL if (i, "val") in mem[n] and (i, "test") in mem[n]
              and sane(mem[n][(i, "val")][0], y[:-hold.size]) and sane(mem[n][(i, "test")][0], y)]
        if not ok:   # every member fails the guard: Naive2 (counted below)
            preds["STEW holdout weights"][i] = preds["STEW in-sample weights"][i] = t["naive2"]
            fallback.append(i)
            continue
        F = np.stack([mem[n][(i, "test")][0] for n in ok])
        preds["STEW holdout weights"][i] = cawpe(F, np.array([np.mean((mem[n][(i, "val")][0] - hold) ** 2)
                                                             for n in ok]))
        ins = np.array([mem[n][(i, "test")][1] for n in ok])
        preds["STEW in-sample weights"][i] = (cawpe(F, ins) if np.isfinite(ins).all() and (ins > 0).all()
                                              else F.mean(axis=0))
    sw = read_runs(RES / "m4-window-scum-8585c7bf/SCUM.csv")
    sh = read_runs(HOLDOUT / "SCUM.csv")
    preds["SCUM (aeon, whole)"], preds["WIND-SCUM"] = {}, {}
    for i, t in truth.items():
        whole = sh[(i, "test")][0][0]
        preds["SCUM (aeon, whole)"][i] = whole
        w = sw.get((i, "test"))
        preds["WIND-SCUM"][i] = np.median(np.stack([f for f, _ in w.values()]), axis=0) if w else whole
    print(f"{len(fallback)} series with no member passing the guard (Naive2): {fallback[:10]}")
    for name, p in (("FFORMA (M4 entry 245)", M4_HOME / "official/submission-245.csv"),
                    ("SCUM (M4 entry 036)", M4_HOME / "official/submission-036.csv")):
        w = read_wide(p)
        preds[name] = {i: w.loc[i].to_numpy(float)[: t["test"].size] for i, t in truth.items()}
    rows = []
    for m, p in preds.items():
        for i, t in truth.items():
            e = np.abs(t["test"] - p[i])
            rows.append(dict(method=m, id=i, frequency=t["freq"], long=i in long_ids, m761=i in m761,
                             smape=np.mean(200 * e / (np.abs(t["test"]) + np.abs(p[i]))),
                             mase=e.mean() / t["scale"]))
    d = pd.DataFrame(rows)
    nv = d[d.method == "Naive2"].set_index("id")
    tabs, tests = {}, []
    for sub, col in (("all", None), ("long (>= 500)", "long"), ("761 (paper)", "m761")):
        dd = d if col is None else d[d[col]]
        out = {}
        for m, g in dd.groupby("method"):
            g = g.set_index("id")
            r = {}
            for f in FREQS + ["all"]:
                ix = g.index if f == "all" else g.index[g.frequency == f]
                if len(ix):
                    r[f] = 0.5 * (g.loc[ix].smape.mean() / nv.loc[ix].smape.mean()
                                  + g.loc[ix].mase.mean() / nv.loc[ix].mase.mean())
            out[m] = r
        tabs[sub] = pd.DataFrame(out).T.sort_values("all")
        f = dd[dd.method == "FFORMA (M4 entry 245)"].set_index("id")
        for m in ("STEW holdout weights", "STEW in-sample weights", "WIND-SCUM"):
            g = dd[dd.method == m].set_index("id").loc[f.index]
            for met in ("smape", "mase"):
                tests.append(dict(subset=sub, method=m, metric=met, better=int((g[met] < f[met]).sum()),
                                  worse=int((g[met] > f[met]).sum()), p=wilcoxon(g[met], f[met]).pvalue))
    pd.set_option("display.width", 200)
    for sub, t in tabs.items():
        t.round(4).to_csv(args.out / f"owa_{sub.split()[0]}.csv")
        print(f"\n{sub}\n{t.round(3).to_string()}")
    t = pd.DataFrame(tests)
    t.to_csv(args.out / "wilcoxon_vs_fforma.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
