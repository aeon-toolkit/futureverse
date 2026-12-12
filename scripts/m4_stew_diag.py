"""Why is STEW behind SCUM on M4? Combination rules over the same 8 members, whole series and
WIND level 1, M4 OWA (members missing on a series, or failing the m4_stew guard, are dropped;
single members missing on a series are scored as Naive2). Run from local/windows:

    python scripts/m4_stew_diag.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "scripts"); sys.path.insert(0, "equivalence")
import m4_stew as S
from m4_score import FREQS, read_tsf_train
from m4_window_score import M4_HOME, load_truth, read_wide

POOL = ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "CES", "DOTM", "Theta", "SETAR"]
SCUM4 = ["AutoETS", "AutoCES", "AutoARIMA", "DOTM"]
train = {f: read_tsf_train(f) for f in FREQS}
truth = load_truth({f: sorted(train[f]) for f in FREQS})
mem = {n: S.member_forecasts(n)[0] for n in POOL}
P = {}
def put(k, i, f): P.setdefault(k, {})[i] = f
for i, t in truth.items():
    hold, y = t["holdout"], train[t["freq"]][i]
    for j, lv in ((0, "whole"), (1, "WIND")):
        ok = [n for n in POOL if (i, "val") in mem[n] and (i, "test") in mem[n]
              and S.sane(mem[n][(i, "val")][j], y[:-hold.size]) and S.sane(mem[n][(i, "test")][j], y)]
        if not ok: continue
        F = np.stack([mem[n][(i, "test")][j] for n in ok])
        mse = np.array([np.mean((mem[n][(i, "val")][j] - hold) ** 2) for n in ok])
        for a in (0, 1, 2, 4):
            put(f"{lv}: CAWPE a={a}", i, S.cawpe(F, mse, a))
        put(f"{lv}: select", i, F[np.argmin(mse)])
        put(f"{lv}: median of pool", i, np.median(F, 0))
        o = np.argsort(mse); put(f"{lv}: median of best 3", i, np.median(F[o[:3]], 0))
        s4 = [k for k, n in enumerate(ok) if n in SCUM4]
        if s4: put(f"{lv}: median of SCUM's 4 (aeon)", i, np.median(F[s4], 0))
        for n in ("AutoETS", "AutoARIMA", "Theta"):
            if n in ok: put(f"{lv}: {n}", i, F[ok.index(n)])
    put("Naive2", i, t["naive2"])
for name, p in (("FFORMA (245)", M4_HOME / "official/submission-245.csv"), ("SCUM (036)", M4_HOME / "official/submission-036.csv")):
    w = read_wide(p); P[name] = {i: w.loc[i].to_numpy(float)[: t["test"].size] for i, t in truth.items()}
rows = []
for m, p in P.items():
    for i, t in truth.items():
        f = p.get(i, P["Naive2"][i])  # missing -> Naive2
        e = np.abs(t["test"] - f)
        rows.append((m, t["freq"], np.mean(200 * e / (np.abs(t["test"]) + np.abs(f))), e.mean() / t["scale"]))
d = pd.DataFrame(rows, columns=["m", "freq", "smape", "mase"])
nv = d[d.m == "Naive2"]
out = {}
for m, g in d.groupby("m"):
    r = {f: 0.5 * (g[g.freq == f].smape.mean() / nv[nv.freq == f].smape.mean() + g[g.freq == f].mase.mean() / nv[nv.freq == f].mase.mean()) for f in FREQS}
    r["all"] = 0.5 * (g.smape.mean() / nv.smape.mean() + g.mase.mean() / nv.mase.mean())
    r["n missing"] = len(truth) - len(P[m])
    out[m] = r
tab = pd.DataFrame(out).T.sort_values("all")
Path("results/aeon-8585c7bf/m4-stew-diag").mkdir(parents=True, exist_ok=True)
tab.round(4).to_csv("results/aeon-8585c7bf/m4-stew-diag/owa.csv")
print(tab.round(3).to_string())
