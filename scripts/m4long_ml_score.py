"""Score the ML regressors on differences (m4long_ml_diff.py) on the 761 long M4 series against SCUM and
WIND-SCUM: relative MAE (test MAE / naive MAE) over test origins 30..59 (written 0..29), geometric means by
frequency, Wilcoxon on log ratios against WIND-SCUM. Actual values are checked against the series file.

    python scripts/m4long_ml_score.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = Path(os.path.expandvars("$RESULTS"))
HERE = Path(__file__).parents[1]
S = dict(np.load(RES / "m4long-series.npz"))
ref = pd.read_csv(HERE / "results/aeon-8585c7bf/m4long-window/per_problem.csv")
ref = ref[ref.forecaster == "SCUM"].set_index("problem")
R = {"SCUM": ref["full"], "WIND-SCUM": ref["median"]}
for m in ["Ridge", "RF", "DrCIF"]:
    d = pd.read_csv(RES / f"m4long-ml-diff-8585c7bf/{m}.csv")
    assert not d.duplicated(["problem", "origin"]).any() and len(d) == 761 * 30
    assert np.isfinite(d.pred).all()
    cut = np.array([S[p].size - 60 + 30 + k for p, k in zip(d.problem, d.origin)])
    act = np.array([S[p][c] for p, c in zip(d.problem, cut)])
    nai = np.array([S[p][c - 1] for p, c in zip(d.problem, cut)])
    assert np.allclose(act, d.actual), "actual mismatch"
    d = d.assign(e=np.abs(d.pred - act), n=np.abs(nai - act))
    g = d.groupby("problem")
    R[m] = g.e.mean() / g.n.mean()
T = pd.DataFrame(R)
assert not T.isna().any().any() and (T > 0).all().all() and len(T) == 761
freq = T.index.str[0]


def gm(x):
    return float(np.exp(np.log(x).mean()))


out = {}
for c in T:
    out[c] = {**{f: gm(T[c][freq == f]) for f in "HDWM"}, "all": gm(T[c])}
    if c != "WIND-SCUM":
        x = np.log(T["WIND-SCUM"] / T[c])
        out[c].update(wind_better=int((x < 0).sum()), wind_worse=int((x > 0).sum()), p=wilcoxon(x).pvalue)
tab = pd.DataFrame(out).T
o = HERE / "results/aeon-8585c7bf/m4long-ml-diff"
o.mkdir(exist_ok=True)
tab.round(4).to_csv(o / "summary.csv")
T.to_csv(o / "per_problem.csv")
print(tab.round(3).to_string())
