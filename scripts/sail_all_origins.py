"""WIND-SAIL-6 and SAIL-6 on the whole series (rel_mse_last50, a = 4) one-step forecasts at all 60 origins,
validation (0..29) as well as test (30..59), computed as stew_train.py does (the weights at each origin use only
that origin's in-sample statistics, so no rolling state is needed). Test forecasts agree exactly with
stew_train.py --save-forecasts. Used by paper/wind_when.py for the validation-selection rule.

    python scripts/sail_all_origins.py lssh99   # writes $RESULTS/cd-forecasts/lssh99/sail_all_origins.csv
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

bm = sys.argv[1]
os.environ["WINDOW_BENCHMARK"] = bm
sys.path.insert(0, str(Path(__file__).parent))
from stew_train import RES, STORE, fill, fit_stats, weighted  # noqa: E402

warnings.simplefilter("ignore")
POOL = ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "DOTM", "ARLongDiff"]
K, A = "rel_mse_last50", 4
store, out = STORE[bm], []
for lvl in ["wind", "whole"]:
    P, S = [], []
    for m in POOL:
        d = pd.read_csv(store / f"{m}.csv",
                        usecols=["problem", "origin", "window", "actual", "naive", "pred", "status"])
        d.loc[d.status != "ok", "pred"] = np.nan
        s = fit_stats(store, m, [K])
        if lvl == "whole":
            d, s = d[d.window == 0], s[s.window == 0]
        P.append(d.assign(member=m))
        S.append(s.assign(member=m))
    d, s = pd.concat(P), pd.concat(S)
    F_all = d.groupby(["problem", "member", "origin"]).pred.median()
    S_all = s.groupby(["problem", "member", "origin"])[K].mean()
    truth = d.drop_duplicates(["problem", "origin"]).set_index(["problem", "origin"])
    idx = pd.MultiIndex.from_product([POOL, range(60)])
    for prob in sorted(d.problem.unique()):
        t = truth.loc[prob].reindex(range(60))
        F = F_all.loc[prob].reindex(idx).to_numpy().reshape(len(POOL), 60)
        Sv = S_all.loc[prob].reindex(idx).to_numpy().reshape(len(POOL), 60)
        for o in range(60):
            f = weighted(F[:, o], (1 / (fill(Sv[:, o]) + 1e-12)) ** A)
            out.append((prob, o, lvl, f, t.actual.iloc[o], t.naive.iloc[o]))
dest = RES / "cd-forecasts" / bm
dest.mkdir(parents=True, exist_ok=True)
pd.DataFrame(out, columns=["problem", "origin", "level1", "pred", "actual", "naive"]).to_csv(
    dest / "sail_all_origins.csv", index=False)
print(bm, len(out), "forecasts ->", dest / "sail_all_origins.csv")
