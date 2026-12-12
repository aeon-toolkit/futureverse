"""FFORMA over the SAIL members, step 3: combine the members' WIND forecasts at test origins 40..59 with the
FFORMA weights (weights renormalised over the members with a forecast) and score against WIND-SAIL
(stew_train.py per-problem results, column ``rel_mse_last50 a=4``) and the members' median. Relative MAE
(naive = last value), geometric mean; series with zero naive MAE dropped; Wilcoxon on log ratios.

    python scripts/fforma_score.py --dir <fforma dir> --sail <per_problem_windows.csv> --out <dir>
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--dir", type=Path, required=True)
ap.add_argument("--sail", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
F = pd.read_csv(args.dir / "forecasts.csv")
F = F[F.origin >= 40]
W = pd.read_csv(args.dir / "weights.csv")
members = [c for c in W.columns if c not in ("variant", "id", "n_train", "fallback")]
P = F.pivot_table(index=["problem", "origin"], columns="member", values="pred")[members]
T = F.drop_duplicates(["problem", "origin"]).set_index(["problem", "origin"])[["actual", "naive"]]
nmae = (T.naive - T.actual).abs().groupby(level=0).mean()
res = {}
for v, g in W.groupby("variant"):
    w = g.set_index("id")[members]
    ww = w.reindex(P.index.get_level_values(0)).to_numpy()
    f = P.to_numpy()
    ok = np.isfinite(f)
    ww = np.where(ok, ww, 0.0)
    pred = (np.nan_to_num(f) * ww).sum(1) / ww.sum(1)
    e = pd.Series(np.abs(pred - T.actual.reindex(P.index).to_numpy()), index=P.index).groupby(level=0).mean()
    res[f"FFORMA ({v})"] = e / nmae
e = (P.median(axis=1) - T.actual.reindex(P.index)).abs().groupby(level=0).mean()
res["median of the members"] = e / nmae
sail = pd.read_csv(args.sail, index_col=0)["rel_mse_last50 a=4"]
res["WIND-SAIL"] = sail
R = pd.DataFrame(res)
R = R[(nmae.reindex(R.index) > 0)].dropna()
gm = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
ref = R["WIND-SAIL"]
rows = []
for c in R:
    r = dict(method=c, n=len(R), score=gm(R[c]))
    if c != "WIND-SAIL":
        r.update(SAIL_better=int((ref < R[c]).sum()), worse=int((ref > R[c]).sum()), p=wilcoxon(np.log(ref / R[c])).pvalue)
    rows.append(r)
S = pd.DataFrame(rows).sort_values("score")
args.out.mkdir(parents=True, exist_ok=True)
S.round(4).to_csv(args.out / "summary.csv", index=False)
R.to_csv(args.out / "per_problem.csv")
fb = W.groupby("variant").fallback.sum().to_dict()
print("targets on equal weights (too few training series):", fb)
print(S.round(3).to_string(index=False))
