"""Original FFORMA, step 2 (after fforma_orig_forecast.R): the training targets and forecasts for
fforma_train.R and fforma_score.py, in the layout of the FFORMA-over-SAIL run (fforma_prep.py).

From <dir>/forecasts/*.csv (the nine M4metalearning methods at origins 0..59) writes to <dir>:
- forecasts.csv: problem, origin, member, pred, actual, naive;
- errors.csv: each method's relative MAE (naive = last value) over validation origins 0..29 (a method with
  no forecast at some origin is scored on the rest; never fitted: 10 x the largest error);
- features_train.csv, features_test.csv, variants.json copied from the FFORMA-over-SAIL directory (the
  features depend only on the series, the training sets only on the dates).

    python scripts/fforma_orig_prep.py --benchmark lssh98 --dir $RESULTS/fforma-orig/lssh98 \\
        --sail-dir $RESULTS/fforma-sail/lssh98
"""
import os
import argparse, shutil
from pathlib import Path
import numpy as np, pandas as pd

R = Path(os.path.expandvars("$RESULTS"))
ap = argparse.ArgumentParser()
ap.add_argument("--benchmark", required=True)
ap.add_argument("--dir", type=Path, required=True)
ap.add_argument("--sail-dir", type=Path, required=True)
args = ap.parse_args()
S = dict(np.load(R / f"{args.benchmark}-series.npz"))
d = pd.concat(pd.read_csv(f) for f in sorted((args.dir / "forecasts").glob("*.csv")))
missing = sorted(set(S) - set(d.id))
assert not missing, f"{len(missing)} series not forecast yet, e.g. {missing[:3]}"
d = d.rename(columns={"id": "problem", "method": "member"})
n = d.problem.map({p: v.size for p, v in S.items()})
cut = n - 60 + d.origin
d["actual"] = [S[p][c] for p, c in zip(d.problem, cut)]
d["naive"] = [S[p][c - 1] for p, c in zip(d.problem, cut)]
d[["problem", "origin", "member", "pred", "actual", "naive"]].to_csv(args.dir / "forecasts.csv", index=False)
print("failed fits by method:", d[d.pred.isna()].groupby("member").size().to_dict())
print("seconds by method (mean per fit):", d.groupby("member").seconds.mean().round(2).to_dict())
val = d[d.origin < 30]
nmae = val.drop_duplicates(["problem", "origin"]).assign(e=lambda x: (x.naive - x.actual).abs()).groupby("problem").e.mean()
err = val.assign(e=(val.pred - val.actual).abs()).groupby(["problem", "member"]).e.mean().unstack()
err = err.div(nmae, axis=0)[nmae.reindex(err.index) > 0]
err = err.fillna(err.max(axis=1).max() * 10)
err.to_csv(args.dir / "errors.csv")
for f in ("features_train.csv", "features_test.csv", "variants.json"):
    shutil.copy(args.sail_dir / f, args.dir / f)
print(args.benchmark, len(S), "series,", len(err), "with a validation error")
