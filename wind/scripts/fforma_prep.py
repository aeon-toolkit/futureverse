"""FFORMA (Montero-Manso et al. 2020) over the SAIL members, step 1: inputs for R.

For a one-step benchmark (60 origins; 0..29 validation, 30..59 test) writes to <out>/:
- series_train.csv, series_test.csv: (id, period, values) of each series' history before validation
  origin 0 (n - 60 points) and before test origin 30 (n - 30), for the FFORMA features;
- errors.csv: per series and member, the relative MAE (naive = last value) of the member's WIND forecast
  over validation origins 0..29, the FFORMA training target (the member's "OWA" in the original);
- forecasts.csv: the members' WIND forecasts at every origin, with actual and naive, for scoring;
- variants.json: training sets. ``pooled``: every series of the benchmark (other series' validation
  errors may come from later calendar time). ``calendar``: for each target, the series of its own dataset
  (same end date, so their validation origins precede its test origins) plus series whose first test
  origin is earlier in calendar time than the target's, so that no training example postdates the target's
  test period; undated series use their own dataset only.
"""
import argparse, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
ap = argparse.ArgumentParser()
ap.add_argument("--benchmark", required=True)
ap.add_argument("--store", type=Path, required=True)
ap.add_argument("--pool", nargs="+", required=True)
ap.add_argument("--dates", type=Path, help="csv with problem, dataset, first_test")
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
os.environ["WINDOW_BENCHMARK"] = args.benchmark
from series_source import load, period_of  # noqa: E402

args.out.mkdir(parents=True, exist_ok=True)
F = []
for m in args.pool:
    d = pd.read_csv(args.store / f"{m}.csv", usecols=["problem", "origin", "window", "actual", "naive", "pred", "status"])
    d.loc[d.status != "ok", "pred"] = np.nan
    F.append(d.groupby(["problem", "origin"]).agg(pred=("pred", "median"), actual=("actual", "first"),
                                                  naive=("naive", "first")).assign(member=m))
F = pd.concat(F).reset_index()
F.to_csv(args.out / "forecasts.csv", index=False)
probs = sorted(F.problem.unique())
val = F[F.origin < 30]
nmae = val.drop_duplicates(["problem", "origin"]).assign(e=lambda x: (x.naive - x.actual).abs()).groupby("problem").e.mean()
err = val.assign(e=(val.pred - val.actual).abs()).groupby(["problem", "member"]).e.mean().unstack()[args.pool]
err = err.div(nmae, axis=0)
keep = [p for p in probs if nmae.get(p, 0) > 0]          # training examples need a validation error
err = err.loc[keep]
err = err.fillna(err.max(axis=1).max() * 10)          # a member with no forecast: a large error
err.to_csv(args.out / "errors.csv")
rows_tr, rows_te = [], []
for p in probs:
    y = load(p)
    rows_tr.append((p, period_of(p), " ".join(f"{v:.17g}" for v in y[: y.size - 60])))
    rows_te.append((p, period_of(p), " ".join(f"{v:.17g}" for v in y[: y.size - 30])))
pd.DataFrame(rows_tr, columns=["id", "period", "values"]).to_csv(args.out / "series_train.csv", index=False)
pd.DataFrame(rows_te, columns=["id", "period", "values"]).to_csv(args.out / "series_test.csv", index=False)
var = {"pooled": [{"train": keep, "test": probs}]}
if args.dates:
    dt = pd.read_csv(args.dates, parse_dates=["first_test"]).set_index("problem").reindex(probs)
    groups = {}
    for p in probs:
        ds, t = dt.loc[p, "dataset"], dt.loc[p, "first_test"]
        tr = [q for q in keep if dt.loc[q, "dataset"] == ds or
              (pd.notna(t) and pd.notna(dt.loc[q, "first_test"]) and dt.loc[q, "first_test"] < t)]
        groups.setdefault(tuple(tr), []).append(p)
    var["calendar"] = [{"train": list(k), "test": v} for k, v in groups.items()]
json.dump(var, open(args.out / "variants.json", "w"))
print(args.benchmark, len(probs), "series,", len(keep), "with a validation error;", {k: len(v) for k, v in var.items()}, "models;",
      "calendar training sizes:", sorted(len(g["train"]) for g in var.get("calendar", [])))
