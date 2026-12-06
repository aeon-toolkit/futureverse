"""Ensembles of the random forest strategies (no refitting), M4 and LSSH-99.

Combines the stored forecasts of the six forests (iterative, direct and
series-to-series, each on levels and on first differences) step by step:

- ``mean all 6`` / ``median all 6``: every forest;
- ``mean levels`` / ``mean diffs``: the three forests of one representation;
- ``mean iterative + s2s diff``: the best level forest with the best differenced one;
- ``mean 4 (no direct)``: iterative and series-to-series, levels and diffs (direct
  was only run on a sample of the monthly and daily series, so this is the
  largest ensemble available on all of M4);
- ``mean iterative + s2s diff + SCUM`` (M4 only): adding the statistical benchmark.

M4: OWA against Naive2 by frequency; the ensembles with direct are scored on the
series every forest has (monthly 2,000 and daily 500 sampled), the others on
both that subset and all series. LSSH-99: MAE relative to naive over the five
test blocks per series, geometric mean.

    python scripts/randf_ensemble.py --m4 /local/ajb2u23/Results/Forecasting/m4-randf-s2s-8585c7bf \\
        --lssh /local/ajb2u23/Results/Forecasting/lssh99-randf-s2s-8585c7bf \\
        --out results/aeon-8585c7bf/randf-ensemble
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
from m4_randf_s2s_score import errors, new, owa, stored  # noqa: E402
from m4_score import FREQS, read_tsf_train  # noqa: E402
from m4_window_score import load_truth  # noqa: E402
from series_source import sub_daily  # noqa: E402

FORESTS = ["iterative", "direct", "s2s", "iterative_diff", "direct_diff", "s2s_diff"]
ENSEMBLES = {
    "mean all 6": (np.mean, FORESTS),
    "median all 6": (np.median, FORESTS),
    "mean levels": (np.mean, ["iterative", "direct", "s2s"]),
    "mean diffs": (np.mean, ["iterative_diff", "direct_diff", "s2s_diff"]),
    "mean iterative + s2s diff": (np.mean, ["iterative", "s2s_diff"]),
    "mean 4 (no direct)": (np.mean, ["iterative", "s2s", "iterative_diff", "s2s_diff"]),
    "mean iterative + s2s diff + SCUM": (np.mean, ["iterative", "s2s_diff", "SCUM"]),
}
SINGLE = {"iterative": "RF iterative", "direct": "RF direct", "s2s": "RF series-to-series",
          "iterative_diff": "RF iterative (diff)", "direct_diff": "RF direct (diff)",
          "s2s_diff": "RF series-to-series (diff)"}


def combine(preds: dict, names: list[str], fn) -> dict:
    ids = set.intersection(*(set(preds[n]) for n in names))
    return {i: fn(np.stack([preds[n][i] for n in names]), axis=0) for i in ids}


def m4(runs: Path) -> pd.DataFrame:
    truth = load_truth({f: sorted(read_tsf_train(f)) for f in FREQS})
    preds = {"iterative": stored("RandF", truth), "SCUM": stored("SCUM", truth),
             "Naive2": {i: t["naive2"] for i, t in truth.items()}}
    for m in FORESTS[1:]:
        preds[m] = new(runs / f"{m}.csv")
    ens = {k: combine(preds, names, fn) for k, (fn, names) in ENSEMBLES.items()}
    tabs = {}
    # (a) the sampled subset every forest has; (b) all series, for ensembles without direct
    sub = {**{SINGLE.get(m, m): preds[m] for m in FORESTS + ["SCUM", "Naive2"]}, **ens}
    err = errors(sub, truth)
    tabs["subset"] = pd.DataFrame({f: owa(err, [f]) for f in FREQS}) .assign(all=owa(err, FREQS))
    full_keys = ["mean iterative + s2s diff", "mean 4 (no direct)", "mean iterative + s2s diff + SCUM"]
    allp = {SINGLE[m]: preds[m] for m in ["iterative", "s2s_diff"]} | {"SCUM": preds["SCUM"], "Naive2": preds["Naive2"]} \
        | {k: ens[k] for k in full_keys} | {"RF series-to-series": preds["s2s"],
                                            "RF iterative (diff)": preds["iterative_diff"]}
    err = errors(allp, truth)
    tabs["all series"] = pd.DataFrame({f: owa(err, [f]) for f in FREQS}).assign(all=owa(err, FREQS))
    return pd.concat(tabs, names=["scored on", "method"])


def lssh99(runs: Path) -> pd.DataFrame:
    preds, actual, naive = {}, {}, {}
    for m in FORESTS:
        d = pd.read_csv(runs / f"{m}.csv")
        d = d[d.status == "ok"]
        preds[m] = {(r.problem, r.block): np.array(json.loads(r.pred)) for r in d.itertuples()}
        for r in d.itertuples():
            actual[(r.problem, r.block)] = np.array(json.loads(r.actual))
            naive[(r.problem, r.block)] = r.naive
    allp = {SINGLE.get(m, m): preds[m] for m in FORESTS}
    allp |= {k: combine(preds, names, fn) for k, (fn, names) in ENSEMBLES.items() if "SCUM" not in names}
    probs = sorted({p for p, _ in actual})
    nv = pd.Series({p: np.mean(np.concatenate([np.abs(naive[k] - actual[k]) for k in actual if k[0] == p]))
                    for p in probs})
    rel = pd.DataFrame({m: pd.Series({p: np.mean(np.concatenate(
        [np.abs(v[k] - actual[k]) for k in v if k[0] == p])) for p in probs}) for m, v in allp.items()})
    rel = rel.div(nv.where(nv > 0), axis=0)
    sd = rel.index.map(sub_daily).to_numpy(bool)

    def g(x):
        x = x.dropna()
        return float(np.exp(np.log(x).mean()))
    return pd.DataFrame({m: dict(sub_daily=g(rel[m][sd]), daily_or_slower=g(rel[m][~sd]), all=g(rel[m]))
                         for m in rel}).T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--m4", type=Path, required=True)
    ap.add_argument("--lssh", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    t = lssh99(args.lssh)
    t.round(4).to_csv(args.out / "lssh99.csv")
    print("== LSSH-99 relative MAE\n", t.round(3).to_string())
    t = m4(args.m4)
    t.round(4).to_csv(args.out / "m4_owa.csv")
    print("\n== M4 OWA\n", t.round(3).to_string())


if __name__ == "__main__":
    main()
