"""Mean rank of each forecaster at every step of the M4 hourly horizon.

At each step k = 1..48, the forecasters (and Naive2) are ranked on each series
by absolute error at step k (ties averaged); the table holds the mean rank over
the 414 hourly series. Same runs as ``m4_league_horizon.py``; no refitting.

    python scripts/m4_rank_by_step.py \\
        --runs /local/ajb2u23/Results/Forecasting/aeon-8585c7bf/aeon \\
               /local/ajb2u23/Results/Forecasting/aeon-8585c7bf-dl/aeon \\
        --out results/aeon-8585c7bf/m4-league-horizon/hourly_rank_by_step.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
sys.path.insert(0, str(Path(__file__).parent))
from m4_score import read_results, read_tsf_train  # noqa: E402
from m4_window_score import load_truth  # noqa: E402

FREQ = "hourly"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    truth = load_truth({FREQ: sorted(read_tsf_train(FREQ))})
    ids = sorted(truth)
    y = np.stack([truth[i]["test"] for i in ids])
    h = y.shape[1]
    preds = {"Naive2": np.stack([truth[i]["naive2"] for i in ids])}
    for d in args.runs:
        for path in sorted(d.glob("*/M4_*_Test.csv")):
            res = read_results(path)
            res = res[res.frequency == FREQ]
            if not (res.status == "ok").all():
                print(f"{path.parent.name}: {(res.status != 'ok').sum()} series not ok, skipped")
                continue
            preds[path.parent.name] = res.loc[ids, [f"pred_{k}" for k in range(1, h + 1)]].to_numpy(float)
    names = list(preds)
    err = np.stack([np.abs(y - preds[m]) for m in names])  # method, series, step
    err = np.where(np.isfinite(err), err, np.inf)
    ranks = rankdata(err, axis=0).mean(axis=1)  # method, step
    out = pd.DataFrame(ranks.T, index=pd.RangeIndex(1, h + 1, name="step"), columns=names)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(args.out)
    print(f"{len(ids)} series, {len(names)} methods")
    print(out.iloc[[0, 5, 11, 23, 35, 47]].T.sort_values(48).round(2).to_string())


if __name__ == "__main__":
    main()
