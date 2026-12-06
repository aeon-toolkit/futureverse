"""OWA of reference forecasters on the series of the M4 window experiment.

Scores whole-series M4 runs (horizon's ``m_comp_experiments.py`` output, e.g.
SCUM) on the same series and with the same sMAPE, MASE and Naive2 OWA as
``m4_window_score.py``, so they can sit beside the window results. The series
are those with a test forecast from the whole series in ``--window-results``.

    python scripts/m4_reference_score.py \\
        --window-results /local/ajb2u23/Results/Forecasting/m4-window-fitstats-8585c7bf/AutoARIMA.csv \\
        --runs SCUM=/local/ajb2u23/Results/Forecasting/aeon-8585c7bf/aeon/SCUM/M4_SCUM_Test.csv \\
        --out results/aeon-8585c7bf/m4-window-min300/reference_owa.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
sys.path.insert(0, str(Path(__file__).parent))
from m4_score import FREQS, read_results  # noqa: E402
from m4_window_score import load_truth, owa_table, smape_mase  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--window-results", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=path to an M4 test result file")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    w = pd.read_csv(args.window_results, usecols=["id", "frequency", "split", "window", "status"])
    w = w[(w.split == "test") & (w.window == 0) & (w.status == "ok")]
    ids_by_freq = {f: sorted(d.id) for f, d in w.groupby("frequency")}
    truth = load_truth(ids_by_freq)

    rows = []
    for spec in args.runs:
        name, path = spec.split("=", 1)
        res = read_results(Path(path))
        for i, t in truth.items():
            h = t["test"].size
            if i not in res.index or res.at[i, "status"] != "ok":
                raise SystemExit(f"{name}: no forecast for {i}")
            pred = res.loc[i, [f"pred_{k}" for k in range(1, h + 1)]].to_numpy(float)
            s, q = smape_mase(pred, t["test"], t["scale"])
            rows.append(dict(id=i, frequency=t["freq"], method=name, smape=s, mase=q))
    for i, t in truth.items():
        s, q = smape_mase(t["naive2"], t["test"], t["scale"])
        rows.append(dict(id=i, frequency=t["freq"], method="Naive2", smape=s, mase=q))
    per = pd.DataFrame(rows)
    table = owa_table(per, "frequency")
    table = table[[f for f in FREQS if f in table.columns] + ["all"]]
    counts = per[per.method == "Naive2"].groupby("frequency").size()
    print(f"{len(truth)} series:", dict(counts))
    print(table.round(3).to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.round(4).to_csv(args.out)


if __name__ == "__main__":
    main()
