"""Critical difference diagrams: the six WIND forecasters (SAIL's members) and SCUM fitted to the whole series,
one step ahead (test origins 30..59), LSSH-98 and long M4 (``paper/paper_collections.py``).

Per-series relative MAE as ``paper/wind_extra.py``; drawn with ``aeon.visualisation.plot_critical_difference``
(its defaults: Wilcoxon signed-rank cliques with Holm correction), alpha = 0.05, ``lower_better=True``, on log
relative MAE so that the Wilcoxon tests are on per-series log ratios, as everywhere else in the paper.

    python paper/cd_wind_scum.py --out results/aeon-8585c7bf/wind-extra
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from aeon.visualisation import plot_critical_difference  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wind_extra as W  # noqa: E402
from paper_collections import filt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for bm in ["lssh99", "m4long"]:
        cols = {f: W.relmae(W.combine(W.windows(bm, f), "median")) for f in W.SAIL}   # WIND versions, labelled plainly
        pp = pd.read_csv(W.RES / W.SCUM_DIR[bm] / "per_problem.csv")
        cols["SCUM"] = filt(pp[pp.forecaster == "SCUM"], bm).set_index("problem")["full"]
        d = pd.DataFrame(cols).dropna()
        d = d[(d > 0).all(axis=1)]
        # log relative MAE: the same ranks, and Wilcoxon tests on per-series log ratios as in the paper's tables
        # (on raw relative MAE the tests would weight series by their error level)
        fig, ax = plot_critical_difference(np.log(d.to_numpy()), list(d.columns), lower_better=True, alpha=0.05,
                                           width=3.5, textspace=1.0)   # narrow: readable side by side in the paper
        args.out.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out / f"cd_wind_scum_{bm}.pdf", bbox_inches="tight")
        fig.savefig(args.out / f"cd_wind_scum_{bm}.png", bbox_inches="tight", dpi=150)
        d.to_csv(args.out / f"cd_wind_scum_{bm}.csv")
        print(bm, len(d), "series; mean ranks:", d.rank(axis=1).mean().sort_values().round(2).to_dict())


if __name__ == "__main__":
    main()
