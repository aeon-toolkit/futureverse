"""WIND-SCUM against the official SCUM M4 submission (entry 036, Petropoulos and Svetunkov) on the 761 long M4
series with the M4 horizons: relative MAE against the naive forecast over the whole horizon (as Table 1's
multi-step columns), per series, with aeon's pairwise scatter plot.

    python paper/m4_scum_official.py
"""
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "equivalence"), str(HERE)]
from m4_score import M4_HOME, read_wide  # noqa: E402
from make_wind_tables import naive_mase, RES  # noqa: E402
from wind_m4 import truth  # noqa: E402

PAPER = Path(os.environ.get("WIND_PAPER", Path.home() / "Papers" / "ijf-wind"))


def main():
    T, nm = truth(), naive_mase()
    ids = sorted(set(pd.read_csv(RES / "m4long-window/per_problem.csv").problem))
    off = read_wide(M4_HOME / "official/submission-036.csv")
    rel_off = {}
    for i in ids:
        t = T[i]; h = t["test"].size
        rel_off[i] = float(np.mean(np.abs(off.loc[i].to_numpy(float)[:h] - t["test"])) / t["scale"]) / nm[i]
    w = pd.read_csv(RES / "wind/m4_per_series_SCUM_761lssh.csv").set_index("id").loc[ids]
    d = pd.DataFrame({"SCUM (M4 submission)": pd.Series(rel_off),
                      "SCUM (ours, whole series)": w.whole_mase / w.index.map(nm),
                      "WIND-SCUM": w.wind_mase / w.index.map(nm)})
    d = d[(d > 0).all(axis=1) & np.isfinite(d).all(axis=1)]
    g = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
    print(len(d), "series"); print(d.apply(g).round(3).to_string())
    for a, b in [("WIND-SCUM", "SCUM (M4 submission)"), ("SCUM (ours, whole series)", "SCUM (M4 submission)")]:
        r = np.log(d[a] / d[b]); print(f"{a} vs {b}: better {(r < 0).sum()} worse {(r > 0).sum()} p={wilcoxon(r).pvalue:.2g}")
    d.to_csv(RES / "wind/m4_scum_official.csv")
    from aeon.visualisation import plot_pairwise_scatter
    lo = 0.8 * float(d.min().min())
    hi = 1.25 * float(d.max().max())
    for other, name in [("SCUM (ours, whole series)", "m4_scum_scatter_ours"), ("SCUM (M4 submission)", "m4_scum_scatter")]:
        fig, ax = plot_pairwise_scatter(d["WIND-SCUM"].to_numpy(), d[other].to_numpy(), "WIND-SCUM", other,
                                        metric="relative MAE", lower_better=True)
        # log scale (aeon's function has no option for it): most series lie below 1.5, a few reach 5
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        fig.savefig(PAPER / f"figures/{name}.pdf", bbox_inches="tight")
        fig.savefig(RES / f"wind/{name}.png", bbox_inches="tight", dpi=130)
        print("wrote", PAPER / f"figures/{name}.pdf")



if __name__ == "__main__":
    main()
