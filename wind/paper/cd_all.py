"""Critical difference diagrams over all 701 series of the four collections (LSSH-98, long M4, GIFT-Eval,
fev-bench), one step ahead, test origins 30..59: WIND-SAIL, SAIL without WIND, WIND-ARLongDiff, SCUM (whole
series), the two best deep learners and the two best foundation models (TiRex, TimesFM-2.5).

Two error measures per series: relative MAE (MAE / naive MAE, as in the tables) and relative RMSE
(RMSE / naive RMSE). The two deep learners are the ones with the lowest geometric mean relative MAE over the
701 series (from the trained-once runs; DEEP_INPUT=long uses the longer-input reruns, see
sail_section_tables.py). Drawn with aeon's ``plot_critical_difference`` (Wilcoxon signed-rank cliques, Holm,
alpha 0.05) on log errors, as cd_wind_scum.py.

Forecasts: SAIL variants and WIND-ARLongDiff from stew_train.py --save-forecasts (scripts/run_cd_forecasts.sh,
$RESULTS/cd-forecasts); SCUM from the whole-series (window 0) runs; deep and foundation models as
sail_section_tables.py.

    python paper/cd_all.py      # writes $WIND_PAPER/figures/cd_all_{mae,rmse}.pdf
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from aeon.visualisation import plot_critical_difference  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sail_section_tables as T  # noqa: E402
from paper_collections import filt  # noqa: E402

RAW = T.RAW
FIG = Path(os.environ.get("WIND_PAPER", Path.home() / "Papers" / "ijf-wind")) / "figures"
BMS = [b for b, _ in T.BMS]
SCUM = {"lssh99": "lssh99-window-fitstats-8585c7bf", "m4long": "m4long-window-8585c7bf",
        "giftsub": "giftsub-window-resid-8585c7bf", "fevsub": "fevsub-window-resid-8585c7bf"}
STEW = {"WIND-SAIL": ("SAIL-6", "forecasts_windows_from30.csv"),
        "SAIL (whole series)": ("SAIL-6_whole", "forecasts_level1_whole_from30.csv"),
        "WIND-ARLongDiff": ("ARLongDiff_wind", "forecasts_windows_from30.csv")}
FMS = ["TiRex", "TimesFM-2.5"]


def frame(d, bm):
    d = d[(d.origin >= 30) & (d.origin < 60)]
    return filt(d[["problem", "origin", "pred", "actual", "naive"]].dropna(), bm)


def load(bm, name):
    if name in STEW:
        run, f = STEW[name]
        p = RAW / "cd-forecasts" / bm / run / f
        return frame(pd.read_csv(p), bm) if p.exists() else None
    if name == "SCUM":
        d = pd.read_csv(RAW / SCUM[bm] / "SCUM.csv", usecols=["problem", "origin", "window", "pred", "actual",
                                                              "naive", "status"])
        return frame(d[(d.window == 0) & (d.status == "ok")], bm)
    globs = (T.DEEP.get(name) or T.FM[name])[bm]
    fs = [f for g in globs for f in sorted(RAW.glob(g))]
    if not fs:
        return None
    return frame(pd.concat(pd.read_csv(f) for f in fs).drop_duplicates(["problem", "origin"]), bm)


def scores(d):
    """Per series (complete on the 30 test origins): relative MAE and relative RMSE against naive."""
    e, n = d.pred - d.actual, d.naive - d.actual
    g = d.assign(ae=e.abs(), an=n.abs(), se=e ** 2, sn=n ** 2).groupby("problem")
    cnt = g.size()
    mae = g.ae.sum() / g.an.sum()
    rmse = np.sqrt(g.se.sum() / g.sn.sum())
    ok = (cnt == 30) & np.isfinite(mae) & (mae > 0) & np.isfinite(rmse) & (rmse > 0)
    return mae[ok], rmse[ok]


def collect(names):
    mae, rmse = {}, {}
    for bm in BMS:
        for name in names:
            d = load(bm, name)
            if d is None:
                print("missing", bm, name)
                continue
            a, r = scores(d)
            mae.setdefault(name, []).append(a.rename(lambda p: f"{bm}/{p}"))
            rmse.setdefault(name, []).append(r.rename(lambda p: f"{bm}/{p}"))
    return ({k: pd.concat(v) for k, v in mae.items()}, {k: pd.concat(v) for k, v in rmse.items()})


def gm(x):
    return float(np.exp(np.log(x).mean()))


LABEL = {"SAIL (whole series)": "SAIL"}   # "(whole series)" squashed the diagrams


def main():
    dm, _ = collect(list(T.DEEP))
    dd = pd.DataFrame(dm).dropna()
    best = sorted(dd, key=lambda k: gm(dd[k]))[:2]
    print("deep learners over", len(dd), "series:", {k: round(gm(dd[k]), 3) for k in sorted(dd, key=lambda k: gm(dd[k]))})
    names = list(STEW)[:1] + ["SAIL (whole series)", "WIND-ARLongDiff", "SCUM"] + best + FMS
    mae, rmse = collect(names)
    FIG.mkdir(parents=True, exist_ok=True)
    for tag, cols in (("mae", mae), ("rmse", rmse)):
        d = pd.DataFrame(cols)[names].dropna()
        print(tag, len(d), "series", d.index.str.split("/").str[0].value_counts().to_dict())
        print("  geometric mean:", {k: round(gm(d[k]), 3) for k in names})
        print("  mean rank:", d.rank(axis=1).mean().sort_values().round(2).to_dict())
        labels = [LABEL.get(c, c) for c in d.columns]   # shorter plot labels; the CSV keeps the full names
        fig, ax = plot_critical_difference(np.log(d.to_numpy()), labels, lower_better=True, alpha=0.05,
                                           width=6, textspace=1.6)
        fig.savefig(FIG / f"cd_all_{tag}.pdf", bbox_inches="tight")
        d.to_csv(HERE.parent / "results" / "aeon-8585c7bf" / f"cd_all_{tag}.csv")


if __name__ == "__main__":
    main()
