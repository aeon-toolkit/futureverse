"""Section 6 tables (writes ~/Papers/ijf-wind/tables/sail_components.tex and sail_deep.tex), one step ahead,
test origins 30..59, relative MAE per series (MAE / naive MAE), geometric mean over series; Wilcoxon signed-rank on
per-series log ratios against WIND-SAIL, Holm over the rows within each collection.

- ``sail_components.tex``: WIND-SAIL against each of its six WIND members and the statistical baselines fitted to
  the whole series: SCUM, TBATS (statsforecast AutoTBATS), MSTL-ETS, DHR, Prophet and AutoMFLES (stats_baselines.py), on LSSH-98, M4 (paper_collections),
  GIFT-Eval and fev-bench (single-member stew_train.py runs cached by scripts/audit_30_59.py).
- ``sail_fm.tex``: WIND-SAIL against zero-shot foundation models (fm_extra.py / fm_m4long.py; <bm>-fm), published
  models only. Toto-1.0 on M4 only once its rerun without the padding bug is done.
- ``sail_deep.tex``: WIND-SAIL against the deep learners run per series, each trained once at origin 30 and
  forecasting origins 30..59 from the updated input window (deep_onestep.py --fit-once). A cell is a dash where the model has not been run on all 30 test
  origins of every series of the collection.

    python paper/sail_section_tables.py
"""
from __future__ import annotations

import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paper_collections import filt  # noqa: E402

RES = HERE.parent / "results" / "aeon-8585c7bf"
RAW = Path(os.environ.get("RESULTS", "/local/ajb2u23/Results/Forecasting"))
OUT = Path(os.environ.get("WIND_PAPER", Path.home() / "Papers" / "ijf-wind")) / "tables"
BMS = [("lssh99", "LSSH-98"), ("m4long", "Long M4"), ("giftsub", "GIFT-Eval"), ("fevsub", "fev-bench")]
SAIL = ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "DOTM", "ARLongDiff"]
BASELINES = ["MSTL-ETS", "DHR", "Prophet", "AutoMFLES"]   # stats_baselines.py; DHR tabled, the others mentioned in the text only
ST = RES / "stew-train" / "audit" / "stew"
DEEP = {  # label -> {bm: csv globs}: trained once per series at origin 30 (deep_onestep.py --fit-once)
    "N-BEATS": {"lssh99": ["lssh98-deep/NBEATS_fit1_*.csv"], "m4long": ["m4long-deep/NBEATS_fit1_*.csv"],
               "giftsub": ["giftsub-deep/NBEATS_fit1_*.csv"], "fevsub": ["fevsub-deep/NBEATS_fit1_*.csv"]},
    "N-HiTS": {"lssh99": ["lssh98-deep/NHITS_fit1_*.csv"], "m4long": ["m4long-deep/NHITS_fit1_*.csv"],
              "giftsub": ["giftsub-deep/NHITS_fit1_*.csv"], "fevsub": ["fevsub-deep/NHITS_fit1_*.csv"]},
    "PatchTST": {"lssh99": ["lssh98-deep/PatchTST_fit1_*.csv"], "m4long": ["m4long-deep/PatchTST_fit1_*.csv"],
                "giftsub": ["giftsub-deep/PatchTST_fit1_*.csv"], "fevsub": ["fevsub-deep/PatchTST_fit1_*.csv"]},
    "DLinear": {"lssh99": ["lssh98-deep/DLinear_fit1_*.csv"], "m4long": ["m4long-deep/DLinear_fit1_*.csv"],
               "giftsub": ["giftsub-deep/DLinear_fit1_*.csv"], "fevsub": ["fevsub-deep/DLinear_fit1_*.csv"]},
    "TiDE": {"lssh99": ["lssh98-deep/TiDE_fit1_*.csv"], "m4long": ["m4long-deep/TiDE_fit1_*.csv"],
            "giftsub": ["giftsub-deep/TiDE_fit1_*.csv"], "fevsub": ["fevsub-deep/TiDE_fit1_*.csv"]},
    "TimesNet": {"lssh99": ["lssh98-deep/TimesNet_fit1_*.csv"], "m4long": ["m4long-deep/TimesNet_fit1_*.csv"],
                "giftsub": ["giftsub-deep/TimesNet_fit1_*.csv"], "fevsub": ["fevsub-deep/TimesNet_fit1_*.csv"]},
}

# DEEP_INPUT=long: the reruns with the longer input (deep_onestep.py --long-input, *_fit1L_*), for comparison
if os.environ.get("DEEP_INPUT") == "long":
    DEEP = {k: {b: [g.replace("_fit1_", "_fit1L_") for g in gs] for b, gs in v.items()} for k, v in DEEP.items()}

FM = {  # label -> {bm: csv globs}; published models first
    "Chronos-2": {"lssh99": ["lssh99-fm/chronos2-20261123.csv"], "m4long": ["m4long-fm/chronos2.csv"],
                  "giftsub": ["giftsub-fm/chronos2.csv"], "fevsub": ["fevsub-fm/chronos2.csv"]},
    "Moirai 2.0": {b: [f"{'lssh99' if b == 'lssh99' else b}-fm/moirai.csv"] for b in ["lssh99", "m4long", "giftsub", "fevsub"]},
    "TimesFM-2.5": {b: [f"{b}-fm/timesfm.csv"] for b in ["lssh99", "m4long", "giftsub", "fevsub"]},
    "Toto-1.0": {b: [f"{b}-fm/toto.csv"] for b in ["lssh99", "m4long", "giftsub", "fevsub"]},
    "TiRex": {"lssh99": ["lssh99-fm/tirex-20261123.csv"], "m4long": ["m4long-fm/tirex.csv"],
              "giftsub": ["giftsub-fm/tirex.csv"], "fevsub": ["fevsub-fm/tirex.csv"]},
}
PREPRINTS = []   # recent preprints (TimesFM-3, Toto-2.0, Timestral) left out of the paper


def gm(x):
    return float(np.exp(np.log(np.asarray(x, float)).mean()))


def sail(bm):
    s = pd.read_csv(ST / bm / "SAIL-6" / "per_problem_windows_from30.csv", index_col=0)["rel_mse_last50 a=4"].dropna()
    return filt(s, bm, col=None)


def baseline(bm, f):
    """SCUM or TBATS fitted to the whole series (None where the whole-series fit is not complete)."""
    if f == "SCUM" and bm in ("lssh99", "m4long"):   # the WIND paper's SCUM runs
        d = "lssh99-window-all" if bm == "lssh99" else "m4long-window"
        pp = pd.read_csv(RES / d / "per_problem.csv")
        return filt(pp[pp.forecaster == "SCUM"].set_index("problem")["full"].dropna(), bm, col=None)
    if f in BASELINES:   # scripts/stats_baselines.py
        p = RAW / f"{bm}-baselines-8585c7bf" / f"{f}.csv"
        if not p.exists():
            return None
        d = pd.read_csv(p)
        d = filt(d[(d.status == "ok") & (d.origin >= 30) & (d.origin < 60)], bm)
    else:
        p = RAW / f"{bm}-window-resid-8585c7bf" / f"{f}.csv"
        if not p.exists():
            return None
        d = pd.read_csv(p, usecols=["problem", "origin", "window", "pred", "actual", "naive"])
        d = filt(d[(d.window == 0) & (d.origin >= 30) & (d.origin < 60)], bm)
    if d.empty or (d.groupby("problem").size() < 30).any():
        return None
    g = d.assign(e=(d.pred - d.actual).abs(), n=(d.naive - d.actual).abs()).groupby("problem")
    s = g.e.sum() / g.n.sum()
    return s[np.isfinite(s) & (s > 0)]


def member(bm, f):
    return pd.read_csv(ST / bm / f"{f}_wind" / "per_problem_windows_from30.csv", index_col=0)["rel_mse_last50 a=1"].dropna()


def deep(bm, globs, n_series):
    fs = [f for g in globs for f in sorted(RAW.glob(g))]
    if not fs:
        return None
    d = pd.concat(pd.read_csv(f) for f in fs).drop_duplicates(["problem", "origin"])
    d = d[(d.origin >= 30) & (d.origin < 60)]
    cnt = d.groupby("problem").size()
    if len(cnt) < n_series or (cnt < 30).any():
        return None   # not complete on the test origins
    g = d.assign(e=(d.pred - d.actual).abs(), n=(d.naive - d.actual).abs()).groupby("problem")
    s = g.e.sum() / g.n.sum()
    return filt(s[np.isfinite(s) & (s > 0)], bm, col=None)


def table(rows_fn, name, labels, block=None):
    cells = {k: [] for k in labels + ["WIND-SAIL"]}
    for bm, _ in BMS:
        ref = sail(bm)
        cells["WIND-SAIL"] += [f"{gm(ref):.3f}", "--"]
        res = {}
        for lab in labels:
            s = rows_fn(bm, lab, len(ref))
            if s is None:
                continue
            c = ref.index.intersection(s.index)
            r = np.log(ref[c] / s[c])
            res[lab] = (gm(s[c]), int((r < 0).sum()), int((r > 0).sum()), wilcoxon(r).pvalue)
        ph = dict(zip(res, multipletests([v[3] for v in res.values()], method="holm")[1])) if res else {}
        for lab in labels:
            if lab not in res:
                cells[lab] += ["--", "--"]
                continue
            sc, b, w, _ = res[lab]
            cells[lab] += [f"{sc:.3f}" + ("$^*$" if ph[lab] < 0.05 else ""), f"{b}/{w}"]
            print(name, bm, lab, round(sc, 3), b, w, f"{ph[lab]:.2g}")
    head = " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{t}}}" for _, t in BMS) + r" \\"
    body = ("\\begin{tabular}{l" + "cc" * len(BMS) + "}\n\\toprule\n" + head + "\n"
            + "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(BMS))) + "\n"
            + "Forecaster" + r" & rel.\ MAE & b/w" * len(BMS) + r" \\" + "\n\\midrule\n"
            + "\n".join((rf"\midrule \multicolumn{{{1 + 2 * len(BMS)}}}{{l}}{{\emph{{{block[1]}}}}} \\" + "\n"
                          if block and k == block[0] else "") + ("\\midrule\n" if block and k == "WIND-SAIL" else "")
                         + f"{k} & " + " & ".join(v) + r" \\"
                         for k, v in cells.items())
            + "\n\\bottomrule\n\\end{tabular}\n")
    (OUT / name).write_text("% generated by paper/sail_section_tables.py; do not edit\n" + body)


if __name__ == "__main__":
    table(lambda bm, f, n: member(bm, f) if f in SAIL else baseline(bm, f), "sail_components.tex",
          SAIL + ["SCUM", "TBATS", "DHR"], block=("SCUM", "Statistical baselines"))
    table(lambda bm, m, n: deep(bm, DEEP[m][bm], n), "sail_deep.tex", list(DEEP))
    table(lambda bm, m, n: deep(bm, FM[m][bm], n), "sail_fm.tex", list(FM))
