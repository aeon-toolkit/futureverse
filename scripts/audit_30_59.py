"""Audit of every forecaster we have, on every collection, at test origins 30..59.

Relative MAE (naive = last value) per series over the origins present, geometric mean over series
(series with zero naive MAE dropped), and a paired Wilcoxon on log ratios against WIND-SAIL-6 on the
series both have. Coverage columns flag incomplete runs (fewer series, or origins other than 30..59).

- classical forecasters (the window stores): WIND and whole-series, via stew_train.py on a one-member
  pool (cached under <out>/stew/<bm>/<member>_<level1>);
- foundation models and deep learners: <RESULTS>/<bm>-fm/*.csv and <RESULTS>/giftsub-deep/<model>_*.csv.

    python scripts/audit_30_59.py --out results/aeon-8585c7bf/stew-train/audit
"""
import os
import argparse, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = Path(os.path.expandvars("$RESULTS"))
HERE = Path(__file__).resolve().parent
COL1, COL4 = "rel_mse_last50 a=1", "rel_mse_last50 a=4"
BMS = ["lssh99", "m4long", "giftsub", "fevsub"]   # electricity daily dropped (development only)
FM_DIR = {"lssh99": "lssh99-fm", "m4long": "m4long-fm", "giftsub": "giftsub-fm", "fevsub": "fevsub-fm"}
DEEP_DIR = {"lssh99": "lssh98-deep", "giftsub": "giftsub-deep", "fevsub": "fevsub-deep"}   # deep_onestep.py
NAMES = {"chronos2": "Chronos-2", "chronos2-20261123": "Chronos-2", "moirai": "Moirai 2.0", "timesfm": "TimesFM-2.5",
         "timesfm3": "TimesFM-3", "timestral": "Timestral", "tirex": "TiRex (reserve)",
         "tirex-20261123": "TiRex (reserve)", "toto": "Toto-1.0", "toto2": "Toto-2.0",
         "dlinear-20261123": "DLinear", "nlinear-20261123": "NLinear", "nbeats-20261123": "N-BEATS",
         "nhits-20261123": "N-HiTS", "patchtst-20261123": "PatchTST", "NBEATS": "N-BEATS", "NHITS": "N-HiTS",
         "PatchTST": "PatchTST", "DLinear": "DLinear", "NLinear": "NLinear", "TiDE": "TiDE",
         "TimesNet": "TimesNet"}
SKIP_FM = {"chronos2-ft-pooled-20261123", "moirai-ctx4096"}
KIND = {**{v: "foundation" for v in ["Chronos-2", "Moirai 2.0", "TimesFM-2.5", "TimesFM-3", "Timestral",
                                     "TiRex (reserve)", "Toto-1.0", "Toto-2.0"]},
        **{v: "deep" for v in ["DLinear", "NLinear", "N-BEATS", "N-HiTS", "PatchTST", "TiDE", "TimesNet"]}}
PAPER_SCUM = {"lssh99": "lssh99-window-all", "m4long": "m4long-window"}
SAIL = ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "DOTM", "ARLongDiff"]   # SAIL-6

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--no-daily", action="store_true",
                help="drop the daily series (LSSH period 7; long M4 D*); tables get the suffix _nodaily")
args = ap.parse_args()


def stew(bm, pool, level1, out):
    f = out / "per_problem_windows_from30.csv"
    if level1 != "wind":
        f = out / f"per_problem_level1_{level1}_from30.csv"
    if not f.exists():
        cmd = [sys.executable, "-W", "ignore", str(HERE / "stew_train.py"), "--benchmark", bm, "--stats",
               "rel_mse_last50", "--warm", "0", "--level1", level1, "--out", str(out), "--pool", *pool]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print("no", level1, pool, bm, r.stderr.strip().splitlines()[-1][:120])
            return None
    return pd.read_csv(f, index_col=0)


def rel_mae(d):
    d = d[(d.origin >= 30) & (d.origin < 60)]
    g = d.assign(e=(d.pred - d.actual).abs(), n=(d.naive - d.actual).abs()).groupby("problem")
    s = g.e.mean() / g.n.mean()
    return s[np.isfinite(s) & (s > 0)], (int(d.origin.min()), int(d.origin.max())), g.size()


sys.path.insert(0, str(HERE))
import series_source  # noqa: E402


def is_daily(bm, p):
    if bm == "lssh99":
        return series_source.period_of(p) == 7
    return bm == "m4long" and p.startswith("D")


rows = []
for bm in BMS:
    sail = stew(bm, SAIL, "wind", args.out / "stew" / bm / "SAIL-6")[COL4]
    if args.no_daily:
        sail = sail[[not is_daily(bm, p) for p in sail.index]]
    n_all = len(sail)

    def add(name, kind, s, origins=(30, 59), complete=True):
        s = s.dropna()
        s = s[s.index.isin(sail.index)]
        common = s.index.intersection(sail.index)
        r = np.log(s[common] / sail[common])
        p = wilcoxon(r).pvalue if len(common) > 5 and (r != 0).any() else np.nan
        rows.append(dict(bm=bm, method=name, kind=kind, n=len(s), of=n_all,
                         origins=f"{origins[0]}-{origins[1]}", complete=complete and len(s) == n_all
                         and origins == (30, 59), score=np.exp(np.log(s).mean()),
                         sail_on_common=np.exp(np.log(sail[common]).mean()), SAIL_better=int((r > 0).sum()),
                         SAIL_worse=int((r < 0).sum()), p=p))

    add("WIND-SAIL-6", "SAIL", sail)
    s = stew(bm, SAIL, "whole", args.out / "stew" / bm / "SAIL-6_whole")
    if s is not None:
        add("SAIL-6 (whole series)", "SAIL", s[COL4])
    store = RES / f"{bm}-window-resid-8585c7bf"
    for f in sorted(store.glob("*.csv")):
        m = f.stem
        if "." in m or m in ("Naive", "TVP", "TVPDiff"):   # TVP dropped from the study
            continue
        for lvl in ("wind", "whole"):
            s = stew(bm, [m], lvl, args.out / "stew" / bm / f"{m}_{lvl}")
            if s is None:
                continue
            s = s[COL1]
            add(f"{'WIND' if lvl == 'wind' else 'whole'}-{m}", "classical" + (" (SAIL-6)" if m in SAIL else ""), s)
    if bm in PAPER_SCUM:   # SCUM is not in these window stores: the paper's runs (whole series and WIND)
        pp = pd.read_csv(HERE.parent / "results" / "aeon-8585c7bf" / PAPER_SCUM[bm] / "per_problem.csv")
        pp = pp[pp.forecaster == "SCUM"].set_index("problem").reindex(sail.index)
        add("WIND-SCUM", "classical", pp["median"])
        add("whole-SCUM", "classical", pp["full"])
    ext = {}
    if bm in FM_DIR:
        for f in sorted((RES / FM_DIR[bm]).glob("*.csv")):
            if f.stem in NAMES and f.stem not in SKIP_FM:
                ext[NAMES[f.stem]] = pd.read_csv(f)
    if bm in DEEP_DIR:   # <model>_<shard>.csv and <model>_o30_<shard>.csv (origins 30..39 added later)
        for m in ["NBEATS", "NHITS", "PatchTST", "DLinear", "TiDE", "TimesNet"]:
            fs = sorted((RES / DEEP_DIR[bm]).glob(f"{m}_*.csv"))
            if fs:
                ext[NAMES[m]] = pd.concat(pd.read_csv(f) for f in fs)
    for name, d in ext.items():
        s, o, cnt = rel_mae(d)
        full = (cnt == 30).reindex(s.index, fill_value=False)
        add(name, KIND[name], s, o, bool(full.all()))

t = pd.DataFrame(rows)
t["kind_order"] = t.kind.map(lambda k: {"SAIL": 0, "foundation": 2, "deep": 3}.get(k, 1))
t = t.sort_values(["bm", "score"])
args.out.mkdir(parents=True, exist_ok=True)
t.drop(columns="kind_order").to_csv(args.out / f"audit_origins30-59{'_nodaily' if args.no_daily else ''}.csv", index=False, float_format="%.4g")
w = t.pivot_table(index=["kind_order", "kind", "method"], columns="bm", values="score").round(3)
w = w[[b for b in BMS if b in w.columns]]
w.to_csv(args.out / f"audit_wide{'_nodaily' if args.no_daily else ''}.csv")
pd.set_option("display.width", 250, "display.max_rows", 500)
print(w.droplevel(0).to_string())
inc = t[~t.complete]
print("\nincomplete:\n", inc[["bm", "method", "n", "of", "origins"]].to_string(index=False))
