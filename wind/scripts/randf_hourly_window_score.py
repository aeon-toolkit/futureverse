"""Hourly M4: random forests with a one-week window (168 lags) versus the default 100.

OWA vs Naive2 over the full 48-step horizon and by horizon thirds for each of the
six forests at both windows; per-series MASE paired tests (Wilcoxon).

    python scripts/randf_hourly_window_score.py --w168 /local/ajb2u23/Results/Forecasting/m4-randf-hourly-w168-8585c7bf \\
        --w100 /local/ajb2u23/Results/Forecasting/m4-randf-s2s-8585c7bf --out results/aeon-8585c7bf/randf-hourly-w168
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
from m4_randf_s2s_score import new, stored  # noqa: E402
from m4_score import read_tsf_train  # noqa: E402
from m4_window_score import load_truth  # noqa: E402

METHODS = ["iterative", "direct", "s2s", "iterative_diff", "direct_diff", "s2s_diff"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--w168", type=Path, required=True)
    ap.add_argument("--w100", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ids = sorted(read_tsf_train("hourly"))
    truth = load_truth({"hourly": ids})
    y = np.stack([truth[i]["test"] for i in ids])
    sc = np.array([truth[i]["scale"] for i in ids])[:, None]
    nv = np.stack([truth[i]["naive2"] for i in ids])

    def errs(p):
        q = np.stack([p[i] for i in ids])
        return np.abs(y - q) / sc, 200 * np.abs(y - q) / (np.abs(y) + np.abs(q))
    base = errs({i: nv[k] for k, i in enumerate(ids)})
    preds = {}
    for m in METHODS:
        preds[(m, 100)] = stored("RandF", truth) if m == "iterative" else new(args.w100 / f"{m}.csv")
        preds[(m, 168)] = new(args.w168 / f"{m}.csv")
    preds[("SCUM", 0)] = stored("SCUM", truth)

    def owa(e, sl=slice(None)):
        return 0.5 * (e[1][:, sl].mean() / base[1][:, sl].mean() + e[0][:, sl].mean() / base[0][:, sl].mean())
    rows = []
    E = {k: errs(v) for k, v in preds.items()}
    for m in METHODS:
        a, b = E[(m, 100)], E[(m, 168)]
        lr = np.log(b[0].mean(axis=1).clip(1e-12) / a[0].mean(axis=1).clip(1e-12))
        r = dict(method=m, owa_100=owa(a), owa_168=owa(b), better_168=int((lr < 0).sum()), worse_168=int((lr > 0).sum()),
                 mase_ratio=float(np.exp(lr.mean())), p_value=float(wilcoxon(lr).pvalue))
        for nm, sl in [("1-16", slice(0, 16)), ("17-32", slice(16, 32)), ("33-48", slice(32, 48))]:
            r[f"owa100 {nm}"], r[f"owa168 {nm}"] = owa(a, sl), owa(b, sl)
        rows.append(r)
    t = pd.DataFrame(rows).set_index("method")
    t.loc["SCUM (reference)", ["owa_100", "owa_168"]] = owa(E[("SCUM", 0)])
    for w in (100, 168):  # median of the six forests
        med = {i: np.median(np.stack([preds[(m, w)][i] for m in METHODS]), axis=0) for i in ids}
        t.loc["median of 6", f"owa_{w}"] = owa(errs(med))
    t.round(4).to_csv(args.out / "summary.csv")
    pd.set_option("display.width", 220)
    print(t[["owa_100", "owa_168", "better_168", "worse_168", "mase_ratio", "p_value"]].round(3).to_string())
    print()
    print(t[[c for c in t.columns if c.startswith("owa1")]].drop(index=["SCUM (reference)", "median of 6"]).round(3).to_string())


if __name__ == "__main__":
    main()
