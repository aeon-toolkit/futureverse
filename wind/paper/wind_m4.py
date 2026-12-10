"""WIND on the standard M4 protocol: whole series vs the median over windows.

For each forecaster, the test-split forecasts of every window (``m4_window.py`` runs;
the whole training series is window 0) are combined by the median at each step. On the
5,070 series with at least 500 training points: OWA against the published Naive2 by
frequency, and per-series MASE better/worse with a Wilcoxon test (Holm over the
forecasters; per frequency Holm over the frequencies within a forecaster). For SCUM
also the OWA over all 100,000 series, with the remaining series' whole-series SCUM.

    python paper/wind_m4.py --out results/aeon-8585c7bf/wind
"""
from __future__ import annotations

import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "equivalence"), str(HERE)]
from m4_score import FREQS, M4_HOME, PERIOD, read_results, read_tsf_train, read_wide, scores  # noqa: E402
from wind_main import holm  # noqa: E402

R = Path(os.environ.get("RESULTS", "/local/ajb2u23/Results/Forecasting"))
RUNS = {"SCUM": R / "m4-window-scum-8585c7bf", "AutoETS": R / "m4-window-8585c7bf",
        "AutoARIMA": R / "m4-window-8585c7bf", "AutoCES": R / "m4-window-stew-8585c7bf",
        "DOTM": R / "m4-window-stew-8585c7bf", "Theta": R / "m4-window-stew-8585c7bf",
        "CES": R / "m4-window-stew-8585c7bf"}
# other aeon statistical forecasters with window runs on M4 (not in the main table)
OTHER = {"AutoTAR": R / "m4-window-stew-8585c7bf", "SETAR": R / "m4-window-stew-8585c7bf",
         "ARLongDiff": R / "m4-window-stew-8585c7bf",
         "ARIMA": R / "m4-window-8585c7bf", "ETS": R / "m4-window-8585c7bf"}


def truth():
    out, n2 = {}, read_wide(M4_HOME / "official/submission-Naive2.csv")
    for f in FREQS:
        test = read_wide(M4_HOME / "official" / f"{f.capitalize()}-test.csv")
        train, m, h = read_tsf_train(f), PERIOD[f], test.shape[1]
        for i in test.index:
            y = train[i]
            out[i] = dict(freq=f, test=test.loc[i].to_numpy(float), scale=np.mean(np.abs(y[m:] - y[:-m])),
                          naive2=n2.loc[i].to_numpy(float)[:h])
    return out


def score(pred, t):
    s, q = scores(np.asarray(pred, float)[None], t["test"][None], np.array([t["scale"]]))
    return s[0], q[0]


def owa(x: pd.DataFrame) -> float:
    return 0.5 * (x.smape.mean() / x.n_smape.mean() + x.mase.mean() / x.n_mase.mean())


def per_series(f: str, T: dict) -> pd.DataFrame:
    x = pd.read_csv({**RUNS, **OTHER}[f] / f"{f}.csv", usecols=["id", "split", "window", "status", "pred"])
    x = x[(x.split == "test") & (x.status == "ok")]
    rows = []
    for i, g in x.groupby("id"):
        if 0 not in set(g.window):
            continue
        F = {w: np.asarray(json.loads(p), float) for w, p in zip(g.window, g.pred)}
        t = T[i]
        ws, wm = score(F[0], t), score(np.median(np.stack(list(F.values())), axis=0), t)
        ns = score(t["naive2"], t)
        rows.append(dict(id=i, freq=t["freq"], whole_smape=ws[0], whole_mase=ws[1], wind_smape=wm[0], wind_mase=wm[1],
                         n_smape=ns[0], n_mase=ns[1]))
    return pd.DataFrame(rows)


def summarise(f: str, d: pd.DataFrame, group: str) -> dict:
    a = d.rename(columns={"whole_smape": "smape", "whole_mase": "mase"})
    b = d.rename(columns={"wind_smape": "smape", "wind_mase": "mase"})
    r = np.log((d.wind_mase + 1e-12) / (d.whole_mase + 1e-12))
    p = wilcoxon(r).pvalue if np.any(r != 0) else 1.0
    return dict(forecaster=f, group=group, series=len(d), whole_owa=owa(a), wind_owa=owa(b),
                better=int((r < 0).sum()), worse=int((r > 0).sum()), p=float(p))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--forecasters", nargs="+", default=list(RUNS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    T = truth()
    rows, grows = [], []
    for f in args.forecasters:
        if not ({**RUNS, **OTHER}[f] / f"{f}.csv").exists():
            print(f"{f}: no run yet")
            continue
        d = per_series(f, T)
        d.to_csv(args.out / f"m4_per_series_{f}.csv", index=False)
        rows.append(summarise(f, d, "all long"))
        g = [summarise(f, x, fr) for fr, x in d.groupby("freq") if len(x) >= 10]
        for row, pa in zip(g, holm([x["p"] for x in g])):
            row["p_holm"] = pa
        grows += g
        if f == "SCUM":   # all 100,000 M4 series: windowed SCUM on the long ones
            s = read_results(R / "aeon-8585c7bf/aeon/SCUM/M4_SCUM_Test.csv")
            allr = []
            for i, t in T.items():
                h = t["test"].size
                sm, ms = score(s.loc[i, [f"pred_{k}" for k in range(1, h + 1)]].to_numpy(float), t)
                ns = score(t["naive2"], t)
                allr.append(dict(id=i, smape=sm, mase=ms, n_smape=ns[0], n_mase=ns[1]))
            full = pd.DataFrame(allr).set_index("id")
            wind = full.copy()
            dd = d.set_index("id")
            wind.loc[dd.index, ["smape", "mase"]] = dd[["wind_smape", "wind_mase"]].to_numpy()
            chk = np.max(np.abs(full.loc[dd.index, "smape"] - dd.whole_smape))
            print(f"SCUM: all M4 OWA {owa(full):.4f} -> {owa(wind):.4f} (whole-window check {chk:.2g})")
    m = pd.DataFrame(rows)
    m["change_%"] = 100 * (m.wind_owa / m.whole_owa - 1)
    m["p_holm"] = holm(m.p)
    g = pd.DataFrame(grows)
    g["change_%"] = 100 * (g.wind_owa / g.whole_owa - 1)
    tag = "" if args.forecasters == list(RUNS) else "_" + "_".join(args.forecasters)
    m.to_csv(args.out / f"m4_main{tag}.csv", index=False)
    g.to_csv(args.out / f"m4_groups{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(m.round(4).to_string(index=False), "\n")
    print(g.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
