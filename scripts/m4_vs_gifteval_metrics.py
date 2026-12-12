"""Score the same M4 forecasts with the M4 metric and with GIFT-Eval-style metrics.

M4 (official): OWA = mean of sMAPE / sMAPE(Naive2) and MASE / MASE(Naive2), each
averaged over all 100,000 series (frequencies pooled).

GIFT-Eval style, treating each M4 frequency as one configuration (GIFT-Eval runs
M4 with one window and M4's horizons):
- MASE[0.5]: mean per-series MASE (mean |error| / mean |y_t - y_{t-m}| in sample),
  with m from GluonTS ``get_seasonality`` (yearly 1, quarterly 4, monthly 12,
  weekly 1, daily 1, hourly 24, the same as M4's MASE periods);
- CRPS: for point forecasts GluonTS's mean weighted quantile loss over quantiles
  0.1..0.9 equals ND = sum |error| / sum |y| (pooled over series and steps);
- each normalised by Seasonal Naive (period m; naive where m = 1) within the
  configuration, then the geometric mean over the six configurations (as the
  GIFT-Eval paper aggregates); also the mean rank over configurations.

Methods: SCUM (aeon run), SCUM's official M4 entry (036), FFORMA's official entry
(245), the best single random forest on all of M4 (series-to-series on
differences) and iterative on levels, plus Naive2 and Seasonal Naive.

    python scripts/m4_vs_gifteval_metrics.py --out results/aeon-8585c7bf/m4-vs-gifteval
"""
from __future__ import annotations

import os
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
from m4_randf_s2s_score import new, stored  # noqa: E402
from m4_score import FREQS, M4_HOME, read_tsf_train  # noqa: E402
from m4_window_score import load_truth  # noqa: E402

SEASON = {"yearly": 1, "quarterly": 4, "monthly": 12, "weekly": 1, "daily": 1, "hourly": 24}
RUNS = Path(os.path.expandvars("$RESULTS/m4-randf-s2s-8585c7bf"))


def wide(path: Path, truth) -> dict:
    d = pd.read_csv(path, index_col=0)
    return {i: d.loc[i].to_numpy(float)[: t["test"].size] for i, t in truth.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train = {f: read_tsf_train(f) for f in FREQS}
    truth = load_truth({f: sorted(train[f]) for f in FREQS})
    off = M4_HOME / "official"
    preds = {
        "SCUM (aeon)": stored("SCUM", truth),
        "SCUM (M4 entry 036)": wide(off / "submission-036.csv", truth),
        "FFORMA (M4 entry 245)": wide(off / "submission-245.csv", truth),
        "RF series-to-series (diff)": new(RUNS / "s2s_diff.csv"),
        "RF iterative (levels)": stored("RandF", truth),
        "Naive2": {i: t["naive2"] for i, t in truth.items()},
    }
    snaive = {}
    for i, t in truth.items():
        y, m, h = train[t["freq"]][i], SEASON[t["freq"]], t["test"].size
        m = m if y.size > m else 1
        snaive[i] = np.resize(y[-m:], h) if m > 1 else np.repeat(y[-1], h)
    preds["Seasonal Naive"] = snaive

    rows = []
    for name, p in preds.items():
        for f in FREQS:
            ids = [i for i, t in truth.items() if t["freq"] == f]
            m = SEASON[f]
            ae, sm, ms, ylab = [], [], [], []
            for i in ids:
                t, y = truth[i], train[f][i]
                e = np.abs(t["test"] - p[i])
                mm = m if y.size > m else 1
                gl_scale = np.mean(np.abs(y[mm:] - y[:-mm]))  # GluonTS seasonal error
                ms.append(e.mean() / gl_scale)
                sm.append(np.mean(200 * e / (np.abs(t["test"]) + np.abs(p[i]))))
                ae.append(e.sum())
                ylab.append(np.abs(t["test"]).sum())
            rows.append(dict(method=name, freq=f, n=len(ids), mase=np.mean(ms), smape=np.mean(sm),
                             nd=np.sum(ae) / np.sum(ylab), mase_series=ms, smape_series=sm))
    d = pd.DataFrame(rows)

    # M4 OWA: pooled over all series
    pooled = d.groupby("method").apply(lambda g: pd.Series(dict(
        smape=np.mean(np.concatenate(g.smape_series.to_list())),
        mase=np.mean(np.concatenate(g.mase_series.to_list())))))
    owa = 0.5 * (pooled.smape / pooled.smape["Naive2"] + pooled.mase / pooled.mase["Naive2"])

    # GIFT-Eval style: per configuration normalised by Seasonal Naive, geometric mean
    piv_m = d.pivot(index="method", columns="freq", values="mase")[FREQS]
    piv_n = d.pivot(index="method", columns="freq", values="nd")[FREQS]
    rel_m = piv_m.div(piv_m.loc["Seasonal Naive"], axis=1)
    rel_n = piv_n.div(piv_n.loc["Seasonal Naive"], axis=1)
    gm = lambda r: float(np.exp(np.log(r).mean()))  # noqa: E731
    cand = [m for m in preds if m not in ("Naive2", "Seasonal Naive")]
    out = pd.DataFrame({
        "M4 OWA": owa,
        "GIFT MASE (gmean vs SNaive)": rel_m.apply(gm, axis=1),
        "GIFT CRPS≈ND (gmean vs SNaive)": rel_n.apply(gm, axis=1),
        "mean MASE rank over 6 configs": piv_m.loc[cand].rank().mean(axis=1),
    })
    for c in ["M4 OWA", "GIFT MASE (gmean vs SNaive)", "GIFT CRPS≈ND (gmean vs SNaive)"]:
        out[f"rank: {c.split(' (')[0]}"] = out.loc[cand, c].rank().astype("Int64")
    out = out.sort_values("M4 OWA")
    out.round(4).to_csv(args.out / "summary.csv")
    rel_m.round(4).to_csv(args.out / "mase_vs_snaive_by_freq.csv")
    rel_n.round(4).to_csv(args.out / "nd_vs_snaive_by_freq.csv")
    pd.set_option("display.width", 230)
    print(out.round(3).to_string())
    print("\n== MASE relative to Seasonal Naive, by configuration\n", rel_m.round(3).to_string())
    print("\n== ND relative to Seasonal Naive, by configuration\n", rel_n.round(3).to_string())


if __name__ == "__main__":
    main()
