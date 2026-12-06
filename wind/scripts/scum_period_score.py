"""Score SCUM with estimated seasonal periods (``scum_period.py``) against the known period.

OWA vs Naive2 by frequency for SCUM with the M4 nominal period (the stored run),
with no seasonality, and with each estimator; how often each estimator returns
the nominal period; and paired per-series MASE against the known-period SCUM.

    python scripts/scum_period_score.py --runs /local/ajb2u23/Results/Forecasting/m4-scum-period-8585c7bf \\
        --out results/aeon-8585c7bf/scum-period
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fforma"))
from m4_score import FREQS, M4_HOME, read_results  # noqa: E402
from score_wide import owa_table, per_series  # noqa: E402

NOMINAL = {"yearly": 1, "quarterly": 4, "monthly": 12, "weekly": 1, "daily": 1, "hourly": 24}
NAMES = {"known": "Known period (M4 nominal)", "none": "No seasonality (period 1)",
         "aeon": "Estimated: aeon calc_seasonal_period", "acf": "Estimated: ACF of differences",
         "acf_h": "Estimated: ACF of differences (refined)"}


def to_wide(d: pd.DataFrame) -> pd.DataFrame:
    p = {i: json.loads(s) for i, s in zip(d.id, d.pred)}
    return pd.DataFrame.from_dict(p, orient="index").rename(columns=lambda k: f"F{k + 1}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    st = read_results(Path("/local/ajb2u23/Results/Forecasting/aeon-8585c7bf/aeon/SCUM/M4_SCUM_Test.csv"))
    known = st[[c for c in st.columns if c.startswith("pred_")]].rename(columns=lambda c: "F" + c[5:])
    scores = {"Naive2": per_series(pd.read_csv(M4_HOME / "official" / "submission-Naive2.csv", index_col=0)),
              NAMES["known"]: per_series(known)}
    periods = {}
    for e in ["none", "aeon", "acf", "acf_h"]:
        p = args.runs / f"{e}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        bad = d[d.status != "ok"]
        if len(bad):
            print(f"{e}: {len(bad)} fits not ok:", bad.status.value_counts().head(3).to_dict())
        d = d[d.status == "ok"]
        scores[NAMES[e]] = per_series(to_wide(d))
        periods[e] = d.set_index("id")[["frequency", "period"]]
    pd.set_option("display.width", 220)
    tab = owa_table(scores)
    tab.round(4).to_csv(args.out / "owa.csv")
    print("== OWA\n", tab.round(3).to_string())

    rows = []
    for e, p in periods.items():
        for f in FREQS:
            q = p[p.frequency == f].period
            top = q.value_counts().head(3)
            rows.append(dict(estimator=NAMES[e], frequency=f, nominal=NOMINAL[f],
                             share_nominal=float((q == NOMINAL[f]).mean()),
                             share_1=float((q == 1).mean()),
                             most_common=", ".join(f"{k} ({v / len(q):.0%})" for k, v in top.items())))
    pr = pd.DataFrame(rows)
    pr.to_csv(args.out / "periods.csv", index=False)
    print("\n== estimated periods\n", pr.round(3).to_string(index=False))

    rows = []
    k = scores[NAMES["known"]]
    for e in ["none", "aeon", "acf", "acf_h"]:
        if NAMES[e] not in scores:
            continue
        s = scores[NAMES[e]]
        for f in FREQS + ["all"]:
            sel = k.index if f == "all" else k.index[k.frequency == f]
            a, b = s.loc[sel].mase, k.loc[sel].mase
            ok = (a > 0) & (b > 0)
            lr = np.log(a[ok] / b[ok])
            rows.append(dict(method=NAMES[e], frequency=f, better=int((lr < 0).sum()),
                             worse=int((lr > 0).sum()), mase_ratio=float(np.exp(lr.mean())),
                             p_value=float(wilcoxon(lr).pvalue) if (lr != 0).any() else np.nan))
    pw = pd.DataFrame(rows)
    pw.to_csv(args.out / "versus_known.csv", index=False)
    print("\n== versus known period (per-series MASE)\n", pw.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
