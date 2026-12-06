"""Does the forecast horizon change the effect of windows on M4?

LSSH-99 is scored one step ahead; M4 over the whole competition horizon (18
monthly, 48 hourly). This scores the stored M4 test forecasts over the first
``k`` steps only (no refitting): sMAPE and MASE per series averaged over steps
1..k, OWA against Naive2 over the same steps, by frequency. Methods: AutoETS
and AutoARIMA on the whole series and combined over windows (median, median of
better half), and the SCUM variants of ``scum_windows.py``. Also the geometric
mean of the per-series MASE ratio to the whole series (to SCUM for SCUM
variants), which reflects the typical series rather than the mean.

    python scripts/m4_horizon.py --members /local/ajb2u23/Results/Forecasting/scum-members-8585c7bf \\
        --store /local/ajb2u23/Results/Forecasting/window-store-8585c7bf \\
        --out results/aeon-8585c7bf/m4-horizon
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
sys.path.insert(0, str(Path(__file__).parent))
import scum_windows as sw  # noqa: E402
from window_store import Store  # noqa: E402

STEPS = [1, 3, 6, 12, 18, 48]  # k, capped at each series' horizon
FREQS = ["monthly", "weekly", "daily", "hourly"]


def forecasts(members: pd.DataFrame, store: Store) -> dict:
    """{id: {method: h-step forecast}}; method names ``<model>_<variant>``."""
    win = {k: sw.window_forecasts(store.m4_contexts(f)) for k, f in sw.STORE_NAME.items()}
    out = {}
    for r in members[members.status == "ok"].itertuples():
        w = {k: win[k][(r.id,)] for k in win}
        m = {k: np.asarray(json.loads(getattr(r, k)), float) for k in sw.MEMBERS}
        f = {f"SCUM_{k}": v for k, v in sw.variants(m, w).items()}
        for k, name in sw.STORE_NAME.items():
            f |= {f"{name}_{v}": w[k][v] for v in ["whole"] + sw.TECHNIQUES}
        out[r.id] = f
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--members", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    store = Store(args.store)
    truth = store.m4_truth
    fc = forecasts(pd.read_csv(args.members / "m4.csv"), store)

    # absolute and sMAPE errors per series, method and step
    rows = []
    for i, f in fc.items():
        t = truth.loc[i]
        y = np.asarray(t.test, float)
        for name, p in (f | {"Naive2": np.asarray(t.naive2, float)}).items():
            p = np.asarray(p, float)[: y.size]
            rows.append(dict(id=i, frequency=t.frequency, method=name,
                             ae=np.abs(y - p) / t.scale,
                             sm=200 * np.abs(y - p) / (np.abs(y) + np.abs(p))))
    err = pd.DataFrame(rows)

    tabs = []
    for k in STEPS:
        e = err.assign(mase=err.ae.map(lambda a: a[:k].mean()),
                       smape=err.sm.map(lambda a: a[:k].mean()))
        if k > 1 and not (err.ae.map(len) >= k).any():
            continue
        for freq in FREQS + ["all"]:
            d = e if freq == "all" else e[e.frequency == freq]
            if k > 1 and (d.ae.map(len) < k).all():
                continue  # horizon shorter than k: same as a smaller k
            g = d.groupby("method")[["smape", "mase"]].mean()
            owa = (g.smape / g.smape["Naive2"] + g.mase / g.mase["Naive2"]) / 2
            wide = d.pivot_table(index="id", columns="method", values="mase")
            lw = np.log(wide)
            ratio = {}
            for mth in wide.columns:
                base = "SCUM_full" if mth.startswith("SCUM") else mth.split("_")[0] + "_whole"
                if mth in (base, "Naive2"):
                    continue
                ratio[mth] = float(np.exp((lw[mth] - lw[base]).replace([np.inf, -np.inf], np.nan).mean()))
            for mth, v in owa.items():
                tabs.append(dict(k=k, frequency=freq, method=mth, owa=v,
                                 typical_ratio=ratio.get(mth, np.nan), series=len(wide)))
    tab = pd.DataFrame(tabs)
    tab.round(4).to_csv(args.out / "m4_horizon.csv", index=False)
    pd.set_option("display.width", 250)
    for freq in ["monthly", "hourly", "all"]:
        d = tab[tab.frequency == freq]
        print(f"\n== {freq}: OWA over steps 1..k")
        print(d.pivot(index="method", columns="k", values="owa").round(3).to_string())
        print(f"-- {freq}: typical (geometric mean) MASE ratio to the whole series / SCUM")
        print(d.pivot(index="method", columns="k", values="typical_ratio").dropna(how="all")
              .round(3).to_string())


if __name__ == "__main__":
    main()
