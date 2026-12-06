"""Does windowing SCUM's AutoETS and/or AutoARIMA member improve SCUM?

SCUM is rebuilt from its members' whole-series forecasts (``scum_members.py``)
and a member is replaced by that forecaster's window combination from the
window store (``window_store.py``), then the clipped per-step median is taken
again. No refitting. Variants:

- ``SCUM`` (``full`` internally): SCUM as stored (the rebuilt median equals the
  stored SCUM runs);
- ``arima_deseason``: the AutoARIMA member replaced by the M4-deseasonalised
  AutoARIMA on the whole series (window 0 of the store), to separate the effect
  of deseasonalising from that of windows;
- ``ets_<T>``, ``arima_<T>``, ``both_<T>``: the AutoETS member, the AutoARIMA
  member (deseasonalised, as in the window runs) or both replaced by their
  window combination with technique ``T`` (``median``, ``median_best_half``).

LSSH-99: relative MAE (to naive) on the 30 test origins, geometric mean over
series, with better/worse counts and Wilcoxon p (Holm) against SCUM. M4 (series
with >= 500 points): OWA against Naive2 by frequency; the per-series tests
against SCUM also within the monthly and hourly series alone.

    python scripts/scum_windows.py --members /local/ajb2u23/Results/Forecasting/scum-members-8585c7bf \\
        --store /local/ajb2u23/Results/Forecasting/window-store-8585c7bf \\
        --out results/aeon-8585c7bf/scum-windows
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
from window_store import VALIDATION, Store, built_in  # noqa: E402

MEMBERS = ["ets", "ces", "arima", "dotm"]
TECHNIQUES = ["median", "median_best_half"]
STORE_NAME = {"ets": "AutoETS", "arima": "AutoARIMA"}
SEPARATE_TESTS = ["monthly", "hourly"]  # M4 frequencies also tested on their own


def window_forecasts(contexts) -> dict:
    """{key: {"whole": f, T: f, ...}} from a store context iterator."""
    schemes = built_in()
    out = {}
    for *key, ctx in contexts:
        whole = ctx["preds"][list(ctx["windows"]).index(0)]
        out[tuple(key)] = {"whole": whole} | {t: schemes[t](ctx) for t in TECHNIQUES}
    return out


def variants(m: dict, win: dict) -> dict:
    """SCUM variants from the members ``m`` and the windowed forecasts ``win``."""
    def scum(**swap):
        return np.maximum(np.median(np.stack([swap.get(k, m[k]) for k in MEMBERS]), axis=0), 0.0)

    out = {"full": scum(), "arima_deseason": scum(arima=win["arima"]["whole"])}
    for t in TECHNIQUES:
        out[f"ets_{t}"] = scum(ets=win["ets"][t])
        out[f"arima_{t}"] = scum(arima=win["arima"][t])
        out[f"both_{t}"] = scum(ets=win["ets"][t], arima=win["arima"][t])
    return out


def lssh99(members: pd.DataFrame, store: Store) -> pd.DataFrame:
    from lssh99_window_score import summarise

    win = {k: window_forecasts(store.lssh99_contexts(f)) for k, f in STORE_NAME.items()}
    members = members[members.status == "ok"]
    d = store.lssh99
    d = d[(d.forecaster == "AutoETS") & (d.window == 0)]
    last = dict(zip(zip(d.problem, d.origin), d.naive))  # the naive (last value) forecast
    errs, naive, check = {}, {}, []
    for r in members.itertuples():
        key = (r.problem, r.origin + VALIDATION)  # store origins 30..59 are the test origins
        w = {k: win[k][key] for k in win}
        m = {k: np.array([getattr(r, k)]) for k in MEMBERS}
        check.append(abs(w["ets"]["whole"][0] - r.ets))
        naive.setdefault(r.problem, []).append(abs(last[key] - r.actual))
        for k, f in variants(m, w).items():
            errs.setdefault(k, {}).setdefault(r.problem, []).append(abs(f[0] - r.actual))
    print(f"LSSH-99: max |store AutoETS whole - SCUM ets member| = {max(check):.3g}")
    nv = pd.Series({p: np.mean(v) for p, v in naive.items()})
    rel = pd.DataFrame({k: pd.Series({p: np.mean(v) for p, v in e.items()})
                        for k, e in errs.items()}).div(nv.where(nv > 0), axis=0)
    lssh99.per_problem = rel  # relative MAE per series and variant, written by main
    return summarise(rel, pd.Series(dtype=float)).drop(columns="median_fit_seconds")


def m4(members: pd.DataFrame, store: Store) -> pd.DataFrame:
    from m4_score import FREQS
    from lssh99_window_score import holm
    from m4_window_score import owa_table, smape_mase, versus_full

    win = {k: window_forecasts(store.m4_contexts(f)) for k, f in STORE_NAME.items()}
    truth = store.m4_truth
    members = members[members.status == "ok"]
    rows, check = [], []
    for r in members.itertuples():
        t = truth.loc[r.id]
        w = {k: win[k][(r.id,)] for k in win}
        m = {k: np.asarray(json.loads(getattr(r, k)), float) for k in MEMBERS}
        check.append(np.max(np.abs(w["ets"]["whole"] - m["ets"])))
        actual = np.asarray(t.test, float)
        for k, f in variants(m, w).items():
            s, q = smape_mase(f, actual, t.scale)
            rows.append(dict(id=r.id, frequency=t.frequency, method=k, smape=s, mase=q))
        s, q = smape_mase(np.asarray(t.naive2, float), actual, t.scale)
        rows.append(dict(id=r.id, frequency=t.frequency, method="Naive2", smape=s, mase=q))
    print(f"M4: max |store AutoETS whole - SCUM ets member| = {max(check):.3g}")
    per = pd.DataFrame(rows)
    tab = owa_table(per, "frequency")
    tab = tab[[f for f in FREQS if f in tab.columns] + ["all"]]
    vs = versus_full(per)
    vs["p_holm"] = holm(vs.p_value.astype(float))
    tab = tab.join(vs).drop(index="Naive2")
    for freq in SEPARATE_TESTS:  # the same tests within one frequency
        sub = versus_full(per[per.frequency == freq])
        sub["p_holm"] = holm(sub.p_value.astype(float))
        tab = tab.join(sub.add_prefix(f"{freq}_"))
    print(f"M4: {per.id.nunique()} series")
    return tab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--members", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--benchmarks", nargs="+", default=["lssh99", "m4"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    store = Store(args.store)
    pd.set_option("display.width", 200)
    for b in args.benchmarks:
        path = args.members / f"{b}.csv"
        if not path.exists():
            print(f"{b}: no member forecasts yet")
            continue
        tab = (lssh99 if b == "lssh99" else m4)(pd.read_csv(path), store)
        tab = tab.rename(index={"full": "SCUM"})
        tab = tab.loc[["SCUM"] + [i for i in tab.index if i != "SCUM"]]
        tab.round(4).to_csv(args.out / f"{b}.csv")
        if b == "lssh99":
            lssh99.per_problem.rename(columns={"full": "SCUM"}).to_csv(
                args.out / f"{b}_per_problem.csv", index_label="problem")
        print(tab.round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
