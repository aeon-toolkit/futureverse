"""M4 STEW without a holdout: level-2 rules that need no extra fits, OWA with and without daily.

Members (8, as ``m4_stew.py``) at level 1 are WIND forecasts (whole series where not windowed).
Level 2, per series:

- ``median``, ``mean``: unweighted over the members that pass ``m4_stew.sane``;
- ``train <stat> a=<a>``: w ∝ (1 / s)^a, s the member's in-sample statistic from its whole-series
  fit on the full training series (``m4-holdout-8585c7bf``, split ``test``: ``insample_mse`` or
  ``insample_rel_mae``); members without one get the median of the others' (all equal if none);
- ``holdout CAWPE a=4``: STEW as in ``m4_stew.py`` (weights from a holdout of h points), for
  reference.

OWA against Naive2 by frequency, over all six frequencies and over all but daily; FFORMA (245) and
SCUM (036) from the official submissions. ``--wh-store`` replaces the weekly and hourly series'
members (whole, WIND and in-sample statistics) by a rerun of them (``run_m4_wh_p52.sh``: weekly
period 52, seasonality test without lag.max), where members such as ARLong may exist only for
those series (``--wh-members``: only these members); ``--pool`` sets the members. Run from local/windows:

    python scripts/m4_stew_nohold.py --out results/aeon-8585c7bf/m4-stew-nohold
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "scripts"); sys.path.insert(0, "equivalence")
import m4_stew as S  # noqa: E402
from m4_score import FREQS, read_tsf_train  # noqa: E402
from m4_window_score import M4_HOME, load_truth, read_wide  # noqa: E402

POOL = ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "CES", "DOTM", "Theta", "SETAR"]
STATS = ["insample_mse", "insample_rel_mae"]


def train_stats(name):
    d = pd.read_csv(S.HOLDOUT / f"{name}.csv", usecols=["id", "split", "status"] + STATS)
    d = d[(d.split == "test") & (d.status == "ok")].drop_duplicates("id").set_index("id")
    return d[STATS]


def wh_members(store, name):
    """From a weekly/hourly rerun: ({(id, split): (whole, WIND)}, in-sample statistics by id)."""
    if not (store / f"{name}.csv").exists():
        return {}, pd.DataFrame(columns=STATS)
    runs = S.read_runs(store / f"{name}.csv")
    mem = {k: (v[0], np.median(np.stack(list(v.values())), axis=0)) for k, v in runs.items() if 0 in v}
    d = pd.read_csv(store / f"{name}.csv", usecols=["id", "split", "window", "status"] + STATS)
    d = d[(d.split == "test") & (d.window == 0) & (d.status == "ok")].drop_duplicates("id")
    return mem, d.set_index("id")[STATS]


def weighted(F, s, a):
    s = s.copy()
    if np.isfinite(s).any():
        s[~np.isfinite(s)] = np.nanmedian(s)
    else:
        s[:] = 1.0
    w = (1 / (s + 1e-12)) ** a
    return (w / w.sum()) @ F


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", nargs="+", default=POOL)
    ap.add_argument("--level1", choices=["wind", "whole"], default="wind",
                    help="whole: members' whole-series forecasts instead of WIND")
    ap.add_argument("--wh-store", type=Path)
    ap.add_argument("--wh-members", nargs="+", help="members taken from --wh-store (default: all)")
    args = ap.parse_args()
    POOL[:] = args.pool
    train = {f: read_tsf_train(f) for f in FREQS}
    truth = load_truth({f: sorted(train[f]) for f in FREQS})
    mem, st = {}, {}
    for n in POOL:
        base = (S.HOLDOUT / f"{n}.csv").exists()
        mem[n] = S.member_forecasts(n)[0] if base else {}
        st[n] = train_stats(n) if base else pd.DataFrame(columns=STATS)
        if args.wh_store and (args.wh_members is None or n in args.wh_members):
            wh = {i for i, t in truth.items() if t["freq"] in ("weekly", "hourly")}
            m2, s2 = wh_members(args.wh_store, n)
            mem[n] = {k: v for k, v in mem[n].items() if k[0] not in wh} | m2
            st[n] = pd.concat([st[n][~st[n].index.isin(wh)], s2])
        if args.level1 == "whole":
            mem[n] = {k: (v[0], v[0]) for k, v in mem[n].items()}
        print(f"{n}: {len(mem[n]):,} (id, split)", flush=True)
    print("in-sample statistic available (share of series):",
          {n: round(float(st[n].insample_mse.notna().mean() * len(st[n]) / len(truth)), 3) for n in POOL})
    P = {}
    for i, t in truth.items():
        hold, y = t["holdout"], train[t["freq"]][i]
        ok = [n for n in POOL if (i, "test") in mem[n] and S.sane(mem[n][(i, "test")][1], y)]
        if not ok:
            continue
        F = np.stack([mem[n][(i, "test")][1] for n in ok])
        P.setdefault("median", {})[i] = np.median(F, 0)
        P.setdefault("mean", {})[i] = F.mean(0)
        for k in STATS:
            s = np.array([st[n][k].get(i, np.nan) for n in ok], float)
            for a in (1, 2, 4):
                P.setdefault(f"train {k} a={a}", {})[i] = weighted(F, s, a)
        okv = [n for n in ok if (i, "val") in mem[n] and S.sane(mem[n][(i, "val")][1], y[:-hold.size])]
        if okv:
            Fv = np.stack([mem[n][(i, "test")][1] for n in okv])
            mse = np.array([np.mean((mem[n][(i, "val")][1] - hold) ** 2) for n in okv])
            P.setdefault("holdout CAWPE a=4", {})[i] = S.cawpe(Fv, mse, 4)
    P["Naive2"] = {i: t["naive2"] for i, t in truth.items()}
    for name, p in (("FFORMA (245)", M4_HOME / "official/submission-245.csv"),
                    ("SCUM (036)", M4_HOME / "official/submission-036.csv")):
        w = read_wide(p)
        P[name] = {i: w.loc[i].to_numpy(float)[: t["test"].size] for i, t in truth.items()}
    rows = []
    for m, p in P.items():
        for i, t in truth.items():
            f = p.get(i, P["Naive2"][i])
            e = np.abs(t["test"] - f)
            rows.append((m, t["freq"], np.mean(200 * e / (np.abs(t["test"]) + np.abs(f))), e.mean() / t["scale"]))
    d = pd.DataFrame(rows, columns=["m", "freq", "smape", "mase"])
    nv = d[d.m == "Naive2"]

    def owa(g, n):
        return 0.5 * (g.smape.mean() / n.smape.mean() + g.mase.mean() / n.mase.mean())

    out = {}
    for m, g in d.groupby("m"):
        r = {f: owa(g[g.freq == f], nv[nv.freq == f]) for f in FREQS}
        r["all"] = owa(g, nv)
        r["all but daily"] = owa(g[g.freq != "daily"], nv[nv.freq != "daily"])
        r["n missing"] = len(truth) - len(P[m])
        out[m] = r
    tab = pd.DataFrame(out).T.sort_values("all but daily")
    args.out.mkdir(parents=True, exist_ok=True)
    tab.round(4).to_csv(args.out / "owa.csv")
    pd.set_option("display.width", 200)
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
