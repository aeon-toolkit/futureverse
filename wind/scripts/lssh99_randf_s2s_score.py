"""Score random forest strategies on LSSH-99 multi-step (``lssh99_randf_s2s.py``, ``randf_diff.py``).

Per series: MAE over its five test blocks and all h steps, divided by the MAE of
the naive forecast (the last value before each block, repeated h steps). Writes
to ``--out``:

- ``summary.csv``: geometric mean relative MAE on the sub-daily, daily-or-slower
  and all series, by method;
- ``pairwise.csv``: each method against level iterative, and each differenced
  method against its level version: series better / worse, geometric mean
  ratio, Wilcoxon signed-rank p on log ratios;
- ``by_step_bands.csv``: the same relative MAE over the first, middle and last
  third of the horizon.

    python scripts/lssh99_randf_s2s_score.py \\
        --runs /local/ajb2u23/Results/Forecasting/lssh99-randf-s2s-8585c7bf \\
        --out results/aeon-8585c7bf/lssh99-randf-s2s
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
from series_source import sub_daily  # noqa: E402

METHODS = ["iterative", "s2s", "direct", "iterative_diff", "s2s_diff", "direct_diff"]
NAMES = {"iterative": "RF iterative", "s2s": "RF series-to-series", "direct": "RF direct",
         "iterative_diff": "RF iterative (diff)", "s2s_diff": "RF series-to-series (diff)",
         "direct_diff": "RF direct (diff)"}


def gmean(x) -> float:
    x = pd.Series(x).dropna()
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def load(runs: Path):
    err, naive = {}, None
    for m in METHODS:
        p = runs / f"{m}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        bad = d[d.status != "ok"]
        if len(bad):
            print(f"{m}: {len(bad)} fits not ok")
        d = d.sort_values(["problem", "block"])
        e = {}
        for r in d.itertuples():
            y = np.array(json.loads(r.actual))
            f = np.array(json.loads(r.pred)) if r.status == "ok" else np.full(y.size, np.nan)
            e[(r.problem, r.block)] = np.abs(f - y)
        err[m] = e
        if naive is None:
            naive = {(r.problem, r.block): np.abs(r.naive - np.array(json.loads(r.actual)))
                     for r in d.itertuples()}
    return err, naive


def rel(err: dict, naive: dict, steps=None) -> pd.DataFrame:
    """Relative MAE per (problem) and method; ``steps`` a fraction band (lo, hi)."""
    def cut(a):
        if steps is None:
            return a
        lo, hi = (int(round(s * a.size)) for s in steps)
        return a[lo:hi]
    probs = sorted({p for p, _ in naive})
    nv = pd.Series({p: np.mean(np.concatenate([cut(v) for (q, _), v in naive.items() if q == p]))
                    for p in probs})
    out = {}
    for m, e in err.items():
        out[NAMES[m]] = pd.Series({p: np.mean(np.concatenate([cut(v) for (q, _), v in e.items() if q == p]))
                                   for p in probs})
    return pd.DataFrame(out).div(nv.where(nv > 0), axis=0)


def summary(r: pd.DataFrame) -> pd.DataFrame:
    sd = r.index.map(sub_daily).to_numpy(bool)
    return pd.DataFrame({c: dict(sub_daily=gmean(r[c][sd]), daily_or_slower=gmean(r[c][~sd]),
                                 all=gmean(r[c])) for c in r}).T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    err, naive = load(args.runs)
    r = rel(err, naive)
    r.to_csv(args.out / "per_problem.csv")
    s = summary(r)
    s.round(4).to_csv(args.out / "summary.csv")
    pd.set_option("display.width", 200)
    print(f"{r.notna().all(axis=1).sum()} series with relative MAE defined\n== relative MAE\n",
          s.round(3).to_string())
    pairs = [(m, "iterative") for m in METHODS[1:]] + \
        [(m + "_diff", m) for m in ["s2s", "direct"]]
    rows = []
    sd = r.index.map(sub_daily).to_numpy(bool)
    for m, base in pairs:
        if m not in err or base not in err:
            continue
        for name, sel in [("all", np.ones(len(r), bool)), ("sub_daily", sd), ("daily_or_slower", ~sd)]:
            a, b = r[NAMES[m]][sel], r[NAMES[base]][sel]
            ok = a.notna() & b.notna()
            lr = np.log(a[ok] / b[ok])
            rows.append(dict(method=NAMES[m], versus=NAMES[base], series=name, n=int(ok.sum()),
                             better=int((lr < 0).sum()), worse=int((lr > 0).sum()),
                             ratio=float(np.exp(lr.mean())),
                             p_value=float(wilcoxon(lr).pvalue) if (lr != 0).any() else np.nan))
    pw = pd.DataFrame(rows)
    pw.to_csv(args.out / "pairwise.csv", index=False)
    print("\n== pairwise\n", pw.round(4).to_string(index=False))
    bands = {}
    for name, b in [("first third", (0, 1 / 3)), ("middle third", (1 / 3, 2 / 3)), ("last third", (2 / 3, 1))]:
        sb = summary(rel(err, naive, b))
        for c in ["sub_daily", "daily_or_slower"]:
            bands[f"{c} {name}"] = sb[c]
    bands = pd.DataFrame(bands).T
    bands.round(4).to_csv(args.out / "by_step_bands.csv")
    print("\n== relative MAE by horizon band\n", bands.round(3).to_string())


if __name__ == "__main__":
    main()
