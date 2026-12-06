"""Score random forest on M4: iterative versus series-to-series (and direct, hourly).

Monthly and daily are scored on the series every method has (direct was run
on a random sample there: 2,000 monthly, 500 daily); ``all`` pools the
frequencies so scored. Iterative is the stored whole-series RandF run (``m4_randf_s2s.py`` reproduces
it exactly); series-to-series and direct come from ``m4_randf_s2s.py``. SCUM and
Naive2 are included for reference.

Writes to ``--out``:

- ``owa.csv``: OWA against Naive2 by frequency and over all of M4;
- ``pairwise.csv``: per frequency, each strategy against level iterative and
  each differenced strategy against its level version: series with lower /
  higher MASE, Wilcoxon signed-rank p on log MASE ratios, geometric mean ratio;
- ``hourly_by_step.csv``: hourly mean MASE-scaled absolute error and mean rank
  at each step 1..48;
- ``by_step_bands.csv``: OWA over the first, middle and last third of each
  frequency's horizon.

    python scripts/m4_randf_s2s_score.py \\
        --runs /local/ajb2u23/Results/Forecasting/m4-randf-s2s-8585c7bf \\
        --out results/aeon-8585c7bf/m4-randf-s2s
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
from m4_score import FREQS, read_results, read_tsf_train  # noqa: E402
from m4_window_score import load_truth  # noqa: E402

STORED = Path("/local/ajb2u23/Results/Forecasting/aeon-8585c7bf/aeon")
NAMES = {"iterative": "RF iterative", "s2s": "RF series-to-series", "direct": "RF direct",
         "iterative_diff": "RF iterative (diff)", "s2s_diff": "RF series-to-series (diff)",
         "direct_diff": "RF direct (diff)", "SCUM": "SCUM", "Naive2": "Naive2"}
NEW = ["s2s", "direct", "iterative_diff", "s2s_diff", "direct_diff"]


def stored(name: str, truth: dict) -> dict[str, np.ndarray]:
    res = read_results(STORED / name / f"M4_{name}_Test.csv")
    out = {}
    for i, t in truth.items():
        h = t["test"].size
        out[i] = res.loc[i, [f"pred_{k}" for k in range(1, h + 1)]].to_numpy(float)
    return out


def new(path: Path) -> dict[str, np.ndarray]:
    d = pd.read_csv(path)
    bad = d[d.status != "ok"]
    if len(bad):
        print(f"{path.name}: {len(bad)} fits not ok")
    d = d[d.status == "ok"]
    return {i: np.array(json.loads(p), float) for i, p in zip(d.id, d.pred)}


def errors(preds: dict, truth: dict):
    """{method: {freq: (scaled abs error, sMAPE terms)}} arrays [series, step]."""
    out = {}
    common = {f: [i for i, t in truth.items() if t["freq"] == f and all(i in p for p in preds.values())]
              for f in FREQS}
    for f, ids in common.items():
        n = sum(t["freq"] == f for t in truth.values())
        if len(ids) < n:
            print(f"{f}: scored on the {len(ids)} of {n} series every method has")
    for m, p in preds.items():
        for f in FREQS:
            ids = common[f]
            y = np.stack([truth[i]["test"] for i in ids])
            s = np.array([truth[i]["scale"] for i in ids])[:, None]
            q = np.stack([p[i] for i in ids])
            out.setdefault(m, {})[f] = (np.abs(y - q) / s,
                                        200 * np.abs(y - q) / (np.abs(y) + np.abs(q)))
    return out


def owa(err: dict, freqs: list[str], steps=slice(None)) -> pd.Series:
    sm, ms = {}, {}
    for m, e in err.items():
        if not all(f in e for f in freqs):
            continue
        ms[m] = np.concatenate([e[f][0][:, steps].mean(axis=1) for f in freqs]).mean()
        sm[m] = np.concatenate([e[f][1][:, steps].mean(axis=1) for f in freqs]).mean()
    sm, ms = pd.Series(sm), pd.Series(ms)
    return (sm / sm["Naive2"] + ms / ms["Naive2"]) / 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    truth = load_truth({f: sorted(read_tsf_train(f)) for f in FREQS})
    preds = {"iterative": stored("RandF", truth), "SCUM": stored("SCUM", truth),
             "Naive2": {i: t["naive2"] for i, t in truth.items()}}
    for m in NEW:
        if (args.runs / f"{m}.csv").exists():
            preds[m] = new(args.runs / f"{m}.csv")
    err = errors(preds, truth)
    pd.set_option("display.width", 200)

    tab = pd.DataFrame({f: owa(err, [f]) for f in FREQS})
    tab["all"] = owa(err, FREQS)  # NaN for methods not run on every frequency
    tab = tab.rename(index=NAMES)
    tab.round(4).to_csv(args.out / "owa.csv")
    print("== OWA\n", tab.round(3).to_string())

    rows = []
    pairs = [(m, "iterative") for m in NEW if m in err] + \
        [(m + "_diff", m) for m in ["iterative", "s2s", "direct"] if m + "_diff" in err]
    for m, base in pairs:
        for f in FREQS:
            a = err[m][f][0].mean(axis=1)
            b = err[base][f][0].mean(axis=1)
            r = np.log(np.maximum(a, 1e-12) / np.maximum(b, 1e-12))
            rows.append(dict(method=NAMES[m], versus=NAMES[base], frequency=f, series=len(a), better=int((r < 0).sum()),
                             worse=int((r > 0).sum()), mase_ratio=float(np.exp(r.mean())),
                             p_value=float(wilcoxon(r).pvalue) if (r != 0).any() else np.nan))
    vs = pd.DataFrame(rows).drop_duplicates(["method", "versus", "frequency"])
    vs.to_csv(args.out / "pairwise.csv", index=False)
    print("\n== pairwise (per-series MASE)\n", vs.round(4).to_string(index=False))

    bands = []
    for f in FREQS:
        h = err["iterative"][f][0].shape[1]
        cuts = np.array_split(np.arange(h), 3)
        for name, c in zip(["first third", "middle third", "last third"], cuts):
            o = owa({m: {f: e[f]} for m, e in err.items() if f in e}, [f], c)
            bands.append(o.rename(NAMES).rename(f"{f} {name} (steps {c[0] + 1}-{c[-1] + 1})"))
    bands = pd.DataFrame(bands)
    bands.round(4).to_csv(args.out / "by_step_bands.csv")
    print("\n== OWA by horizon band\n", bands.round(3).to_string())

    ms = {NAMES[m]: e["hourly"][0] for m, e in err.items() if "hourly" in e}
    stack = np.stack(list(ms.values()))  # method, series, step
    ranks = stack.argsort(axis=0).argsort(axis=0) + 1.0
    step = pd.DataFrame({**{f"{k} mase": v.mean(axis=0) for k, v in ms.items()},
                         **{f"{k} rank": ranks[j].mean(axis=0) for j, k in enumerate(ms)}},
                        index=pd.RangeIndex(1, stack.shape[2] + 1, name="step"))
    step.round(4).to_csv(args.out / "hourly_by_step.csv")
    print("\n== hourly by step (every 6th)\n", step.iloc[[0, 5, 11, 17, 23, 29, 35, 41, 47]].round(3).to_string())


if __name__ == "__main__":
    main()
