"""Do M4 league positions depend on the forecast horizon?

Scores whole-series M4 test runs (``m_comp_experiments.py`` output) over
different steps of the horizon and ranks the forecasters:

- hourly (horizon 48): step 1 alone, step 48 alone and steps 1..48 (official);
- all M4 frequencies: step 1 alone and the full horizon of each frequency.

Per league: OWA against Naive2 (over the same steps) and the mean per-series
rank of MASE. Kendall's tau between leagues. No refitting.

    python scripts/m4_league_horizon.py \\
        --runs /local/ajb2u23/Results/Forecasting/aeon-8585c7bf/aeon \\
               /local/ajb2u23/Results/Forecasting/aeon-8585c7bf-dl/aeon \\
        --out results/aeon-8585c7bf/m4-league-horizon
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "equivalence"))
sys.path.insert(0, str(Path(__file__).parent))
from m4_score import FREQS, read_results, read_tsf_train  # noqa: E402
from m4_window_score import load_truth  # noqa: E402


def errors(runs: dict[str, Path], truth: dict):
    """{method: (abs error / scale, sMAPE terms)} arrays [series, step] by frequency."""
    out = {}
    for name, path in runs.items():
        res = read_results(path)
        if not (res.status == "ok").all():
            print(f"{name}: {(res.status != 'ok').sum()} series not ok, skipped")
            continue
        for freq in FREQS:
            ids = [i for i, t in truth.items() if t["freq"] == freq]
            h = truth[ids[0]]["test"].size
            y = np.stack([truth[i]["test"] for i in ids])
            s = np.array([truth[i]["scale"] for i in ids])[:, None]
            p = res.loc[ids, [f"pred_{k}" for k in range(1, h + 1)]].to_numpy(float)
            out.setdefault(freq, {})[name] = (np.abs(y - p) / s,
                                              200 * np.abs(y - p) / (np.abs(y) + np.abs(p)))
    for freq in FREQS:
        ids = [i for i, t in truth.items() if t["freq"] == freq]
        y = np.stack([truth[i]["test"] for i in ids])
        p = np.stack([truth[i]["naive2"] for i in ids])
        s = np.array([truth[i]["scale"] for i in ids])[:, None]
        out[freq]["Naive2"] = (np.abs(y - p) / s, 200 * np.abs(y - p) / (np.abs(y) + np.abs(p)))
    return out


def league(err: dict, freqs: list[str], steps) -> pd.DataFrame:
    """OWA and mean MASE rank over ``steps`` (slice or ``"all"``) pooled over ``freqs``."""
    mase, smape = {}, {}
    for m in err[freqs[0]]:
        q, s = [], []
        for f in freqs:
            a, b = err[f][m]
            sl = slice(None) if steps == "all" else steps
            q.append(a[:, sl].mean(axis=1))
            s.append(b[:, sl].mean(axis=1))
        mase[m], smape[m] = np.concatenate(q), np.concatenate(s)
    mase, smape = pd.DataFrame(mase), pd.DataFrame(smape)
    owa = (smape.mean() / smape.mean()["Naive2"] + mase.mean() / mase.mean()["Naive2"]) / 2
    rank = mase.rank(axis=1).mean()
    return pd.DataFrame(dict(owa=owa, mean_rank=rank)).assign(
        owa_pos=owa.rank().astype(int), rank_pos=rank.rank().astype(int))


def compare(tabs: dict[str, pd.DataFrame], title: str) -> pd.DataFrame:
    wide = pd.concat({k: t for k, t in tabs.items()}, axis=1)
    keys = list(tabs)
    wide = wide.sort_values((keys[-1], "owa"))
    print(f"\n== {title}")
    print(wide.round(3).to_string())
    for a, b in zip(keys, keys[1:]):
        for c in ["owa", "mean_rank"]:
            tau = kendalltau(tabs[a][c], tabs[b][c].loc[tabs[a].index]).statistic
            print(f"Kendall tau {c}: {a} vs {b} = {tau:.2f}")
    return wide


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", type=Path, required=True,
                    help="directories holding <Method>/M4_<Method>_Test.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = {p.parent.name: p for d in args.runs for p in sorted(d.glob("*/M4_*_Test.csv"))}
    truth = load_truth({f: sorted(read_tsf_train(f)) for f in FREQS})
    err = errors(runs, truth)
    pd.set_option("display.width", 250)

    hourly = compare({"step1": league(err, ["hourly"], slice(0, 1)),
                      "step48": league(err, ["hourly"], slice(47, 48)),
                      "steps1-48": league(err, ["hourly"], "all")},
                     f"M4 hourly ({err['hourly']['Naive2'][0].shape[0]} series)")
    hourly.to_csv(args.out / "hourly_step1_step48.csv")
    pooled = compare({"step1": league(err, FREQS, slice(0, 1)),
                      "full": league(err, FREQS, "all")}, "M4 all (100,000 series)")
    pooled.to_csv(args.out / "all.csv")
    for f in FREQS:
        t = compare({"step1": league(err, [f], slice(0, 1)),
                     "full": league(err, [f], "all")}, f"M4 {f}")
        t.to_csv(args.out / f"{f}.csv")


if __name__ == "__main__":
    main()
