"""Place a new GIFT-Eval result among the published leaderboard entries.

Reads every ``results/<model>/all_results.csv`` (and ``config.json``) in the
GIFT-Eval repo, keeps models with all 97 configurations, adds the new result(s),
and ranks on:
- MASE and CRPS (mean weighted quantile loss) normalised by Seasonal Naive per
  configuration, geometric mean over configurations (the GIFT-Eval paper's
  aggregation);
- mean rank over configurations (per configuration, models ranked by the metric).
Model type and the test-leakage flag come from each ``config.json``.

    python gifteval/rank_leaderboard.py --new SCUM=/local/ajb2u23/Results/Forecasting/gifteval-scum-8585c7bf/all_results.csv \\
        --out results/gifteval
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "Code/gift-eval/results"
MASE, CRPS = "eval_metrics/MASE[0.5]", "eval_metrics/mean_weighted_sum_quantile_loss"


def load_all() -> tuple[dict, pd.DataFrame]:
    res, meta = {}, []
    for d in sorted(REPO.iterdir()):
        f = d / "all_results.csv"
        if not f.exists():
            continue
        r = pd.read_csv(f).drop_duplicates("dataset").set_index("dataset")
        res[d.name] = r
        c = json.load(open(d / "config.json")) if (d / "config.json").exists() else {}
        meta.append(dict(model=d.name, type=c.get("model_type", ""), leakage=c.get("testdata_leakage", "")))
    return res, pd.DataFrame(meta).set_index("model")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--new", nargs="*", default=[], help="NAME=path/to/all_results.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res, meta = load_all()
    for spec in args.new:
        name, path = spec.split("=", 1)
        res[name] = pd.read_csv(path).drop_duplicates("dataset").set_index("dataset")
        meta.loc[name] = ["statistical (ours)", "No"]
    cfgs = res["Seasonal_Naive"].index
    full = {k: v for k, v in res.items() if cfgs.isin(v.index).all()}
    print(f"{len(full)} of {len(res)} entries have all {len(cfgs)} configurations")
    mase = pd.DataFrame({k: v.loc[cfgs, MASE] for k, v in full.items()})
    crps = pd.DataFrame({k: v.loc[cfgs, CRPS] for k, v in full.items()})
    gm = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
    out = pd.DataFrame({
        "MASE (gmean vs SNaive)": mase.div(mase["Seasonal_Naive"], axis=0).apply(gm),
        "CRPS (gmean vs SNaive)": crps.div(crps["Seasonal_Naive"], axis=0).apply(gm),
        "mean MASE rank": mase.rank(axis=1).mean(),
        "mean CRPS rank": crps.rank(axis=1).mean(),
    }).join(meta)
    out["MASE place"] = out["MASE (gmean vs SNaive)"].rank().astype(int)
    out["CRPS place"] = out["CRPS (gmean vs SNaive)"].rank().astype(int)
    nl = out[out.leakage.str.lower().isin(["no", "false"])]
    out["MASE place (no leakage)"] = nl["MASE (gmean vs SNaive)"].rank().astype("Int64")
    out = out.sort_values("MASE (gmean vs SNaive)")
    out.round(4).to_csv(args.out / "leaderboard.csv")
    pd.set_option("display.width", 220)
    show = ["Seasonal_Naive", "Naive", "Auto_ETS", "Auto_Arima", "Auto_Theta"] + [s.split("=")[0] for s in args.new]
    print(out.head(15).round(3).to_string())
    print("\n== statistical entries and ours\n", out.loc[[s for s in show if s in out.index]].round(3).to_string())


if __name__ == "__main__":
    main()
