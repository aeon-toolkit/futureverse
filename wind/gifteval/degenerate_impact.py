"""How much do degenerate instances and GIFT-Eval's weighting affect SCUM's score?

For each configuration SCUM has finished (forecasts in ``<runs>/forecasts``, in
``test_data`` order), recompute MASE for SCUM and for Seasonal Naive (period from
``get_seasonality``) as GluonTS does: per point |error| / seasonal error, the
seasonal error computed on the masked history (np.ma), points with a missing label
or a zero/undefined seasonal error masked, mean over all remaining points. Then:

- ``official``: as above (checked against the run's ``all_results.csv``);
- ``clean``: the same, leaving out instances whose history is entirely missing,
  flat (one repeated observed value) or more than half missing;
- ``per_series``: each series weighted equally (mean of per-series means of the
  instance MASEs) instead of each point.

Per configuration: SCUM/Seasonal Naive MASE ratio under each; overall: geometric
mean of the ratios over the configurations (GIFT-Eval's aggregate), plus counts of
points masked by the zero/undefined seasonal error.

    GIFT_EVAL=... python gifteval/degenerate_impact.py --runs /local/ajb2u23/Results/Forecasting/gifteval-scum-8585c7bf \\
        --out results/gifteval
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("GIFT_EVAL", "/local/ajb2u23/Data/Forecasting/gift-eval")
sys.path.insert(0, str(Path(__file__).parent))
from configs import config_name, configs  # noqa: E402
from run_gifteval import impute, snaive  # noqa: E402

PROPS = Path.home() / "Code/gift-eval/notebooks/dataset_properties.json"


def seasonal_error(y: np.ndarray, m: int) -> float:
    """GluonTS ts_stats.seasonal_error on the masked history; nan if undefined."""
    y = np.ma.masked_invalid(y)
    if m > y.size:
        m = 1
    d = np.abs(y[m:] - y[:-m])
    v = d.mean()
    return float(v) if v is not np.ma.masked else np.nan


def main():
    from gift_eval.data import Dataset
    from gluonts.time_feature import get_seasonality

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    props = json.load(open(PROPS))
    pub = pd.read_csv(args.runs / "all_results.csv").set_index("dataset")
    rows = []
    for name, term in configs():
        cfg, _ = config_name(name, term, props)
        f = args.runs / "forecasts" / (cfg.replace("/", "__") + ".npz")
        if not f.exists():
            continue
        pts = np.load(f)["points"]
        uni = Dataset(name=name, term=term, to_univariate=False).target_dim != 1
        ds = Dataset(name=name, term=term, to_univariate=uni)
        m, h = get_seasonality(ds.freq), ds.prediction_length
        rec = {"scum": {"all": [], "clean": []}, "sn": {"all": [], "clean": []}}
        per = {"scum": {}, "sn": {}}
        masked_pts = valid_pts = 0
        for k, (x, lab) in enumerate(ds.test_data):
            y = np.asarray(x["target"], float)
            t = np.asarray(lab["target"], float)
            se = seasonal_error(y, m)
            obs = y[~np.isnan(y)]
            degenerate = obs.size == 0 or np.ptp(obs) == 0 or np.isnan(y).mean() > 0.5
            ok = ~np.isnan(t)
            valid_pts += int(ok.sum())
            if not np.isfinite(se) or se == 0:
                masked_pts += int(ok.sum())
                continue
            sn = snaive(impute(y), h, m)
            for key, fc in (("scum", pts[k]), ("sn", sn)):
                e = np.abs(t[ok] - fc[ok]) / se
                rec[key]["all"].append(e)
                if not degenerate:
                    rec[key]["clean"].append(e)
                if ok.any():
                    per[key].setdefault(x.get("item_id", k), []).append(e.mean())
        r = dict(config=cfg, published_mase=float(pub.loc[cfg, "eval_metrics/MASE[0.5]"]),
                 points=valid_pts, masked_by_seasonal_error=masked_pts)
        for v in ("all", "clean"):
            for key in ("scum", "sn"):
                arr = np.concatenate(rec[key][v]) if rec[key][v] else np.array([np.nan])
                r[f"{key}_{v}"] = float(arr.mean())
        for key in ("scum", "sn"):
            r[f"{key}_per_series"] = float(np.mean([np.mean(v) for v in per[key].values()]))
        r["ratio_official"] = r["scum_all"] / r["sn_all"]
        r["ratio_clean"] = r["scum_clean"] / r["sn_clean"]
        r["ratio_per_series"] = r["scum_per_series"] / r["sn_per_series"]
        rows.append(r)
        print(f"{cfg}: MASE {r['scum_all']:.3f} (published {r['published_mase']:.3f}); ratio official "
              f"{r['ratio_official']:.3f} clean {r['ratio_clean']:.3f} per-series {r['ratio_per_series']:.3f}; "
              f"masked pts {masked_pts}/{valid_pts}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(args.out / "degenerate_impact.csv", index=False)
    gm = lambda s: float(np.exp(np.log(s.dropna()).mean()))  # noqa: E731
    print(f"\n{len(d)} configurations. Geometric mean SCUM / Seasonal Naive MASE:")
    for v in ("official", "clean", "per_series"):
        print(f"  {v:11s} {gm(d['ratio_' + v]):.4f}")
    print(f"points masked by zero/undefined seasonal error: {d.masked_by_seasonal_error.sum():,} of {d.points.sum():,}")
    print(f"max |our MASE - published|: {(d.scum_all - d.published_mase).abs().max():.2e}")


if __name__ == "__main__":
    main()
