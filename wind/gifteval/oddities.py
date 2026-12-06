"""Scan GIFT-Eval's 97 configurations for missing values and other oddities.

For every forecast instance (the history a model sees and the test window it is
scored on, as ``Dataset.test_data`` yields them, univariate after splitting
multivariate datasets as the reference notebooks do) count:
- histories that are entirely NaN, or more than half NaN; mean NaN share;
- test windows with any NaN, and entirely NaN (scored as nothing under
  ``mask_invalid_label=True``);
- constant histories (one observed value) and constant test windows;
- histories shorter than the horizon, or shorter than two seasons;
- instances with negative values, and zero-heavy histories (more than half zeros).

Writes ``oddities.csv`` (one row per configuration) and ``all_nan_items.csv``
(item ids of entirely-NaN histories).

    GIFT_EVAL=... python gifteval/oddities.py --out results/gifteval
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

PROPS = Path.home() / "Code/gift-eval/notebooks/dataset_properties.json"


def main():
    from gift_eval.data import Dataset
    from gluonts.time_feature import get_seasonality

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    props = json.load(open(PROPS))
    rows, allnan = [], []
    for name, term in configs():
        cfg, _ = config_name(name, term, props)
        uni = Dataset(name=name, term=term, to_univariate=False).target_dim != 1
        ds = Dataset(name=name, term=term, to_univariate=uni)
        h, m = ds.prediction_length, get_seasonality(ds.freq)
        c = dict(config=cfg, instances=0, h=h, season=m, hist_all_nan=0, hist_half_nan=0, hist_nan_share=0.0,
                 label_any_nan=0, label_all_nan=0, hist_constant=0, label_constant=0, hist_shorter_than_h=0,
                 hist_shorter_than_2_seasons=0, has_negative=0, zero_heavy=0)
        for x, lab in ds.test_data:
            y = np.asarray(x["target"], float)
            t = np.asarray(lab["target"], float)
            c["instances"] += 1
            nan = np.isnan(y)
            share = nan.mean() if y.size else 1.0
            c["hist_nan_share"] += share
            obs = y[~nan]
            if obs.size == 0:
                c["hist_all_nan"] += 1
                allnan.append(dict(config=cfg, item_id=x.get("item_id"), length=y.size))
            elif share > 0.5:
                c["hist_half_nan"] += 1
            if obs.size and np.ptp(obs) == 0:
                c["hist_constant"] += 1
            tn = np.isnan(t)
            c["label_any_nan"] += int(tn.any())
            c["label_all_nan"] += int(tn.all())
            tobs = t[~tn]
            if tobs.size > 1 and np.ptp(tobs) == 0:
                c["label_constant"] += 1
            c["hist_shorter_than_h"] += int(y.size < h)
            c["hist_shorter_than_2_seasons"] += int(m > 1 and y.size < 2 * m)
            c["has_negative"] += int((obs < 0).any() or (tobs < 0).any())
            c["zero_heavy"] += int(obs.size > 0 and (obs == 0).mean() > 0.5)
        c["hist_nan_share"] = round(c["hist_nan_share"] / max(1, c["instances"]), 4)
        rows.append(c)
        flags = {k: v for k, v in c.items() if k not in ("config", "instances", "h", "season", "hist_nan_share") and v}
        print(cfg, c["instances"], f"nan share {c['hist_nan_share']:.3f}", flags, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(args.out / "oddities.csv", index=False)
    pd.DataFrame(allnan).to_csv(args.out / "all_nan_items.csv", index=False)
    tot = d.drop(columns=["config", "h", "season", "hist_nan_share"]).sum()
    print("\n== totals over 97 configurations\n", tot.to_string())


if __name__ == "__main__":
    main()
