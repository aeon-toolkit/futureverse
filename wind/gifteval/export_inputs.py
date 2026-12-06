"""Write each GIFT-Eval configuration's forecast inputs (histories) for an external forecaster.

One CSV per configuration, in the order GIFT-Eval's ``test_data`` yields the
instances: id, h, m (``get_seasonality``), values (space-separated history after
last-value imputation, optionally only the last ``--max-length`` points).

    GIFT_EVAL=... python gifteval/export_inputs.py --max-length 5000 --out /local/ajb2u23/Results/Forecasting/gifteval-inputs
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("GIFT_EVAL", "/local/ajb2u23/Data/Forecasting/gift-eval")
sys.path.insert(0, str(Path(__file__).parent))
from configs import config_name, configs
from run_gifteval import PROPS, impute
import json


def main():
    from gift_eval.data import Dataset
    from gluonts.time_feature import get_seasonality
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-length", type=int, default=0)
    ap.add_argument("--configs", nargs="*")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    props = json.load(open(PROPS))
    for name, term in configs():
        if a.configs and f"{name}/{term}" not in a.configs:
            continue
        cfg, _ = config_name(name, term, props)
        uni = Dataset(name=name, term=term, to_univariate=False).target_dim != 1
        ds = Dataset(name=name, term=term, to_univariate=uni)
        m, h = get_seasonality(ds.freq), ds.prediction_length
        rows = []
        for k, (x, _) in enumerate(ds.test_data):
            y = impute(np.asarray(x["target"], float))
            if a.max_length:
                y = y[-a.max_length:]
            rows.append((k, h, m, " ".join(f"{v:.6g}" for v in y)))
        pd.DataFrame(rows, columns=["id", "h", "m", "values"]).to_csv(a.out / (cfg.replace("/", "__") + ".csv"), index=False)
        print(cfg, len(rows), flush=True)


if __name__ == "__main__":
    main()
