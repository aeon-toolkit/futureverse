"""Size of each GIFT-Eval configuration: forecast instances, lengths, horizon, seasonality."""
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("GIFT_EVAL", "/local/ajb2u23/Data/Forecasting/gift-eval")
sys.path.insert(0, str(Path(__file__).parent))
from configs import configs
from gift_eval.data import Dataset
from gluonts.time_feature import get_seasonality
rows = []
for name, term in configs():
    uni = Dataset(name=name, term=term, to_univariate=False).target_dim != 1
    ds = Dataset(name=name, term=term, to_univariate=uni)
    lens = [len(x["target"]) for x, _ in ds.test_data]
    rows.append(dict(config=f"{name}/{term}", freq=ds.freq, season=get_seasonality(ds.freq), h=ds.prediction_length,
                     windows=ds.windows, instances=len(lens), median_len=int(np.median(lens)), max_len=max(lens)))
    print(rows[-1], flush=True)
d = pd.DataFrame(rows); d.to_csv(Path(__file__).parent / "inventory.csv", index=False)
print(d.instances.sum(), "forecast instances in", len(d), "configurations")
