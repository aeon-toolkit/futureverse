"""Time aeon SCUM on a few of the longest instances of each GIFT-Eval configuration."""
import os, sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
os.environ.setdefault("GIFT_EVAL", "/local/ajb2u23/Data/Forecasting/gift-eval")
sys.path.insert(0, str(Path(__file__).parent))
from configs import configs
from gift_eval.data import Dataset
from gluonts.time_feature import get_seasonality
from aeon.forecasting.stats import SCUM

k = int(sys.argv[1]) if len(sys.argv) > 1 else 2
which = sys.argv[2:] or None
rows = []
for name, term in configs():
    if which and f"{name}/{term}" not in which:
        continue
    uni = Dataset(name=name, term=term, to_univariate=False).target_dim != 1
    ds = Dataset(name=name, term=term, to_univariate=uni)
    m = get_seasonality(ds.freq)
    inputs = [x for x, _ in ds.test_data]
    inputs = sorted(inputs, key=lambda x: -len(x["target"]))[:k]
    ts = []
    for x in inputs:
        y = np.asarray(x["target"], float)
        if np.isnan(y).any():
            y = pd.Series(y).ffill().bfill().to_numpy()
        t0 = time.perf_counter()
        f = SCUM(season_length=max(1, m)).iterative_forecast(y, ds.prediction_length)
        ts.append(time.perf_counter() - t0)
    rows.append(dict(config=f"{name}/{term}", len=len(inputs[0]["target"]), season=m, h=ds.prediction_length,
                     sec_longest=max(ts)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(Path(__file__).parent / "pilot_timing.csv", index=False)
