"""Zero-shot TimesFM-2.5, TimesFM-3, Toto, Toto-2.0 and Timestral, rolling one step at test origins 30..59 (cut = n - 60 + origin), batched
over the series at each origin, on LSSH-98 (lssh98), the 761 long M4 series (m4long) or GIFT sub-daily
(giftsub). Same output as fm_m4long.py: <RESULTS>/<store>/<model>.csv with problem, origin, pred, actual,
naive (store lssh99-fm for lssh98, else <benchmark>-fm).

- timesfm: google/timesfm-2.5-200m-pytorch (timesfm 3.0.2), point forecast (the median), max_context 8192
  (as Chronos-2's default context), normalize_inputs, the README's other ForecastConfig settings;
- toto: Datadog/Toto-Open-Base-1.0 (toto-ts 0.2.0), the median of 256 samples (drawn 64 at a time), last
  4,096 points (its training context), 4 series per batch, contexts of equal length only (no padding);
- timesfm3: google/timesfm-3.0-pytorch (timesfm 3.0.2, TimesFM3Forecaster), point forecast, last 8,192 points,
  library defaults otherwise;
- toto2: Datadog/Toto-2.0-2.5B (toto-models), the 0.5 quantile, last 4,096 points, left-padded with the mask
  false, library defaults otherwise;
- timestral: mistralai/Timestral-209M (timestral 1.0.0), the median, last 8,192 points, left-padded with NaN
  (missing), library defaults otherwise.

Run in its own env (/local/ajb2u23/venvs/horizon-timesfm for timesfm and timesfm3, horizon-toto,
horizon-toto2 or horizon-timestral):

    CUDA_VISIBLE_DEVICES=0 python scripts/fm_extra.py timesfm --benchmark giftsub
"""
import argparse
import json
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RES = Path("/local/ajb2u23/Results/Forecasting")
ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["timesfm", "toto", "timesfm3", "toto2", "timestral"])
ap.add_argument("--benchmark", choices=["lssh98", "m4long", "giftsub", "fevsub"], required=True)
ap.add_argument("--batch", type=int, help="series per batch (default: 64 for timesfm, 4 for toto)")
args = ap.parse_args()
args.batch = args.batch or {"timesfm": 64, "toto": 4, "timesfm3": 64, "toto2": 8, "timestral": 32}[args.model]
S = dict(np.load(RES / f"{args.benchmark}-series.npz"))
probs = sorted(S)
out = RES / ("lssh99-fm" if args.benchmark == "lssh98" else f"{args.benchmark}-fm")
out.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

if args.model == "timesfm":
    import timesfm

    CTX = 8192
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    m.compile(timesfm.ForecastConfig(max_context=CTX, max_horizon=128, normalize_inputs=True,
                                     use_continuous_quantile_head=True, force_flip_invariance=True,
                                     infer_is_positive=False, fix_quantile_crossing=True))
    params = dict(model="google/timesfm-2.5-200m-pytorch", max_context=CTX, normalize_inputs=True,
                  infer_is_positive=False)

    def predict(ctxs):
        point, _ = m.forecast(horizon=1, inputs=[c[-CTX:].astype(np.float32) for c in ctxs])
        return np.asarray(point)[:, 0]
elif args.model == "timesfm3":
    import timesfm

    CTX = 8192
    m = timesfm.TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device=dev)
    params = dict(model="google/timesfm-3.0-pytorch", context=CTX)

    def predict(ctxs):
        outs = m.predict_batch([c[-CTX:].astype(np.float32) for c in ctxs], horizon=1)
        return np.array([float(np.ravel(o.forecast)[0]) for o in outs])
elif args.model == "toto2":
    from toto2 import Toto2Model

    CTX = 4096
    m = Toto2Model.from_pretrained("Datadog/Toto-2.0-2.5B").to(dev).eval()
    params = dict(model="Datadog/Toto-2.0-2.5B", context=CTX, point="0.5 quantile")

    def predict(ctxs):
        ctxs = [c[-CTX:] for c in ctxs]
        L = -(-max(c.size for c in ctxs) // 32) * 32      # a whole number of 32-point patches
        x = np.zeros((len(ctxs), 1, L), np.float32)
        mask = np.zeros((len(ctxs), 1, L), bool)
        for i, c in enumerate(ctxs):
            x[i, 0, L - c.size:] = c
            mask[i, 0, L - c.size:] = True
        inp = {"target": torch.tensor(x, device=dev), "target_mask": torch.tensor(mask, device=dev),
               "series_ids": torch.zeros((len(ctxs), 1), dtype=torch.long, device=dev)}
        with torch.inference_mode():
            q = m.forecast(inp, horizon=1, has_missing_values=bool((~mask).any()))
        return q[4, :, 0, 0].float().cpu().numpy()
elif args.model == "timestral":
    from timestral import TimestralForecaster

    CTX = 8192
    m = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device=dev)
    params = dict(model="mistralai/Timestral-209M", context=CTX, point="median")

    def predict(ctxs):
        ctxs = [c[-CTX:] for c in ctxs]
        L = max(c.size for c in ctxs)
        x = np.full((len(ctxs), L), np.nan, np.float32)
        for i, c in enumerate(ctxs):
            x[i, L - c.size:] = c
        f = m.forecast(x, prediction_length=1)
        return np.asarray(torch.as_tensor(f.median).float().cpu()).reshape(len(ctxs), -1)[:, 0]
else:
    from toto.data.util.dataset import MaskedTimeseries
    from toto.inference.forecaster import TotoForecaster
    from toto.model.toto import Toto

    CTX, NS = 4096, 256
    toto = Toto.from_pretrained("Datadog/Toto-Open-Base-1.0").to(dev)
    toto.eval()
    fc = TotoForecaster(toto.model)
    params = dict(model="Datadog/Toto-Open-Base-1.0", context=CTX, num_samples=NS, point="median")

    def predict(ctxs):
        ctxs = [c[-CTX:] for c in ctxs]
        L = max(c.size for c in ctxs)
        x = np.zeros((len(ctxs), 1, L), np.float32)
        mask = np.zeros((len(ctxs), 1, L), bool)
        for i, c in enumerate(ctxs):
            x[i, 0, L - c.size:] = c
            mask[i, 0, L - c.size:] = True
            x[i, 0, : L - c.size] = c[0]          # padded values are masked; avoid zeros in scaling
        inp = MaskedTimeseries(series=torch.tensor(x, device=dev), padding_mask=torch.tensor(mask, device=dev),
                               id_mask=torch.zeros((len(ctxs), 1, 1), dtype=torch.int, device=dev),
                               timestamp_seconds=torch.zeros((len(ctxs), 1, L), dtype=torch.int, device=dev),
                               time_interval_seconds=torch.ones((len(ctxs), 1), dtype=torch.int, device=dev))
        with torch.inference_mode():
            f = fc.forecast(inp, prediction_length=1, num_samples=NS, samples_per_batch=64)
        return f.median[:, 0, 0].float().cpu().numpy()

t0, rows = time.time(), []
for o in range(30, 60):
    ctxs = [S[p][: S[p].size - 60 + o].astype(float) for p in probs]
    if args.model == "toto":
        # batch only contexts of equal length: left-padding with the mask false corrupts Toto-1.0's
        # forecasts for the shorter series in a batch (relative MAE up to 1000x on short M4 series)
        pred = np.empty(len(ctxs))
        L = np.array([min(c.size, CTX) for c in ctxs])
        for ell in np.unique(L):
            idx = np.flatnonzero(L == ell)
            for i in range(0, idx.size, args.batch):
                pred[idx[i: i + args.batch]] = predict([ctxs[j] for j in idx[i: i + args.batch]])
    else:
        pred = np.concatenate([predict(ctxs[i: i + args.batch]) for i in range(0, len(ctxs), args.batch)])
    for p, c, pr in zip(probs, ctxs, pred):
        rows.append((p, o, float(pr), S[p][c.size], c[-1]))
    print(args.model, args.benchmark, "origin", o, f"{time.time() - t0:.0f}s", flush=True)
d = pd.DataFrame(rows, columns=["problem", "origin", "pred", "actual", "naive"])
assert np.isfinite(d.pred).all() and len(d) == len(probs) * 30
d.to_csv(out / f"{args.model}.csv", index=False)
vers = {}
for k in ("timesfm", "toto-ts", "toto-models", "timestral", "torch"):
    try:
        vers[k] = metadata.version(k)
    except metadata.PackageNotFoundError:
        pass
(out / f"{args.model}.run_info.json").write_text(json.dumps(dict(
    params=params, device=dev, packages=vers, python=sys.executable, benchmark=args.benchmark,
    seconds=round(time.time() - t0, 1)), indent=2, default=str))
print("done", args.model, args.benchmark, f"{time.time() - t0:.0f}s")
