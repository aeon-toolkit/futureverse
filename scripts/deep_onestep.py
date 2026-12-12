"""neuralforecast deep learners, rolling one step, refitted at every origin, each series separately: the
LSSH-98 deep-learning protocol (lssh98-deep-neuralforecast/defaults-standard-scaling/deep_clean.py),
fixed in advance, applied to another benchmark's series (<RESULTS>/<benchmark>-series.npz).

Configs as on LSSH-98: NBEATS and NHITS 1,000 steps, learning rate 1e-3; DLinear, NLinear and PatchTST
5,000 steps, 1e-4; TiDE 1,000 steps, 1e-3; TimesNet 1,000 steps, 1e-4 (all library defaults); standard scaling; seed 0; NBEATS with three identity stacks;
input_size = min(512, max(48, 4 * period), n // 4). Origins ``--origins`` (default 40..59, the STEW
test origins). Rows are appended per series, so a rerun resumes. Run in the wind-fm env.

``--fit-once``: fit each model once per series, on the history before the first origin, and forecast every
origin with those weights from the input window ending at that origin (``predict(df=...)``); output
``<model>_fit1<tag>_<shard>.csv``. Long M4 (``m4long``) is restricted to the paper's 423 series.

    CUDA_VISIBLE_DEVICES=0 python scripts/deep_onestep.py --benchmark giftsub --shard 0 --nshards 4
"""
import os
import argparse, logging, os, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
for n in ["pytorch_lightning", "lightning", "lightning.pytorch", "neuralforecast"]:
    logging.getLogger(n).setLevel(logging.ERROR)
from neuralforecast import NeuralForecast  # noqa: E402
from neuralforecast.models import DLinear, NBEATS, NHITS, NLinear, PatchTST, TiDE, TimesNet  # noqa: E402

RES = Path(os.path.expandvars("$RESULTS"))
DAILY_CYCLE = {24, 48, 96, 144, 288}   # periods of a daily cycle (as lssh99_window.py / stats_baselines.py)
CLS = {"NBEATS": NBEATS, "PatchTST": PatchTST, "NHITS": NHITS, "DLinear": DLinear, "NLinear": NLinear,
       "TiDE": TiDE, "TimesNet": TimesNet}
CFG = {"NBEATS": (1000, 1e-3), "NHITS": (1000, 1e-3), "DLinear": (5000, 1e-4), "NLinear": (5000, 1e-4),
       "PatchTST": (5000, 1e-4), "TiDE": (1000, 1e-3), "TimesNet": (1000, 1e-4)}
ap = argparse.ArgumentParser()
ap.add_argument("--benchmark", required=True)
ap.add_argument("--models", nargs="+", default=list(CLS))
ap.add_argument("--origins", type=int, nargs=2, default=[40, 60])
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--tag", default="", help="output <model><tag>_<shard>.csv, e.g. _o30 for origins 30..39 added to a 40..59 run")
ap.add_argument("--fit-once", action="store_true", help="fit once at the first origin, forecast all origins with it")
ap.add_argument("--long-input", action="store_true",
                help="input covers two of the longest seasonal cycles (7 m for a daily cycle): "
                     "min(2048, max(48, 4 m, 2 m_long), n // 2); results tagged L")
ap.add_argument("--problems", nargs="*", help="only these series (testing)")
args = ap.parse_args()
if args.fit_once:
    args.tag = "_fit1" + ("L" if args.long_input else "") + args.tag
out = RES / f"{args.benchmark}-deep"
data = dict(np.load(RES / f"{args.benchmark}-series.npz"))
per = pd.read_csv(out / "periods.csv").set_index("problem").period
if args.benchmark == "m4long":   # the paper's 423 long M4 series
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
    from paper_collections import keep
    data = {k: v for k, v in data.items() if keep(k, "m4long")}
probs = sorted(args.problems or data)[args.shard::args.nshards]


def make(model, p, n):
    m = int(per.get(p, 1))
    if args.long_input:   # two weeks for a daily cycle (as TBATS/DHR periods), else two longest cycles
        m_long = 7 * m if m in DAILY_CYCLE else m
        inp = int(min(2048, max(48, 4 * m, 2 * m_long), max(8, n // 2)))
    else:
        inp = int(min(512, max(48, 4 * m), max(8, n // 4)))
    steps, lr = CFG[model]
    kw = dict(h=1, input_size=inp, random_seed=0, max_steps=steps, learning_rate=lr, scaler_type="standard",
              enable_progress_bar=False, enable_model_summary=False, logger=False,
              accelerator="gpu" if torch.cuda.is_available() else "cpu", devices=1)
    if model == "PatchTST" and inp > 512:   # long input: about as many observations per batch as 1,024 windows
        kw["windows_batch_size"] = max(64, 1024 * 512 // inp)   # of 512 (the default batch runs out of GPU memory)
    if model == "NBEATS":
        kw["stack_types"] = ["identity"] * 3
    if model == "DLinear" and inp <= 25:
        kw["moving_avg_window"] = inp - 1 if (inp - 1) % 2 else inp - 2
    return CLS[model](**kw)


for model in args.models:
    path = out / f"{model}{args.tag}_{args.shard}.csv"
    done = set(pd.read_csv(path).problem) if path.exists() else set()
    t0 = time.time()
    for p in probs:
        if p in done:
            continue
        y, rows = data[p], []
        if args.fit_once:
            o0 = args.origins[0]
            ctx = y[: y.size - 60 + o0]
            nf = NeuralForecast(models=[make(model, p, ctx.size)], freq=1)
            nf.fit(pd.DataFrame({"unique_id": "s", "ds": np.arange(ctx.size), "y": ctx}))
            for o in range(*args.origins):
                c = y[: y.size - 60 + o]
                f = nf.predict(df=pd.DataFrame({"unique_id": "s", "ds": np.arange(c.size), "y": c}))
                rows.append((p, o, float(f.iloc[0, -1]), y[c.size], c[-1]))
        for o in ([] if args.fit_once else range(*args.origins)):
            ctx = y[: y.size - 60 + o]
            df = pd.DataFrame({"unique_id": "s", "ds": np.arange(ctx.size), "y": ctx})
            nf = NeuralForecast(models=[make(model, p, ctx.size)], freq=1)
            nf.fit(df)
            rows.append((p, o, float(nf.predict().iloc[0, -1]), y[ctx.size], ctx[-1]))
        pd.DataFrame(rows, columns=["problem", "origin", "pred", "actual", "naive"]).to_csv(
            path, mode="a", header=not path.exists(), index=False)
        print(model, args.shard, p, f"{time.time() - t0:.0f}s", flush=True)
    print("DONE", model, args.shard, f"{time.time() - t0:.0f}s", flush=True)
