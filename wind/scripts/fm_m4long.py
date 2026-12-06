"""Zero-shot foundation models (horizon.foundation) on the 761 long M4 series (or ``--benchmark``), rolling one step at test
origins 30..59 (cut = n - 60 + origin), batched over the series at each origin; then scored against SCUM
and WIND-SCUM as m4long_ml_score.py. Run in the model's env, e.g.

    /local/ajb2u23/venvs/horizon-moirai/bin/python scripts/fm_m4long.py moirai --device cpu
"""
import argparse
import json
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = Path("/local/ajb2u23/Results/Forecasting")
HERE = Path(__file__).parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["moirai", "chronos2", "tirex"])
ap.add_argument("--device", default=None)
ap.add_argument("--benchmark", choices=["m4long", "giftsub", "elecd", "fevsub"], default="m4long",
                help="series from <RESULTS>/<benchmark>-series.npz; scored here only for m4long")
ap.add_argument("--out", type=Path)
args = ap.parse_args()
args.out = args.out or RES / f"{args.benchmark}-fm"
from horizon import foundation as fm  # noqa: E402

f = {"moirai": fm.MoiraiForecaster, "chronos2": fm.Chronos2Forecaster, "tirex": fm.TiRexForecaster}[
    args.model](device=args.device)
S = dict(np.load(RES / f"{args.benchmark}-series.npz"))
probs = sorted(S)
args.out.mkdir(parents=True, exist_ok=True)
t0, rows = time.time(), []
for o in range(30, 60):
    pred = f.predict_batch([S[p][: S[p].size - 60 + o] for p in probs], 1)[:, 0]
    for p, pr in zip(probs, pred):
        c = S[p].size - 60 + o
        rows.append((p, o, float(pr), S[p][c], S[p][c - 1]))
    print(args.model, "origin", o, f"{time.time() - t0:.0f}s", flush=True)
d = pd.DataFrame(rows, columns=["problem", "origin", "pred", "actual", "naive"])
d.to_csv(args.out / f"{args.model}.csv", index=False)
vers = {}
for k in ("aeon", "torch", "uni2ts", "chronos-forecasting", "tirex-ts"):
    try:
        vers[k] = metadata.version(k)
    except metadata.PackageNotFoundError:
        pass
(args.out / f"{args.model}.run_info.json").write_text(json.dumps(dict(
    params=f.get_params(), device=f.device_, packages=vers, python=sys.executable,
    seconds=round(time.time() - t0, 1)), indent=2, default=str))
assert np.isfinite(d.pred).all() and len(d) == len(probs) * 30
if args.benchmark != "m4long":
    sys.exit(0)
g = d.assign(e=(d.pred - d.actual).abs(), n=(d.naive - d.actual).abs()).groupby("problem")
rel = g.e.mean() / g.n.mean()
ref = pd.read_csv(HERE / "results/aeon-8585c7bf/m4long-window/per_problem.csv")
ref = ref[ref.forecaster == "SCUM"].set_index("problem")
T = pd.DataFrame({"SCUM": ref["full"], "WIND-SCUM": ref["median"], args.model: rel}).loc[probs]
fr = T.index.str[0]
gm = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
x = np.log(T["WIND-SCUM"] / T[args.model])
o = HERE / "results/aeon-8585c7bf/m4long-fm"
o.mkdir(parents=True, exist_ok=True)
T.to_csv(o / f"{args.model}_per_problem.csv")
pd.DataFrame({c: {**{q: gm(T[c][fr == q]) for q in "HDWM"}, "all": gm(T[c])} for c in T}).T.assign(
    wind_better=[np.nan, np.nan, int((x < 0).sum())], wind_worse=[np.nan, np.nan, int((x > 0).sum())],
    p=[np.nan, np.nan, wilcoxon(x).pvalue]).round(4).to_csv(o / f"{args.model}_summary.csv")
print({c: {**{q: round(gm(T[c][fr == q]), 3) for q in "HDWM"}, "all": round(gm(T[c]), 3)} for c in T})
print(f"WIND-SCUM better {(x < 0).sum()} worse {(x > 0).sum()} p={wilcoxon(x).pvalue:.2g}")
