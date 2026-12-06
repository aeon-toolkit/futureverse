"""Per-series M4 multi-step scores for the 761 long-M4 one-step series with the LSSH seasonal periods.

Daily and weekly series come from the rerun with periods 7 and 52 (m4-761-lsshperiods-8585c7bf);
hourly (24) and monthly (12) series already use the same periods as the one-step runs, so their
scores are taken from the standard runs. Writes results/aeon-8585c7bf/wind/m4_per_series_<f>_761lssh.csv,
used by make_wind_tables.py for Table 1.

    python paper/m4_761_lssh_periods.py
"""
from __future__ import annotations

import os
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "equivalence"), str(HERE)]
from wind_m4 import truth, score  # noqa: E402

RES = HERE.parent / "results/aeon-8585c7bf"
NEW = Path(os.environ.get("RESULTS", "/local/ajb2u23/Results/Forecasting")) / "m4-761-lsshperiods-8585c7bf"


def main():
    T = truth()
    ids = set(pd.read_csv(RES / "m4long-window/per_problem.csv").problem)
    import os
    for f in os.environ.get("FORECASTERS", "AutoARIMA AutoETS AutoTAR SETAR SCUM").split():
        old = pd.read_csv(RES / f"wind/m4_per_series_{f}.csv")
        old = old[old.id.isin(ids) & old.freq.isin(["hourly", "monthly"])]
        x = pd.read_csv(NEW / f"{f}.csv", usecols=["id", "split", "window", "status", "pred"])
        x = x[(x.split == "test") & (x.status == "ok")]
        rows = []
        for i, g in x.groupby("id"):
            F = {w: np.asarray(json.loads(p), float) for w, p in zip(g.window, g.pred)}
            if 0 not in F:
                continue
            t = T[i]
            ws, wm = score(F[0], t), score(np.median(np.stack(list(F.values())), axis=0), t)
            ns = score(t["naive2"], t)
            rows.append(dict(id=i, freq=t["freq"], whole_smape=ws[0], whole_mase=ws[1], wind_smape=wm[0],
                             wind_mase=wm[1], n_smape=ns[0], n_mase=ns[1]))
        out = pd.concat([old, pd.DataFrame(rows)])
        out.to_csv(RES / f"wind/m4_per_series_{f}_761lssh.csv", index=False)
        print(f, len(out), "series")


if __name__ == "__main__":
    main()
