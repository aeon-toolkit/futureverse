"""Section 5.2 M4 paragraph: WIND-SCUM against the ForecastingResults M4 runs on the 761 long-M4 series,
M4 horizons, relative MAE against the naive forecast over the whole horizon (MASE / naive MASE), geometric
mean over series, with WIND-SCUM better/worse and a Wilcoxon test per method.

WIND-SCUM and SCUM: our runs (one-step seasonal periods; m4_per_series_SCUM_761lssh.csv).
Others: ~/Results/ForecastingResults/results_m4 (standard M4 protocol, M4 seasonal periods), per-series scores
in m4_ml_per_series.csv.gz (paper/m4_ml_comparison.py).

    python paper/m4_761_comparison.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_wind_tables import naive_mase, RES  # noqa: E402


def main():
    nm = naive_mase()
    g = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
    ids = set(pd.read_csv(RES / "m4long-window/per_problem.csv").problem)
    w = pd.read_csv(RES / "wind/m4_per_series_SCUM_761lssh.csv")
    w = w[w.id.isin(ids)].set_index("id")
    base, whole = w.wind_mase / w.index.map(nm), w.whole_mase / w.index.map(nm)
    rows = [dict(method="WIND-SCUM (ours)", series=len(base), rel_mae=g(base)),
            dict(method="SCUM whole series (ours)", series=len(whole), rel_mae=g(whole))]
    p = pd.read_csv(RES / "wind/m4_ml_per_series.csv.gz")
    p = p[p.id.isin(ids) & ~p.method.str.contains("WIND|whole series")]
    for m, x in p.groupby("method"):
        x = (x.set_index("id").mase / x.set_index("id").index.map(nm))
        x = x[(x > 0) & np.isfinite(x)]
        if len(x) < 700:
            continue
        k = x.index.intersection(base.index)
        r = np.log(base[k] / x[k])
        rows.append(dict(method=m, series=len(x), rel_mae=g(x), wind_scum_better=int((r < 0).sum()),
                         wind_scum_worse=int((r > 0).sum()), p=wilcoxon(r).pvalue))
    t = pd.DataFrame(rows).sort_values("rel_mae")
    t.to_csv(RES / "wind/m4_761_comparison.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
