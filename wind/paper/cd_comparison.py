"""Critical difference diagram for the Section 5.2 comparison on LSSH-98 (one step ahead).

Per-series relative MAE (MAE / naive MAE over the 30 test origins) for WIND-SCUM and the
agreed comparators, drawn with ``aeon.visualisation.plot_critical_difference`` using its
defaults (Wilcoxon signed-rank, Holm correction) at alpha = 0.05, with ``lower_better=True``
because the scores are errors. Methods whose forecasts are not (yet) available
are listed and left out; the diagram uses the series every included method has.

Sources: WIND-SCUM from the window runs; DrCIF, FreshPRINCE, XGBoost, Ridge and TimeCNN
from ~/Results/ForecastingResults/results_refit (refitted at every origin, on differences);
the recreated random forest and zero-shot Chronos-2 from scratch runs in ``--scratch``; N-BEATS and DLinear
(neuralforecast, library defaults plus standard scaling) from ``DEEP``.

    python paper/cd_comparison.py --scratch <dir> --out results/aeon-8585c7bf/wind/cd_lssh99.pdf
"""
from __future__ import annotations

import os

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from aeon.visualisation import plot_critical_difference  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" / "aeon-8585c7bf"
FR = Path(os.environ.get("FORECASTING_RESULTS", Path.home() / "Results/ForecastingResults")) / "results_refit"
CD_EXCLUDE = ["TimeCNN"]
DEEP = Path(os.environ.get("RESULTS", "/local/ajb2u23/Results/Forecasting")) / "lssh98-deep-neuralforecast/defaults-standard-scaling"
REFIT = {"DrCIF": "DDrCIFRegressor_refit", "FreshPRINCE": "d-FreshPRINCERegressor", "XGBoost": "d-xgboost",
         "Ridge": "d-Ridge", "TimeCNN": "d-TimeCNNRegressor"}


def truth():
    tr = pd.read_csv(f"{os.environ.get('RESULTS', '/local/ajb2u23/Results/Forecasting')}/lssh99-window-fitstats-8585c7bf/AutoETS.csv",
                     usecols=["problem", "origin", "window", "actual", "naive"])
    tr = tr[(tr.window == 0) & (tr.origin >= 30)].drop_duplicates(["problem", "origin"])
    tr["origin"] -= 30
    A = tr.pivot(index="problem", columns="origin", values="actual")
    nm = (A - tr.pivot(index="problem", columns="origin", values="naive")).abs().mean(axis=1)
    return A, nm[nm > 0]


def rel_from_preds(P: pd.DataFrame, A, nm) -> pd.Series:
    """P: problems x 30 origins of point forecasts."""
    P = P.reindex(index=nm.index, columns=range(30))
    ok = P.notna().all(axis=1)
    return ((P[ok] - A.loc[ok[ok].index]).abs().mean(axis=1) / nm[ok]).rename(None)


def from_long(df, A, nm):
    return rel_from_preds(df.pivot_table(index="problem", columns="origin", values="pred"), A, nm)


def refit(m, A, nm):
    rel = {}
    for p in nm.index:
        f = FR / m / "Predictions" / p / "testResample0.csv"
        if f.exists():
            a = np.loadtxt(f, delimiter=",", skiprows=3, ndmin=2)
            if len(a) == 30 and np.allclose(a[:, 0], A.loc[p].to_numpy()):
                rel[p] = np.mean(np.abs(a[:, 1] - a[:, 0])) / nm[p]
    return pd.Series(rel)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--table", type=Path, help="write the Section 5.2 table here")
    args = ap.parse_args()
    S = args.scratch
    A, nm = truth()
    w = pd.read_csv(RES / "lssh99-window-all/per_problem.csv")
    sc = w[w.forecaster == "SCUM"].set_index("problem")
    scores, missing = {"WIND-SCUM": sc["median"], "SCUM (whole series)": sc["full"]}, []
    for lab, m in REFIT.items():
        scores[lab] = refit(m, A, nm)
    if (S / "rf_diff_lssh.csv").exists():
        scores["Random forest"] = from_long(pd.read_csv(S / "rf_diff_lssh.csv"), A, nm)
    elif (S / "random_forest_rel.csv").exists():  # per-series relative MAE kept from the original run
        scores["Random forest"] = pd.read_csv(S / "random_forest_rel.csv", index_col=0).rel_mae
    else:
        missing.append("Random forest (recreated)")
    # deep learning: neuralforecast N-BEATS and DLinear, library defaults plus standard scaling (no setting chosen
    # on test or validation errors); see lssh98-deep-neuralforecast/defaults-standard-scaling/README.txt
    for lab, m in [("N-BEATS", "NBEATS"), ("DLinear", "DLinear")]:
        f = DEEP / f"{m}.csv"
        if f.exists():
            scores[lab] = from_long(pd.read_csv(f), A, nm)
        else:
            missing.append(lab)
    for lab, f in [("Chronos-2", "fm_chronos2.npz")]:  # TiRex and fine-tuned Chronos-2 left out (paper decisions)
        if (S / f).exists():
            z = np.load(S / f)
            scores[lab] = rel_from_preds(pd.DataFrame(z["pred"], index=z["probs"], columns=range(30)), A, nm)
        else:
            missing.append(lab)
    d = pd.DataFrame(scores).replace([np.inf, -np.inf], np.nan).dropna()
    d["Naive"] = 1.0   # the baseline: relative MAE is 1 on every series by definition
    d = d[(d > 0).all(axis=1)]
    print(f"{len(d)} series with every included method; missing: {', '.join(missing) or 'none'}")
    cd = d.drop(columns=[c for c in CD_EXCLUDE if c in d])   # in the table, not in the diagram
    fig, ax = plot_critical_difference(cd.to_numpy(), list(cd.columns), lower_better=True, alpha=0.05)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), bbox_inches="tight", dpi=150)
    d.to_csv(args.out.with_suffix(".csv"))
    print("wrote", args.out)
    if args.table:
        table(d, args.table)


ORDER = [("WIND-SCUM", "statistical"), ("SCUM (whole series)", "statistical"), ("DrCIF", "machine learning"), ("FreshPRINCE", "machine learning"),
         ("XGBoost", "machine learning"), ("Ridge", "machine learning"), ("Random forest", "machine learning"),
         ("TimeCNN", "deep learning"), ("N-BEATS", "deep learning"), ("DLinear", "deep learning"),
         ("Chronos-2", "foundation"), ("Naive", "baseline")]
LEAK = ("m4_", "pedestrian", "london_smart", "electricity_hourly", "kdd_cup", "solar_10", "wind_farms")


def table(d: pd.DataFrame, path: Path) -> None:
    """Section 5.2 table; methods not yet run are rows of *."""
    from scipy.stats import rankdata, wilcoxon
    g = lambda x: float(np.exp(np.log(x).mean()))  # noqa: E731
    ranks = pd.DataFrame(np.vstack([rankdata(r) for r in d.to_numpy()]), index=d.index, columns=d.columns)
    wins = (ranks == 1).sum()
    leak = pd.Series([p.startswith(LEAK) for p in d.index], index=d.index)
    base = d["WIND-SCUM"]
    lines = []
    for name, kind in ORDER:
        if name not in d:
            lines.append(f"{name} & {kind} & " + " & ".join(["*"] * 6) + r" \\")
            continue
        x = d[name]
        if name == "WIND-SCUM":
            vs = "--"
        else:
            r = np.log(base / x)
            vs = f"{int((r < 0).sum())}/{int((r > 0).sum())}" + ("$^*$" if wilcoxon(r).pvalue < 0.05 else "")
        naive_col = "--" if name == "Naive" else str(int((x < 1).sum()))
        lines.append(f"{name} & {kind} & {g(x):.3f} & {x.median():.3f} & {ranks[name].mean():.2f} & {int(wins[name])} & "
                     f"{naive_col} & {vs} \\\\")
    head = r"""\begin{tabular}{llcccccc}
\toprule
 & & \multicolumn{2}{c}{Relative MAE} & Average & & Better & WIND-SCUM \\
\cmidrule(lr){3-4}
Forecaster & Type & geo.\ mean & median & rank & Wins & than naive & better/worse \\
\midrule
"""
    body = head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    path.write_text(f"% generated by paper/cd_comparison.py ({len(d)} series; * = not yet run); do not edit\n" + body)
    print(body)


if __name__ == "__main__":
    main()
