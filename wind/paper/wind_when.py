"""When does WIND help SAIL? Exploratory analysis for Section 7 (sec:abl-when).

1. Series properties, computed on the history before the first test origin only, against the per-series gain
   of WIND-SAIL over SAIL on the whole series (log ratio of relative MAE / RMSE, test origins 30..59, from
   cd_all.py's per-series scores). Main property, the change in autocorrelation: with y_1..y_T the
   observations before the first test origin (T = n - 30; the target at origin o is y[n - 60 + o]) and
   d = diff(y) (length T - 1), split d at c = floor(0.8 (T - 1)) into d[:c] and d[c:]; for each segment the
   lag-1 sample autocorrelation r = sum (d_t - m)(d_{t-1} - m) / sum (d_t - m)^2 with m the segment's own mean
   (r = 0 for a constant segment: one GIFT-Eval series); change = |r2 - r1|. The Fisher z-test (a heuristic:
   its variance assumes independent pairs) is z = (atanh r2 - atanh r1) / sqrt(1/(c-3) + 1/(T-1-c-3)),
   two-sided normal p. Table wind_when_terciles.tex:
   geometric mean ratio WIND-SAIL / SAIL (whole) within terciles of that change (cut points pooled over the
   701 series). Spearman correlations of all candidate properties are printed.
2. Rules that choose, once per series and before the test period, between WIND-SAIL and SAIL (whole):
   - validation: the lower MAE over the 30 validation origins (0..29), from scripts/sail_all_origins.py;
   - test: WIND if a Fisher z-test of the autocorrelation change has p < 0.05;
   - held-out threshold: WIND if the change exceeds a threshold chosen on the other three collections
     (minimising their geometric mean test relative MAE: it uses other collections' test errors).
   The first two use only each series' observations before the first test origin. Ties in validation MAE
   (one series, both zero) go to SAIL on the whole series. Verified independently by
   scripts/verify_wind_when.py and verify_wind_when_timing.py (statsmodels acf and Holm, scores rebuilt from the raw forecasts).
   Table wind_when_rules.tex.

    python paper/wind_when.py     # needs cd_all.py output and scripts/sail_all_origins.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
SCORES = HERE.parent / "results" / "aeon-8585c7bf"
RES = Path(os.environ.get("RESULTS", "/local/ajb2u23/Results/Forecasting"))
TAB = Path(os.environ.get("WIND_PAPER", Path.home() / "Papers" / "ijf-wind")) / "tables"
BMS = [("lssh99", "LSSH-98", "lssh98"), ("m4long", "Long M4", "m4long"),
       ("giftsub", "GIFT-Eval", "giftsub"), ("fevsub", "fev-bench", "fevsub")]
W, WH = "WIND-SAIL", "SAIL (whole series)"


def ac1(x):
    x = x - x.mean()
    return (x[1:] * x[:-1]).sum() / ((x * x).sum() + 1e-12)


def properties(y, m):
    dy, s = np.diff(y), np.std(y) + 1e-12
    c, cy = int(0.8 * len(dy)), int(0.8 * len(y))
    a1, a2 = ac1(dy[:c]), ac1(dy[c:])
    z = (np.arctanh(np.clip(a2, -.999, .999)) - np.arctanh(np.clip(a1, -.999, .999))) / np.sqrt(
        1 / (c - 3) + 1 / (len(dy) - c - 3))
    f = dict(ac_change=abs(a2 - a1), ac_p=2 * norm.sf(abs(z)), log_length=np.log(len(y)),
             level_shift=abs(np.median(y[cy:]) - np.median(y[:cy])) / s,
             vol_change=abs(np.log((np.std(dy[c:]) + 1e-12) / (np.std(dy[:c]) + 1e-12))), seas_drift=np.nan)
    if m > 1 and len(y) >= 10 * m:
        a, b = y[:cy], y[cy:]
        a = a[len(a) - len(a) // m * m:].reshape(-1, m)
        b = b[:len(b) // m * m].reshape(-1, m)
        pa, pb = a.mean(0) - a.mean(), b.mean(0) - b.mean()
        if pa.std() > 0 and pb.std() > 0:
            f["seas_drift"] = 1 - np.corrcoef(pa, pb)[0, 1]
    return f


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o])
    out = np.empty_like(p)
    out[o] = np.minimum(adj, 1)
    return out


def wil(d):
    d = d[d != 0]
    return wilcoxon(d).pvalue if len(d) > 5 else 1.0


def gm(x):
    return float(np.exp(np.log(x).mean()))


def main():
    sc = {m: pd.read_csv(SCORES / f"cd_all_{m}.csv", index_col=0) for m in ["mae", "rmse"]}
    rows = []
    for bm, _, npz in BMS:
        z = np.load(RES / f"{npz}-series.npz")
        per = pd.read_csv(RES / f"{npz}-deep" / "periods.csv").set_index("problem").period
        f = pd.read_csv(RES / "cd-forecasts" / bm / "sail_all_origins.csv")
        f["ae"], f["nae"] = (f.pred - f.actual).abs(), (f.naive - f.actual).abs()
        f = f.groupby(["problem", "level1", f.origin >= 30])[["ae", "nae"]].sum()
        for key in sc["mae"].index[sc["mae"].index.str.startswith(bm + "/")]:
            p = key.split("/", 1)[1]
            y = np.asarray(z[p], float)
            r = dict(key=key, bm=bm, **properties(y[:len(y) - 30], int(per.get(p, 1))))
            for lvl in ["wind", "whole"]:
                r[f"val_{lvl}"] = f.loc[(p, lvl, False), "ae"]     # same denominator: compare raw MAE
                r[f"test_{lvl}"] = f.loc[(p, lvl, True), "ae"] / f.loc[(p, lvl, True), "nae"]
            for m in sc:
                r[f"g_{m}"] = np.log(sc[m].loc[key, W] / sc[m].loc[key, WH])
            rows.append(r)
    T = pd.DataFrame(rows).set_index("key")
    assert np.allclose(np.log(T.test_wind / T.test_whole), T.g_mae), "rules forecasts disagree with cd_all"

    print("Spearman rho, property vs log(WIND-SAIL / SAIL whole); pooled, then within each collection")
    for x in ["ac_change", "vol_change", "seas_drift", "level_shift", "log_length"]:
        for g in ["g_mae", "g_rmse"]:
            s = T[[x, g, "bm"]].dropna()
            print(f"  {x:12s} {g:6s} pooled {spearmanr(s[x], s[g])[0]:+.3f} (p {spearmanr(s[x], s[g])[1]:.1g}) "
                  + " ".join(f"{b}:{spearmanr(t[x], t[g])[0]:+.2f}" for b, t in s.groupby("bm")))

    q = T.ac_change.quantile([1 / 3, 2 / 3]).to_numpy()
    T["tercile"] = np.where(T.ac_change <= q[0], 0, np.where(T.ac_change > q[1], 2, 1))
    lines = ["% generated by paper/wind_when.py; do not edit", r"\begin{tabular}{lrcrcrc}", r"\toprule",
             r" & \multicolumn{2}{c}{Low change} & \multicolumn{2}{c}{Middle} & \multicolumn{2}{c}{High change} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Collection & $n$ & ratio & $n$ & ratio & $n$ & ratio \\", r"\midrule"]
    groups = [(lab, T[T.bm == bm], "g_mae") for bm, lab, _ in BMS] + [("All, relative MAE", T, "g_mae"),
                                                                      ("All, relative RMSE", T, "g_rmse")]
    for lab, s, g in groups:
        if lab.startswith("All, relative MAE"):
            lines.append(r"\midrule")
        ts = [s[s.tercile == k][g] for k in range(3)]
        p = holm([wil(t.to_numpy()) for t in ts])
        lines.append(lab + " & " + " & ".join(
            f"{len(t)} & {np.exp(t.mean()):.3f}{'$^*$' if pk < 0.05 else ''}" for t, pk in zip(ts, p)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "wind_when_terciles.tex").write_text("\n".join(lines) + "\n")
    print(f"tercile cut points of the autocorrelation change: {q.round(3)}")

    pick = lambda use: np.where(use, T.test_wind, T.test_whole)  # noqa: E731
    T["validation"] = pick(T.val_wind < T.val_whole)
    T["ztest"] = pick(T.ac_p < 0.05)
    thr = {}
    for bm, _, _ in BMS:
        o = T[T.bm != bm]
        cands = np.quantile(o.ac_change, np.linspace(0, 1, 51))
        thr[bm] = cands[int(np.argmin([np.log(np.where(o.ac_change > c, o.test_wind, o.test_whole)).mean()
                                       for c in cands]))]
    T["heldout"] = pick(T.ac_change > T.bm.map(thr))
    print("held-out thresholds", {b: round(v, 3) for b, v in thr.items()})
    print("share of series given WIND: validation", round((T.val_wind < T.val_whole).mean(), 2),
          "z-test", round((T.ac_p < 0.05).mean(), 2))
    rules = [("validation", "Select on validation origins"), ("ztest", "Autocorrelation change test"),
             ("heldout", "Held-out threshold")]
    cols = [(lab, T[T.bm == bm]) for bm, lab, _ in BMS] + [("All", T)]
    lines = ["% generated by paper/wind_when.py; do not edit", r"\begin{tabular}{l" + "c" * len(cols) + "}",
             r"\toprule", "Variant & " + " & ".join(c for c, _ in cols) + r" \\", r"\midrule"]
    marks = {}
    for c, s in cols:
        p = holm([wil(np.log(s[r].to_numpy()) - np.log(s[b].to_numpy()))
                  for r, _ in rules for b in ["test_wind", "test_whole"]])
        for i, (r, _) in enumerate(rules):
            marks[c, r] = ("$^*$" if p[2 * i] < 0.05 else "") + ("$^\\dagger$" if p[2 * i + 1] < 0.05 else "")
    for key, lab in [("test_wind", "WIND-SAIL (always WIND)"), ("test_whole", "SAIL, whole series (never WIND)")]:
        lines.append(lab + " & " + " & ".join(f"{gm(s[key]):.3f}" for _, s in cols) + r" \\")
    lines.append(r"\midrule")
    for r, lab in rules:
        lines.append(lab + " & " + " & ".join(f"{gm(s[r]):.3f}{marks[c, r]}" for c, s in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "wind_when_rules.tex").write_text("\n".join(lines) + "\n")
    for c, s in cols:
        print(f"  {c:10s} n={len(s):3d} " + " ".join(f"{r}:{gm(s[r]):.3f}" for r in
                                                       ["test_wind", "test_whole", "validation", "ztest", "heldout"]))


if __name__ == "__main__":
    main()
