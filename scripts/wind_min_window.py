import os
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, "paper"); from paper_collections import keep
R = os.path.expandvars("$RESULTS")
gm = lambda x: float(np.exp(np.log(x).mean()))
for bm in ["lssh99", "m4long"]:
    for f in ["AutoARIMA", "AutoCES", "AutoETS", "AutoTAR", "DOTM", "ARLongDiff"]:
        d = pd.read_csv(f"{R}/{bm}-window-resid-8585c7bf/{f}.csv",
                        usecols=["problem", "origin", "window", "n_train", "actual", "naive", "pred", "status"], low_memory=False)
        d = d[(d.origin >= 30) & (d.status == "ok") & d.problem.map(lambda p: keep(p, bm))]
        h = d[d.window == 0].set_index(["problem", "origin"]).n_train
        d = d[(d.window == 0) | (d.window.to_numpy() < h.reindex(pd.MultiIndex.from_frame(d[["problem", "origin"]])).to_numpy())]
        t = d.groupby(["problem", "origin"]).agg(actual=("actual", "first"), naive=("naive", "first"))
        nm = (t.actual - t.naive).abs().groupby("problem").sum()

        def rel(x):
            m = x.groupby(["problem", "origin"]).pred.median()
            return (m - t.actual).abs().groupby("problem").sum() / nm
        a = rel(d); b = rel(d[(d.window == 0) | (d.window >= 300)])
        ok = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b); a, b = a[ok], b[ok]
        r = np.log(b / a)
        print(f"{bm} {f:10s} n={len(a)} WIND {gm(a):.3f} min300 {gm(b):.3f} better/worse {(r<0).sum()}/{(r>0).sum()} p={wilcoxon(r).pvalue:.2g}", flush=True)
