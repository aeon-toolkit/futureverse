"""Independent checks: series/origin alignment, data availability before the first test origin, member coverage."""
import numpy as np, pandas as pd
R="/local/ajb2u23/Results/Forecasting"
W="/home/ajb2u23/Code/aeon-forecasting/local/windows/results/aeon-8585c7bf"
keys=pd.read_csv(f"{W}/cd_all_mae.csv",index_col=0).index
NPZ={"lssh99":"lssh98","m4long":"m4long","giftsub":"giftsub","fevsub":"fevsub"}
STORE={"lssh99":"lssh99-window-resid-8585c7bf","m4long":"m4long-window-resid-8585c7bf",
       "giftsub":"giftsub-window-resid-8585c7bf","fevsub":"fevsub-window-resid-8585c7bf"}
POOL=["AutoARIMA","AutoCES","AutoETS","AutoTAR","DOTM","ARLongDiff"]
for bm,nz in NPZ.items():
    ks=[k.split("/",1)[1] for k in keys if k.startswith(bm+"/")]
    z=np.load(f"{R}/{nz}-series.npz")
    f=pd.read_csv(f"{R}/cd-forecasts/{bm}/sail_all_origins.csv"); f=f[f.problem.isin(ks)&(f.level1=="wind")]
    bad=0; nan=0; mism=[]
    for p,g in f.groupby("problem"):
        y=np.asarray(z[p],float); n=len(y); nan+=np.isnan(y).any()
        g=g.sort_values("origin")
        if not np.allclose(g.actual.to_numpy(), y[n-60+g.origin.to_numpy()], rtol=1e-9, atol=1e-9): mism.append(p)
        # naive forecast at origin o must be y[n-61+o] (last observation before the target)
        if not np.allclose(g.naive.to_numpy(), y[n-61+g.origin.to_numpy()], rtol=1e-9, atol=1e-9): bad+=1
    print(f"{bm}: {len(ks)} series; actual==y[n-60+o] fails on {len(mism)} {mism[:3]}; naive==y[n-61+o] fails on {bad}; series with NaN {nan}")
    # every member, both level1 variants, has a forecast at every origin 0..59 for every series
    for m in POOL:
        d=pd.read_csv(f"{R}/{STORE[bm]}/{m}.csv",usecols=["problem","origin","window","pred","status","n_train"] if m!="__" else None)
        d=d[d.problem.isin(ks)]
        ok=d[(d.status=="ok")&np.isfinite(d.pred)]
        whole=ok[ok.window==0].groupby("problem").origin.nunique()
        wind=ok.groupby(["problem","origin"]).window.nunique().groupby("problem").min()
        # n_train of the whole-series fit equals n-60+origin: the fit sees only data before the target
        nt=d[d.window==0].drop_duplicates(["problem","origin"])
        lens={p:len(z[p]) for p in ks}
        ntbad=(nt.n_train.to_numpy()!=np.array([lens[p]-60+o for p,o in zip(nt.problem,nt.origin)])).sum()
        print(f"   {m:10s} whole fits: series with <60 origins {int((whole.reindex(ks).fillna(0)<60).sum())}; "
              f"min windows per (series,origin) {int(wind.min())}; whole-fit n_train != n-60+o: {ntbad}; "
              f"validation-origin failures {int(((d.origin<30)&(d.status!='ok')).sum())}, test {int(((d.origin>=30)&(d.status!='ok')).sum())}")
