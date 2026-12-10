"""Independent recomputation of Section 7.5 / 6.4 numbers (does not import wind_when.py)."""
import numpy as np, pandas as pd, re
from scipy import stats
from statsmodels.tsa.stattools import acf
from statsmodels.stats.multitest import multipletests
R="/local/ajb2u23/Results/Forecasting"; P="/home/ajb2u23/Papers/ijf-wind/tables"
NPZ={"lssh99":"lssh98","m4long":"m4long","giftsub":"giftsub","fevsub":"fevsub"}
LAB={"lssh99":"LSSH-98","m4long":"Long M4","giftsub":"GIFT-Eval","fevsub":"fev-bench"}
rows=[]
for bm,nz in NPZ.items():
    z=np.load(f"{R}/{nz}-series.npz")
    f=pd.read_csv(f"{R}/cd-forecasts/{bm}/sail_all_origins.csv")
    # restrict to the 701: series in the saved CD test forecasts
    import sys; sys.path.insert(0,"/home/ajb2u23/Code/aeon-forecasting/local/windows/paper"); from paper_collections import keep
    ks=set(pd.read_csv(f"{R}/cd-forecasts/{bm}/SAIL-6/forecasts_windows_from30.csv").problem); ks0=len(ks); ks={p for p in ks if keep(p,bm)}; print(bm,ks0,"->",len(ks))
    for (p),g in f[f.problem.isin(ks)].groupby("problem"):
        r={"bm":bm,"p":p}
        for lvl in ["wind","whole"]:
            h=g[g.level1==lvl].set_index("origin").sort_index()
            e=h.pred-h.actual; ne=h.naive-h.actual; t=h.index>=30; v=~t
            r[f"mae_{lvl}"]=e[t].abs().sum()/ne[t].abs().sum()
            r[f"rmse_{lvl}"]=np.sqrt((e[t]**2).sum()/(ne[t]**2).sum())
            r[f"val_{lvl}"]=e[v].abs().mean()
        y=np.asarray(z[p],float)[:-30]; d=np.diff(y); c=int(0.8*len(d))
        r1=np.nan_to_num(acf(d[:c],nlags=1,fft=False)[1]); r2=np.nan_to_num(acf(d[c:],nlags=1,fft=False)[1])  # undefined (constant segment) -> 0, as wind_when.py
        r["acc"]=abs(r2-r1)
        zz=(np.arctanh(r2)-np.arctanh(r1))/np.sqrt(1/(c-3)+1/(len(d)-c-3)); r["ac_p"]=2*(1-stats.norm.cdf(abs(zz)))
        r["r1"],r["r2"],r["n1"],r["n2"]=r1,r2,c,len(d)-c
        rows.append(r)
T=pd.DataFrame(rows); print("series",len(T), T.groupby("bm").size().to_dict())
print("|r|>0.999 (clip active):",int(((T.r1.abs()>0.999)|(T.r2.abs()>0.999)).sum()), " NaN acf:",int(T[["r1","r2"]].isna().any(axis=1).sum()))
print("segment sizes: min n2",int(T.n2.min()),"median n1/n2",int(T.n1.median()),int(T.n2.median()))
T["gm"]=np.log(T.mae_wind/T.mae_whole); T["gr"]=np.log(T.rmse_wind/T.rmse_whole)
def w(x): x=np.asarray(x); x=x[x!=0]; return stats.wilcoxon(x).pvalue
# 6.4 claims
print("\n6.4: per collection WIND-SAIL/SAIL ratio, Holm over 4")
for g in ["gm","gr"]:
    ps=[w(T[T.bm==b][g]) for b in NPZ]; adj=multipletests(ps,method="holm")[1]
    print(" ",g," ".join(f"{LAB[b]}:{np.exp(T[T.bm==b][g].mean()):.3f}(holm p {a:.3g})" for b,a in zip(NPZ,adj)))
# Spearman
print("\nSpearman acc vs log ratio:")
for g in ["gm","gr"]:
    print(" ",g,f"pooled {stats.spearmanr(T.acc,T[g])[0]:+.3f}"," ".join(f"{b}:{stats.spearmanr(T[T.bm==b].acc,T[T.bm==b][g])[0]:+.3f}" for b in NPZ))
# terciles
q=np.quantile(T.acc,[1/3,2/3]); print("\ncut points",q.round(4))
T["t"]=np.digitize(T.acc,q,right=True)
built={}
for lab,s,g in [(LAB[b],T[T.bm==b],"gm") for b in NPZ]+[("All, relative MAE",T,"gm"),("All, relative RMSE",T,"gr")]:
    ps=[w(s[s.t==k][g]) for k in range(3)]; adj=multipletests(ps,method="holm")[1]
    built[lab]=[(len(s[s.t==k]),f"{np.exp(s[s.t==k][g].mean()):.3f}"+("$^*$" if a<0.05 else "")) for k,a in zip(range(3),adj)]
# compare with generated table
tex=open(f"{P}/wind_when_terciles.tex").read()
for lab,cells in built.items():
    line=[l for l in tex.splitlines() if l.startswith(lab+" &")][0]
    mine=lab+" & "+" & ".join(f"{n} & {v}" for n,v in cells)+r" \\"
    print(("OK   " if line==mine else "DIFF ")+mine)
# rules
pick=lambda u: np.where(u,T.mae_wind,T.mae_whole)
T["validation"]=pick(T.val_wind<T.val_whole); T["ztest"]=pick(T.ac_p<0.05)
ho=[]
for b in NPZ:
    o=T[T.bm!=b]; cs=np.quantile(o.acc,np.linspace(0,1,51))
    best=cs[np.argmin([np.log(np.where(o.acc>c,o.mae_wind,o.mae_whole)).mean() for c in cs])]
    ho.append((b,best))
th=dict(ho); T["heldout"]=pick(T.acc>T.bm.map(th)); print("\nthresholds",{b:round(v,4) for b,v in th.items()})
print("share WIND: validation %.3f  ztest %.3f"%((T.val_wind<T.val_whole).mean(),(T.ac_p<0.05).mean()), " ties in validation MAE:",int((T.val_wind==T.val_whole).sum()))
tex=open(f"{P}/wind_when_rules.tex").read().splitlines()
gm=lambda x: np.exp(np.log(x).mean())
cols=[(LAB[b],T[T.bm==b]) for b in NPZ]+[("All",T)]
names={"validation":"Select on validation origins","ztest":"Autocorrelation change test","heldout":"Held-out threshold"}
marks={}; worse=[]
for c,s in cols:
    ps=[]; 
    for r in names:
        for b in ["mae_wind","mae_whole"]:
            ps.append(w(np.log(s[r])-np.log(s[b])))
            if gm(s[r])>gm(s[b]): worse.append((c,r,b))
    adj=multipletests(ps,method="holm")[1]
    for i,r in enumerate(names): marks[c,r]=("$^*$" if adj[2*i]<0.05 else "")+("$^\\dagger$" if adj[2*i+1]<0.05 else "")
    for i,r in enumerate(names):
        for j,b in enumerate(["mae_wind","mae_whole"]):
            if adj[2*i+j]<0.05 and gm(s[r])>gm(s[b]): print("  SIGNIFICANTLY WORSE:",c,r,b)
for r,lab in names.items():
    mine=lab+" & "+" & ".join(f"{gm(s[r]):.3f}{marks[c,r]}" for c,s in cols)+r" \\"
    line=[l for l in tex if l.startswith(lab)][0]; print(("OK   " if line==mine else "DIFF ")+mine)
for k,lab in [("mae_wind","WIND-SAIL (always WIND)"),("mae_whole","SAIL, whole series (never WIND)")]:
    mine=lab+" & "+" & ".join(f"{gm(s[k]):.3f}" for _,s in cols)+r" \\"; line=[l for l in tex if l.startswith(lab)][0]
    print(("OK   " if line==mine else "DIFF ")+mine)
print("rule worse than a comparator in gm (not nec. significant):",worse)
print("validation pooled raw p vs WIND %.2g vs whole %.2g"%(w(np.log(T.validation)-np.log(T.mae_wind)),w(np.log(T.validation)-np.log(T.mae_whole))))
