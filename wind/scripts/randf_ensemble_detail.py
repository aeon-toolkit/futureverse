import sys, json, numpy as np, pandas as pd
from pathlib import Path
W=Path.home()/'Code/aeon-forecasting/local/windows'
sys.path.insert(0,str(W/'scripts')); sys.path.insert(0,str(W/'equivalence'))
from scipy.stats import wilcoxon
from randf_ensemble import FORESTS, ENSEMBLES, combine
from m4_randf_s2s_score import new, stored
from m4_score import FREQS, read_tsf_train
from m4_window_score import load_truth
from series_source import sub_daily
R=Path('/local/ajb2u23/Results/Forecasting')
pd.set_option('display.width',220)
NM={'iterative':'iter','direct':'direct','s2s':'s2s','iterative_diff':'iter_d','direct_diff':'direct_d','s2s_diff':'s2s_d'}
# ---- M4
truth=load_truth({f: sorted(read_tsf_train(f)) for f in FREQS})
P={'iterative':stored('RandF',truth),'SCUM':stored('SCUM',truth)}
for m in FORESTS[1:]: P[m]=new(R/'m4-randf-s2s-8585c7bf'/f'{m}.csv')
E={'median6':combine(P,FORESTS,np.median),'mean6':combine(P,FORESTS,np.mean),'pair':combine(P,['iterative','s2s_diff'],np.mean)}
ids=sorted(set.intersection(*(set(P[m]) for m in FORESTS)))
def mase(p,i): t=truth[i]; return np.mean(np.abs(p-t['test']))/t['scale']
def steps_mase(p,i): t=truth[i]; return np.abs(p-t['test'])/t['scale']
M=pd.DataFrame({k:{i:mase(v[i],i) for i in ids} for k,v in {**P,**E}.items()})
M['freq']=[truth[i]['freq'] for i in ids]
M['oracle']=M[FORESTS].min(axis=1)
M['best_forest']=M[FORESTS].idxmin(axis=1).map(NM)
rows=[]
for f in FREQS+['all']:
    g=M if f=='all' else M[M.freq==f]
    r=dict(freq=f,n=len(g))
    for a,b in [('median6','iterative'),('median6','s2s_diff'),('median6','SCUM'),('pair','iterative'),('pair','s2s_diff')]:
        lr=np.log(g[a].clip(1e-9)/g[b].clip(1e-9)); r[f'{a} vs {b}']=f"{np.exp(lr.mean()):.3f} ({(lr<0).mean():.0%})"
    r['median6 beats best single (%)']=f"{(g.median6 < g[FORESTS].min(axis=1)).mean():.0%}"
    r['oracle/median6']=f"{np.exp(np.log(g.oracle.clip(1e-9)/g.median6.clip(1e-9)).mean()):.3f}"
    rows.append(r)
print('== M4: per-series MASE ratio, geometric mean (share of series where first is better)\n', pd.DataFrame(rows).to_string(index=False))
print('\n== M4: which single forest is best per series (share)')
print(pd.crosstab(M.freq, M.best_forest, normalize='index').reindex(FREQS).round(2).to_string())
# by horizon band
bands=[]
for f in FREQS:
    fi=[i for i in ids if truth[i]['freq']==f]; h=truth[fi[0]]['test'].size; cuts=np.array_split(np.arange(h),3)
    for nm,c in zip(['first','middle','last'],cuts):
        r={'freq':f,'band':f'{nm} (steps {c[0]+1}-{c[-1]+1})'}
        for k,v in [('iterative',P['iterative']),('s2s_diff',P['s2s_diff']),('median6',E['median6']),('pair',E['pair']),('SCUM',P['SCUM'])]:
            r[k]=np.mean([steps_mase(v[i],i)[c].mean() for i in fi])
        bands.append(r)
print('\n== M4: mean MASE by horizon third\n', pd.DataFrame(bands).round(3).to_string(index=False))
# ---- LSSH
preds,actual,naive={},{},{}
for m in FORESTS:
    d=pd.read_csv(R/'lssh99-randf-s2s-8585c7bf'/f'{m}.csv'); d=d[d.status=='ok']
    preds[m]={(r.problem,r.block):np.array(json.loads(r.pred)) for r in d.itertuples()}
    for r in d.itertuples(): actual[(r.problem,r.block)]=np.array(json.loads(r.actual)); naive[(r.problem,r.block)]=r.naive
preds['median6']=combine(preds,FORESTS,np.median); preds['pair']=combine(preds,['iterative','s2s_diff'],np.mean)
probs=sorted({p for p,_ in actual})
nv=pd.Series({p:np.mean(np.concatenate([np.abs(naive[k]-actual[k]) for k in actual if k[0]==p])) for p in probs})
L=pd.DataFrame({m:pd.Series({p:np.mean(np.concatenate([np.abs(v[k]-actual[k]) for k in v if k[0]==p])) for p in probs}) for m,v in preds.items()}).div(nv.where(nv>0),axis=0).dropna()
L['oracle']=L[FORESTS].min(axis=1); L['sd']=L.index.map(sub_daily)
rows=[]
for nm,g in [('sub-daily',L[L.sd]),('daily or slower',L[~L.sd]),('all',L)]:
    r=dict(series=nm,n=len(g))
    for a,b in [('median6','iterative'),('median6','direct'),('median6','s2s_diff'),('pair','iterative')]:
        lr=np.log(g[a]/g[b]); r[f'{a} vs {b}']=f"{np.exp(lr.mean()):.3f} ({(lr<0).sum()}/{len(lr)}, p={wilcoxon(lr).pvalue:.3f})"
    r['oracle']=f"{np.exp(np.log(g.oracle).mean()):.3f}"; r['median6']=f"{np.exp(np.log(g.median6).mean()):.3f}"
    rows.append(r)
print('\n== LSSH-99: relative MAE ratio (series better / n, Wilcoxon p)\n', pd.DataFrame(rows).to_string(index=False))
print('\n== LSSH-99: best single forest per series')
print(pd.crosstab(np.where(L.sd,'sub-daily','daily+'), L[FORESTS].idxmin(axis=1).map(NM)).to_string())
