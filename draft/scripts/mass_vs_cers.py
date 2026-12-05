import sys, json, glob, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0,'experiments/70_clean_grid'); import clean_grid_lib as L
mass=np.load('/home/abka03/.claude/jobs/942c2ffc/tmp/mass200.npy')          # (36,32) mean image-attention mass per head
items=json.load(open('data/clean_grid_v2/items.json'))
rows=[]
for f in sorted(glob.glob('logs/clean_grid_v5/*.npz')):
    s=f.split('/')[-1][:-4]; z=np.load(f,allow_pickle=True); sc=L.scores_from_probs(z['res'],items)
    sets=[np.array(z['real'])]+[np.array(list(c)) for c in z['ctrls']]
    for j,h in enumerate(sets):
        v=mass[h[:,0].astype(int),h[:,1].astype(int)]
        rows.append(dict(setting=s,set='discovered' if j==0 else 'random',idx=j,n=len(v),
            mass_mean=v.mean(),mass_median=np.median(v),mass_min=v.min(),mass_max=v.max(),mass_std=v.std(ddof=1),
            mean_layer=h[:,0].mean(),cers=sc['cers_sym'][j].mean(),ncs=sc['ncs'][j].mean()))
D=pd.DataFrame(rows); D.to_csv('/home/abka03/.claude/jobs/942c2ffc/tmp/mass_vs_cers.csv',index=False)
stat=['mass_mean','mass_median','mass_min','mass_max','mass_std']
R=D[D.set=='random']
print("=== within-setting Spearman rho between set mass statistic and CERS (100 layer-matched random sets each)")
out=[]
for s,g in R.groupby('setting'):
    out.append({'setting':L.short(s),**{k:stats.spearmanr(g[k],g.cers)[0] for k in stat},'cers_sd':g.cers.std()})
O=pd.DataFrame(out).set_index('setting'); print(O.round(2).to_string())
print("median |rho| per statistic:", O[stat].abs().median().round(2).to_dict())
# pooled, setting-centered
Rc=R.copy()
for k in stat+['cers','ncs']: Rc[k]=Rc[k]-Rc.groupby('setting')[k].transform('mean')
print("=== pooled (setting-centered, n=%d)"%len(Rc))
for k in stat:
    r,p=stats.spearmanr(Rc[k],Rc.cers); rn,pn=stats.spearmanr(Rc[k],Rc.ncs)
    print(f"{k:12s} vs CERS rho={r:+.3f} p={p:.2g}   vs NCS rho={rn:+.3f} p={pn:.2g}")
# variance explained by all 5 stats (OLS R^2), pooled centered
X=np.c_[np.ones(len(Rc)),Rc[stat].values]; b=np.linalg.lstsq(X,Rc.cers.values,rcond=None)[0]
res=Rc.cers.values-X@b; print("R^2 of CERS on all 5 mass stats (centered):", round(1-res.var()/Rc.cers.var(),3))
print("=== discovered set vs its random sets: mass_mean percentile and CERS")
for s,g in D.groupby('setting'):
    d=g[g.set=='discovered'].iloc[0]; r=g[g.set=='random']
    print(f"{L.short(s):12s} mass_mean disc {d.mass_mean:.4f} vs random {r.mass_mean.mean():.4f} [{r.mass_mean.min():.4f},{r.mass_mean.max():.4f}] pct={(r.mass_mean<d.mass_mean).mean()*100:.0f}%  | CERS disc {d.cers:+.3f} random {r.cers.mean():+.3f}  | layers identical: {np.allclose(r.mean_layer, d.mean_layer)}")
