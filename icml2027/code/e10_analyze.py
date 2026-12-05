import pandas as pd, numpy as np
A = pd.read_csv('/mnt/abka03/Projects/vis-head/logs/clean_v3/ksweepA_csv/ksweep_per_set.csv')
D = pd.read_csv('/mnt/abka03/Projects/vis-head/icml2027/out/E10_csv/ksweep_per_set.csv')
keep = lambda s: s == 'S' or (s.startswith('rand') and int(s[4:]) < 20)
A = A[A.set.map(keep)]; A['src'] = 'A'; D['src'] = 'dense'
A = A[~A.k.isin(D.k.unique())]
M = pd.concat([A, D]); M['source'] = M.setting.str.split('_').str[-1]
rows = []
for (setting, k), g in M.groupby(['setting', 'k']):
    S = g[g.set == 'S'].iloc[0]; R = g[g.set != 'S']
    for sc in ['cers', 'ncs']:
        rows.append(dict(setting=setting, source=setting.split('_')[-1], k=k, score={'cers':'RSC','ncs':'RKC'}[sc],
                         S=S[sc+'_norm'], rmax=R[sc+'_norm'].max(), rmean=R[sc+'_norm'].mean(), nR=len(R),
                         above=S[sc+'_norm'] > R[sc+'_norm'].max()))
T = pd.DataFrame(rows); T.to_csv('E10_merged_per_setting.csv', index=False)
G = T.groupby(['score', 'source', 'k']).agg(S=('S', 'mean'), rmax=('rmax', 'mean'), n_above=('above', 'sum'), nR=('nR','min')).reset_index()
G.to_csv('E10_summary.csv', index=False)
pd.set_option('display.width', 200)
for (sc, src), g in G.groupby(['score', 'source']):
    g = g.sort_values('k'); v100 = g[g.k == 100].S.iloc[0]
    first4 = g[g.n_above == 4].k.min(); first3 = g[g.n_above >= 3].k.min()
    k50 = g[g.S >= .5 * v100].k.min(); k90 = g[g.S >= .9 * v100].k.min()
    print(f'{sc} {src}: S@100={v100:.3f}  first k 4/4 above={first4}  >=3/4={first3}  k50={k50}  k90={k90}')
    print('   ' + '  '.join(f'{k}:{s:.2f}/{r:.2f}({n})' for k, s, r, n in zip(g.k, g.S, g.rmax, g.n_above)))
