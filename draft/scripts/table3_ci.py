"""Rows of main-text Table 3: CERS/NCS of each discovered set with 95% CI, and random means with
95% CI of the mean (layer-matched: 20 draws, 250 for ref-qsp NCS; any-layer: 20 draws)."""
import pandas as pd, numpy as np, os
from scipy import stats
T0 = '/home/abka03/.claude/jobs/942c2ffc/tmp/'
def mci(v):
    v = np.asarray(v, float); m = v.mean(); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return m, m - h, m + h
def g(x):
    s = f"{abs(x):.3f}"[1:]; return ('$-$' + s) if x < -0.0005 else s
T = pd.read_csv(T0 + 'table3_full.csv').set_index('cell')
order = [f"{c}_{q}_{s}" for c in ['comics', 'coco'] for q in ['ordinal', 'referring'] for s in ['last', 'out', 'qspan']]
lab = lambda k: k.replace('comics', 'cm').replace('coco', 'co').replace('ordinal', 'ord').replace('referring', 'ref').replace('qspan', 'qsp').replace('_', '-')
for k in order:
    r = T.loc[k]
    d = pd.read_csv(T0 + f'pe/e1fixed_qwen3_vl_instruct_{k}_per_example.csv')
    names = sorted({c.split('_p_c_do_c')[0] for c in d.columns if c.startswith('ctrlA') and c.endswith('_p_c_do_c')})
    cA = [(d[n + '_p_c_do_c'] - d[n + '_p_c_do_d']).mean() for n in names]; m, lo, hi = mci(cA)
    f = f"logs/e1uniform_qwen3_vl_instruct_uniform_{k.split('_')[0]}_{k}_per_example.csv"
    if os.path.exists(f):
        u = pd.read_csv(f); un = sorted({c.split('_cers')[0] for c in u.columns if c.startswith('ctrlU') and c.endswith('_cers')})
        um, ul, uh = mci([u[n + '_cers'].mean() for n in un]); ua = f"{g(um)} [{g(ul)}, {g(uh)}]"
    else:
        ua = '--'
    cers = f"{g(r.cers)} [{g(r.cers_lo)}, {g(r.cers_hi)}]"; cp = f"{r.cers_p:.2f}".lstrip('0') if r.cers_p < 1 else '1.0'
    e = pd.read_csv(f'logs/e1r250_{k}_per_example.csv') if 'referring_qspan' in k else pd.read_csv(f'logs/e1_{k}_per_example.csv')
    tag = '$^\\ast$' if 'referring_qspan' in k else ''
    nec = lambda p: ((e.baseline_matched_prob - e[p + '_masked_matched_prob']) - (e.baseline_mismatched_prob - e[p + '_masked_mismatched_prob']))
    nn = sorted({c.split('_masked_matched_prob')[0] for c in e.columns if c.startswith('ctrlA') and c.endswith('_masked_matched_prob')})
    real = nec('REAL'); rm, rlo, rhi = mci(real); cm = np.array([nec(n).mean() for n in nn]); nm, nl, nh = mci(cm)
    p = (1 + (cm >= rm).sum()) / (len(cm) + 1)
    ncs = (f"\\textbf{{{g(rm)}}}" if tag else g(rm)) + f" [{g(rlo)}, {g(rhi)}]"
    npv = (f"{p:.3f}".lstrip('0') if p < 0.1 else f"{p:.2f}".lstrip('0')) if p < 1 else '1.0'
    print(f"{lab(k)} & {cers} & {g(m)} [{g(lo)}, {g(hi)}] & {cp} & {ua} & {ncs} & {g(nm)} [{g(nl)}, {g(nh)}] & {npv}{tag} \\\\")
