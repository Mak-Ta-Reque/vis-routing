"""LaTeX rows for three appendix tables: masked-row groups (flat top-100 / top-3 per layer),
NCS head-set-size sweep, and the steering-strength pilot."""
import pandas as pd, numpy as np
L='logs/'
def g(x, d=3):
    s=f"{abs(x):.{d}f}"[1:]; return ('$-$'+s) if x < -5*10**-(d+1) else s
def pv(p): return '.048' if abs(p-1/21)<1e-6 else (f"{p:.2f}".lstrip('0') if p<1 else '1.0')
lab={'coco_referring_qspan':'co-ref-qsp','coco_ordinal_qspan':'co-ord-qsp','coco_referring_last':'co-ref-last','coco_ordinal_last':'co-ord-last',
     'comics_referring_qspan':'cm-ref-qsp','comics_ordinal_last':'cm-ord-last'}
# 1. rows
A=pd.read_csv(L+'posknockout_qwen3_vl_instruct_main_u1.csv'); B=pd.read_csv(L+'posknockout_qwen3_vl_instruct_kpl3.csv')
rn={'all':'all rows','image':'image rows','text':'question/option rows','last':'last row'}
out=[]
for c in ['coco_referring_qspan','coco_ordinal_qspan','coco_referring_last','coco_ordinal_last']:
    for i,r in enumerate(['all','image','text','last']):
        a=A[(A.cell==c)&(A.rows==r)].iloc[0]; b=B[(B.cell==c)&(B.rows==r)].iloc[0]
        cell=lambda x: f"{g(x.real_ncs)} [{g(x.ncs_ci_lo)}, {g(x.ncs_ci_hi)}] & {g(x.control_ncs_mean)} & {pv(x.p_perm_ncs)}"
        out.append(f"{lab[c] if i==0 else ''} & {rn[r]} & {cell(a)} & {cell(b)} \\\\")
    out.append('\\midrule')
open('/home/abka03/.claude/jobs/942c2ffc/tmp/tab_rows.tex','w').write('\n'.join(out[:-1])+'\n')
# 2. k sweep: rerun with CI where available, else earlier run
rows={}
for k,f in [(20,'k20_decisive'),(40,'k40_decisive'),(60,'k60_decisive'),(140,'k140_cmrefqsp'),(140,'k140_corefqsp'),(160,'k160_decisive')]:
    d=pd.read_csv(L+'e1_random_ensembles_e3_'+f+'.csv'); d=d[d.control_type.str.startswith('A')]
    for _,r in d.iterrows(): rows[(k,r.cell)]=dict(s=r.real_ncs,lo=np.nan,hi=np.nan,cm=r.control_ncs_mean,cs=r.control_ncs_std,p=r.p_perm_ncs)
for f in ['ncs_k20','ksweep40','ksweep140','ksweep160']:
    d=pd.read_csv(L+f'e1fixed_ncs_qwen3_vl_instruct_{f}.csv'); d=d[d.control_type.str.startswith('A')]
    for _,r in d.iterrows(): rows[(int(r.top_k),r.cell)]=dict(s=r.real_ncs,lo=r.ncs_ci_lo,hi=r.ncs_ci_hi,cm=r.control_ncs_mean,cs=r.control_ncs_std,p=r.p_perm_ncs)
rows[(100,'comics_referring_qspan')]=dict(s=.116,lo=.078,hi=.155,cm=.002,cs=.007,p=1/251)
rows[(100,'coco_referring_qspan')]=dict(s=.126,lo=.086,hi=.165,cm=-.001,cs=.007,p=1/251)
out=[]
for k in [20,40,60,100,140,160]:
    cs=[]
    for c in ['comics_referring_qspan','coco_referring_qspan']:
        x=rows[(k,c)]; ci=f" [{g(x['lo'])}, {g(x['hi'])}]" if not np.isnan(x['lo']) else ''
        cs.append(f"{g(x['s'])}{ci} & {g(x['cm'])} $\\pm$ {g(x['cs'])} & {'.004' if k==100 else pv(x['p'])}")
    out.append(f"{k} & "+' & '.join(cs)+' \\\\')
open('/home/abka03/.claude/jobs/942c2ffc/tmp/tab_ksweep.tex','w').write('\n'.join(out)+'\n')
pd.DataFrame([dict(k=k,cell=c,ncs=v['s'],lo=v['lo'],hi=v['hi'],cm=v['cm'],cs=v['cs']) for (k,c),v in rows.items()]).sort_values('k').to_csv('/home/abka03/.claude/jobs/942c2ffc/tmp/ksweep_ncs_final.csv',index=False)
# 3. strength pilot
d=pd.read_csv(L+'e4fixed_strength_sweep_qwen3_vl_instruct_n200_r5.csv')
m=d.groupby(['cell','beta','set']).cers.mean().reset_index()
out=[]
cells=['comics_referring_qspan','coco_referring_qspan','comics_ordinal_last','coco_ordinal_last']
for b in [1,3,10,100,10000]:
    cs=[]
    for c in cells:
        q=m[(m.cell==c)&(m.beta==b)]; s=q[q.set=='REAL'].cers.iloc[0]; r=q[q.set!='REAL'].cers
        cs.append(f"{g(s)} & {g(r.mean())} [{g(r.min())}, {g(r.max())}]")
    out.append(('$10^4$' if b==10000 else str(b))+' & '+' & '.join(cs)+' \\\\')
open('/home/abka03/.claude/jobs/942c2ffc/tmp/tab_beta.tex','w').write('\n'.join(out)+'\n')
