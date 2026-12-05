import pandas as pd, numpy as np, matplotlib, glob, os
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman"], "pdf.fonttype": 42, "font.size": 7})
L = "/mnt/abka03/Projects/vis-head/logs/"
fs = {20: ['e1_random_ensembles_e3_k20_decisive.csv'], 40: ['e1_random_ensembles_e3_k40_decisive.csv'], 60: ['e1_random_ensembles_e3_k60_decisive.csv'],
      140: ['e1_random_ensembles_e3_k140_cmrefqsp.csv', 'e1_random_ensembles_e3_k140_corefqsp.csv'], 160: ['e1_random_ensembles_e3_k160_decisive.csv']}
D = pd.read_csv('/home/abka03/.claude/jobs/942c2ffc/tmp/ksweep_ncs_final.csv').sort_values('k')  # built by app_tables.py (same values as appendix Table)
W = 0.45 * 397.5 / 72
fig, ax = plt.subplots(figsize=(W, W * 0.62))
for c, col, lab in (('comics_referring_qspan', '#c0392b', 'cm-ref-qsp'), ('coco_referring_qspan', '#2e6da4', 'co-ref-qsp')):
    g = D[D.cell == c]
    ax.fill_between(g.k, g.cm - 2 * g.cs, g.cm + 2 * g.cs, color=col, alpha=0.12, lw=0)
    ax.plot(g.k, g.ncs, '-o', color=col, ms=3, lw=1, label=lab)
    m = g.lo.notna(); ax.errorbar(g.k[m], g.ncs[m], yerr=[g.ncs[m] - g.lo[m], g.hi[m] - g.ncs[m]], fmt='none', ecolor=col, elinewidth=0.8, capsize=1.5)
ax.axhline(0, color='k', lw=0.4); ax.set_xlabel('head-set size $k$ (top-$k$ heads)'); ax.set_ylabel('RKC')
ax.set_xticks([20, 40, 60, 100, 140, 160]); ax.tick_params(labelsize=6.5, length=2); ax.grid(lw=0.25, alpha=0.5)
ax.legend(fontsize=6.5, frameon=False, loc='upper left')
fig.tight_layout(pad=0.2); fig.savefig('/mnt/abka03/Projects/vis-head/draft/figures/fig_ksweep_ncs.pdf', bbox_inches='tight', pad_inches=0.02)
print(D.round(3).to_string())
