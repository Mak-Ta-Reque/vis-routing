import pandas as pd
G = pd.read_csv('/mnt/abka03/Projects/vis-head/icml2027/out/E10_summary.csv')
name = {'qspan': 'question words', 'out': 'answer', 'last': 'last token'}
L = []
for sc in ['RSC', 'RKC']:
    for src in ['qspan', 'out', 'last']:
        g = G[(G.score == sc) & (G.source == src)].sort_values('k')
        v = g[g.k == 100].S.iloc[0]; rm = g[g.k == 100].rmax.iloc[0]
        ok = g[(g.n_above == 4) & (g.S >= 0.02)]
        on = str(int(ok.k.min())) if len(ok) else '--'
        if on == "--": k50 = k90 = '--'
        else:
            k50 = str(int(g[g.S >= .5 * v].k.min())); k90 = str(int(g[g.S >= .9 * v].k.min()))
        mac = '\\rsc' if sc == 'RSC' else '\\rkc'
        L.append(f'{mac} & {name[src]} & {v:.2f} & {rm:.2f} & {on} & {k50} & {k90} \\\\')
    if sc == 'RSC': L.append('\\midrule')
open('/mnt/abka03/Projects/vis-head/draft/appendix/tab_e10.tex', 'w').write(
 '\\begin{tabular}{llrrrrr}\n\\toprule\n & & \\multicolumn{2}{c}{$k{=}100$} & first $k$ & \\multicolumn{2}{c}{$k$ for share of $k{=}100$} \\\\\n'
 ' & heads from & $S$ & max random & above all & 50\\% & 90\\% \\\\\n\\midrule\n' + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n')
print(open('/mnt/abka03/Projects/vis-head/draft/appendix/tab_e10.tex').read())
