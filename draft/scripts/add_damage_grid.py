"""One-off: writes appendix/tab_damage_grid.tex from ../logs/clean_v3/damage_grid_summary.csv and inserts the grid damage-control
subsection (App. A) plus the matching main-text, method and limitations sentences."""
import pandas as pd
d=pd.read_csv('../logs/clean_v3/damage_grid_summary.csv')
lab={'sink_heads':'Attention sinks','text_heavy_heads':'Text-heavy heads','whole_layers_14_16':'Whole layers 14--16','random_k200':'Random, 200 heads','random_k400':'Random, 400 heads','image_heavy_heads':'Image-heavy heads'}
f=lambda v: (f"{v:.3f}" if v>=-0.0005 else f"$-${abs(v):.3f}")
rows=[f"{lab[r.head_set]} & {r.n_heads} & {f(r.ncs_grid_norm)} & {f(r.cers_grid_norm)} & {f(r.text_mask_drop)} \\\\" for r in d.itertuples()]
open('appendix/tab_damage_grid.tex','w').write("\n".join([r"\begin{tabular}{lcccc}",r"\toprule",
 r"Head-set & Heads & $\mathrm{NCS}_{\mathrm{grid}}$ & $\mathrm{CERS}_{\mathrm{grid}}$, $\beta{=}3$ & Drop, text masked \\",r"\midrule",
 r"Discovered, query span / output (8 sets) & 100 & $.178$--$.475$ & $.507$--$.879$ & -- \\",r"\midrule",*rows,r"\bottomrule",r"\end{tabular}"])+"\n")
sub=r'''\subsection{Generic-damage head-sets on the grid}
\label{app:damage-grid}

We scored on the 199 grid items the five head-sets built to cause generic damage on the 400-item test
(Appendix~\ref{app:e2-stress}; rebuilt from the same attention profiles and seeds) and the 100 most
image-attending heads. To show that each set can damage the model, we also knocked out its attention
to all text tokens and measured the drop in $P(c)$ on the located question (last column of
Table~\ref{tab:damage-grid}). No damage set approaches the discovered sets on necessity:
$\mathrm{NCS}_{\mathrm{grid}}$ is $0.000$--$0.028$ of the ceiling against $0.18$--$0.47$, although the
random sets of 200 and 400 heads lower $P(c)$ by $0.46$ and $0.74$ when their text attention is
knocked out. On steering the damage sets score $-0.13$ to $0.24$, inside the range of the
layer-matched random sets.

\begin{table}[h]
\centering
\scriptsize
\caption{Generic-damage head-sets on the leak-screened grid ($N{=}199$, Qwen3-VL-8B; fraction of
each item's ceiling). Last column: drop in $P(c)$ when the set's attention to all text tokens is
knocked out, a check that the set can damage the model.}
\label{tab:damage-grid}
\input{appendix/tab_damage_grid}
\end{table}

'''
p='appendix/A_grid.tex'; s=open(p).read()
anchor='\\subsection{Steering strength, and why NCS needs the log-odds scale}'
assert anchor in s and 'app:damage-grid' not in s; s=s.replace(anchor, sub+anchor,1); open(p,'w').write(s)
p='sections/05_results_necessity_steering.tex'; s=open(p).read()
o=r'''The effect is not generic damage: on the earlier 400-item test, head-sets built to cause damage
(attention sinks, text-heavy heads, whole layers, 200 or 400 random heads) score at most $0.025$
against $0.125$, the 100 most image-attending heads score $-0.002$, random sets matched on image
attention as well as layer remove none of the effects, and masking a query-span set only at the
question and option rows reproduces its full effect while masking it only at the last row removes
none (Appendix~\ref{app:legacy400}).'''
assert o in s
s=s.replace(o,r'''The effect is not generic damage: head-sets built to cause damage (attention sinks, text-heavy
heads, whole layers, 200 or 400 random heads) and the 100 most image-attending heads remove at most
$2.8\%$ on the grid, although the random sets of 200 and 400 heads lower $P(c)$ by $0.46$--$0.74$
when their text attention is knocked out (Appendix~\ref{app:damage-grid}). On the earlier 400-item
test, random sets matched on image attention as well as layer remove none of the effects, and masking
a query-span set only at the question and option rows reproduces its full effect while masking it
only at the last row removes none (Appendix~\ref{app:legacy400}).''')
open(p,'w').write(s)
p='sections/07_limitations_conclusion.tex'; s=open(p).read()
o="The controls for generic damage, row-restricted masking and shared\nheads were run on the earlier 400-item test only."
assert o in s
s=s.replace(o,"The controls for row-restricted masking, attention-matched random\nsets and shared heads were run on the earlier 400-item test only.")
open(p,'w').write(s)
p='sections/03_method.tex'; s=open(p).read()
o="(Appendix~\\ref{app:legacy400})."
i=s.rfind(o); assert i>0
s=s[:i]+"(Appendix~\\ref{app:legacy400}); on the grid they remove at most $2.8\\%$ of the ceiling\n(Appendix~\\ref{app:damage-grid})."+s[i+len(o):]
open(p,'w').write(s)
print("done")
