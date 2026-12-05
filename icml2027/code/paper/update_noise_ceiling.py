"""E15: rewrite the noise-ceiling table (tab:noise-ceiling) and paragraph in draft/appendix/B_discovery_overlap.tex for all 12 settings."""
import re
from pathlib import Path
import pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); F = R / "draft/appendix/B_discovery_overlap.tex"; s = F.read_text()
d = pd.read_csv(R / "icml2027/out/E15_noise_ceiling_k100.csv"); d20 = pd.read_csv(R / "icml2027/out/E15_noise_ceiling_k20.csv")
sh = lambda x: x.replace("comics-", "cm-").replace("coco-", "co-").replace("ordinal", "ord").replace("referring", "ref").replace("qspan", "qsp").replace("_", "-")
name = {"corpus": "corpus", "query type": "query type", "attention source": "reading place"}
body = []
for k in ("corpus", "query type", "attention source"):
    x = d[d.kind == k].sort_values(["A", "B"])
    for _, r in x.iterrows():
        body.append(rf"{name[k]} & \texttt{{{sh(r.A)}}} vs.\ \texttt{{{sh(r.B)}}} & ${r['mean']:.1f}$ [${r.lo:.0f}$, ${r.hi:.0f}$] & ${r.ceiling:.1f}$ & ${r.frac_of_ceiling:.2f}$ \\")
    body.append(r"\midrule")
body = body[:-1]
i = s.index(r"What changes & Pair & Shared heads & Ceiling & Fraction \\"); i = s.index(r"\midrule", i) + len(r"\midrule") + 1
j = s.index(r"\bottomrule", i)
s = s[:i] + "\n".join(body) + "\n" + s[j:]
w = d[d.kind == "within (ceiling)"]; med = lambda k, df=d: df[df.kind == k]["mean"]
old_para = s[s.index("half-splits. Within one setting"):s.index(r"\begin{table}[h]", s.index("half-splits. Within one setting"))]
new_para = (f"half-splits. Within one setting, the top-100 head groups from the two halves share ${w['mean'].min():.1f}$--${w['mean'].max():.1f}$\n"
            "heads. This is the noise ceiling.\n\n"
            "Across settings we compare halves of the same size ($200$ strips). The halves are disjoint when both\n"
            "settings use the same corpus. Thus the overlaps within a setting and across settings are directly\n"
            f"comparable (Table~\\ref{{tab:noise-ceiling}}, all 12 settings). A change of the corpus keeps a median of ${med('corpus').median():.1f}$ heads\n"
            f"(${med('corpus').min():.1f}$--${med('corpus').max():.1f}$). A change of the query type keeps ${med('query type').median():.1f}$ heads "
            f"(${med('query type').min():.1f}$--${med('query type').max():.1f}$). A change of the\n"
            f"reading place keeps ${med('attention source').median():.1f}$ heads (${med('attention source').min():.1f}$--${med('attention source').max():.1f}$). "
            "Every cross-setting overlap is well below its\nceiling. "
            f"Among the top 20 heads the pattern is the same: a change of the corpus keeps ${med('corpus', d20).median():.1f}$ of $20$ heads "
            f"(${100*d20[d20.kind=='corpus'].frac_of_ceiling.median():.0f}\\%$ of the ceiling), a change of the query type "
            f"${med('query type', d20).median():.1f}$ (${100*d20[d20.kind=='query type'].frac_of_ceiling.median():.0f}\\%$) and a change of the reading place "
            f"${med('attention source', d20).median():.1f}$ (${100*d20[d20.kind=='attention source'].frac_of_ceiling.median():.0f}\\%$).\n\n")
s = s.replace(old_para, new_para); F.write_text(s); print(new_para)
