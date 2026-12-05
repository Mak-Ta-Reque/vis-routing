"""Figure and tables for the appendix subsection on mechanism checks (k sweep, core vs fill, output patching, value/pattern decomposition).
Writes figures/appendix/fig_ksweep_grid.pdf, appendix/tab_mech_patch.tex, appendix/tab_mech_fill.tex, appendix/tab_mech_ksweep.tex and prints numbers for the text.
Inputs: ../../logs/clean_v3/{ksweepA_csv,ksweepA_ext_csv,ksweep_dip199_csv,patch_ncs_csv,patch_decomp_*_summary.csv,summary_r250_all12.csv,overlap_fill_summary.csv}"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman"], "pdf.fonttype": 42, "font.size": 7})
D = Path(__file__).resolve().parents[1]; L = D.parent / "logs" / "clean_v3"
ORDER = [f"{c}_{q}_{s}" for c in ("comics", "coco") for q in ("ordinal", "referring") for s in ("last", "out", "qspan")]
short = lambda s: s.replace("comics", "cm").replace("coco", "co").replace("ordinal", "ord").replace("referring", "ref").replace("qspan", "qsp").replace("_", "-")
SRC = {"qspan": ("query span", "#c0392b"), "out": ("output tokens", "#2e6da4"), "last": ("last token", "#7f7f7f")}
src = lambda s: s.split("_")[-1]

# ---- k sweep
ks = pd.concat([pd.read_csv(L / "ksweepA_csv" / "ksweep_summary.csv"), pd.read_csv(L / "ksweepA_ext_csv" / "ksweep_summary.csv")], ignore_index=True)
ks["src"] = ks.setting.map(lambda s: s.split("_")[-1])
W = 6.6
fig, axes = plt.subplots(1, 2, figsize=(W, W * 0.33), sharex=True)
for ax, m, name in zip(axes, ("cers_norm", "ncs_norm"), (r"RSC$_{\rm grid}$ ($\beta{=}3$)", r"RKC$_{\rm grid}$ (knockout)")):
    for a, (lab, col) in SRC.items():
        g = ks[ks.setting.map(src) == a]; mean = g.groupby("k")[m + "_S"].mean()
        for s, gs in g.groupby("setting"): ax.plot(gs.sort_values("k").k, gs.sort_values("k")[m + "_S"], color=col, lw=.4, alpha=.35)
        ax.plot(mean.index, mean.values, "-o", color=col, ms=2.5, lw=1.3, label=lab)
    r = ks.groupby("k")[[m + "_rand_lo", m + "_rand_hi"]].mean(); ax.fill_between(r.index, r[m + "_rand_lo"], r[m + "_rand_hi"], color="0.6", alpha=.35, lw=0, label="random sets, 95% band")
    ax.axhline(0, color="k", lw=.4); ax.set_xscale("log"); ax.set_xlabel("head-set size $k$ (log scale)"); ax.set_title(name, fontsize=7.5)
    ax.set_xticks([1, 2, 5, 13, 32, 80, 200, 512]); ax.set_xticklabels(["1", "2", "5", "13", "32", "80", "200", "512"]); ax.tick_params(labelsize=6.5, length=2); ax.grid(lw=.25, alpha=.5)
axes[0].set_ylabel("fraction of ceiling"); axes[0].legend(fontsize=6, frameon=False, loc="upper left")
fig.tight_layout(pad=.3); fig.savefig(D / "figures/appendix/fig_ksweep_grid.pdf", bbox_inches="tight", pad_inches=.02)

sel = [2, 5, 13, 32, 80, 200, 512]
rows = []
for m, nm in (("cers_norm", r"\rsc"), ("ncs_norm", "RKC")):
    for a, (lab, _) in SRC.items():
        g = ks[(ks.setting.map(src) == a) & ks.k.isin(sel)].groupby("k")[m + "_S"].mean()
        rows.append(f"{nm} & {lab} & " + " & ".join(f"{g[k]:.2f}" for k in sel) + r" \\")
    g = ks[ks.k.isin(sel)].groupby("k")[m + "_rand_hi"].mean(); rows.append(f"{nm} & random, upper 97.5\\% & " + " & ".join(f"{g[k]:.2f}" for k in sel) + r" \\")
    if m == "cers_norm": rows.append(r"\midrule")
(D / "appendix/tab_mech_ksweep.tex").write_text("\\begin{tabular}{llrrrrrrr}\n\\toprule\n & & " + " & ".join(f"$k{{=}}{k}$" for k in sel) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print(ks[ks.k.isin(sel)].groupby(["src", "k"])[["cers_norm_S", "ncs_norm_S"]].mean().round(2).unstack(0).to_string())

# dip
dp = pd.read_csv(L / "ksweep_dip199_csv" / "ksweep_per_set.csv"); print(dp[dp.setting.isin(["comics_referring_qspan", "coco_referring_qspan", "comics_ordinal_qspan", "coco_ordinal_qspan"])][["setting", "k", "ncs_norm", "cers_norm"]].round(3).to_string())

# ---- patching
ko = pd.read_csv(L / "summary_r250_all12.csv").set_index("setting")
op = pd.read_csv(L / "patch_ncs_csv" / "patch_ncs_summary.csv").set_index("setting")
dc = {m: pd.read_csv(L / f"patch_decomp_{m}_summary.csv").set_index("setting") for m in ("value", "pattern", "both")}
rows = []
for s in ORDER:
    k = short(s); rows.append(f"{k} & {ko.loc[s, 'ncs_norm']:.2f} & {op.loc[k, 'ncs_patch_S']:.2f} & {dc['value'].loc[k, 'S']:.2f} & {dc['pattern'].loc[k, 'S']:.2f} & {dc['both'].loc[k, 'S']:.2f} \\\\")
(D / "appendix/tab_mech_patch.tex").write_text("\\begin{tabular}{lccccc}\n\\toprule\n & knockout & output patch & \\multicolumn{3}{c}{decomposed patch ($N{=}100$)}\\\\\n\\cmidrule(lr){4-6}\nsetting & ($N{=}199$) & ($N{=}199$) & values & pattern & both \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("random max over modes:", max(op.rand_max.max(), *[dc[m].rand_max.max() for m in dc]), "random mean max:", max(op.rand_mean.max(), *[dc[m].rand_mean.max() for m in dc]))

# ---- core vs fill
of = pd.read_csv(L / "overlap_fill_summary.csv"); rows = []
for b, g in of.groupby("base", sort=False):
    for _, r in g.iterrows():
        ncs = f"{r.ncs:.2f}" + (f" ({r.ncs_range.replace('-', '--')})" if isinstance(r.ncs_range, str) else ""); cers = f"{r.cers:.2f}" + (f" ({r.cers_range.replace('-', '--')})" if isinstance(r.cers_range, str) else "")
        rows.append(f"{b} & {r.set} & {int(r.n_heads)} & {cers} & {ncs} \\\\")
    rows.append(r"\midrule")
(D / "appendix/tab_mech_fill.tex").write_text("\\begin{tabular}{llrcc}\n\\toprule\nbase set & heads & $n$ & \\rsc\\ ($\\beta{=}3$) & RKC \\\\\n\\midrule\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
