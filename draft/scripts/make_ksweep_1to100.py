"""Head-count figure and table limited to the ablation range 1-100 heads (user 2026-11-30: "we have head ablation from 1 to 100").
Input: icml2027/out/E10_merged_per_setting.csv (first 50 items, 20 layer-matched random groups per k; original sweep k in
{1,2,3,5,8,13,20,32,50,80} merged with the dense sweep k in {4,6,10,16,25,40,63,100}).
Writes figures/appendix/fig_ksweep_grid.pdf and appendix/tab_mech_ksweep.tex (old versions: legacy/before_k100_limit_2026-11-30)."""
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman"], "pdf.fonttype": 42, "font.size": 7})
D = Path(__file__).resolve().parents[1]
T = pd.read_csv(D.parent / "icml2027/out/E10_merged_per_setting.csv"); T = T[T.k <= 100]
SRC = {"qspan": ("question words", "#c0392b"), "out": ("answer", "#2e6da4"), "last": ("last token", "#7f7f7f")}
W = 6.6
fig, axes = plt.subplots(1, 2, figsize=(W, W * 0.33), sharex=True)
for ax, sc, name in zip(axes, ("RSC", "RKC"), (r"RSC$_{\rm grid}$ ($\beta{=}3$)", r"RKC$_{\rm grid}$ (knockout)")):
    g0 = T[T.score == sc]
    for a, (lab, col) in SRC.items():
        g = g0[g0.source == a]
        for s, gs in g.groupby("setting"): gs = gs.sort_values("k"); ax.plot(gs.k, gs.S, color=col, lw=.4, alpha=.35)
        m = g.groupby("k").S.mean(); ax.plot(m.index, m.values, "-o", color=col, ms=2.2, lw=1.3, label=lab)
    r = g0.groupby("k")[["rmean", "rmax"]].mean()
    ax.fill_between(r.index, r.rmean, r.rmax, color="0.6", alpha=.35, lw=0, label="random groups: mean to max")
    ax.axhline(0, color="k", lw=.4); ax.set_xscale("log"); ax.set_xlabel("heads in the group $k$ (log scale)"); ax.set_title(name, fontsize=7.5)
    ax.set_xticks([1, 2, 5, 10, 25, 50, 100]); ax.set_xticklabels(["1", "2", "5", "10", "25", "50", "100"]); ax.tick_params(labelsize=6.5, length=2); ax.grid(lw=.25, alpha=.5)
axes[0].set_ylabel("fraction of ceiling"); axes[0].legend(fontsize=6, frameon=False, loc="upper left")
fig.tight_layout(pad=.3); fig.savefig(D / "figures/appendix/fig_ksweep_grid.pdf", bbox_inches="tight", pad_inches=.02)

sel = [2, 5, 13, 32, 63, 100]; rows = []
for sc, nm in (("RSC", r"\rsc"), ("RKC", r"\rkc")):
    g0 = T[(T.score == sc) & T.k.isin(sel)]
    for a, (lab, _) in SRC.items():
        m = g0[g0.source == a].groupby("k").S.mean(); rows.append(f"{nm} & {lab} & " + " & ".join(f"{m[k]:.2f}" for k in sel) + r" \\")
    m = g0.groupby("k").rmax.mean(); rows.append(f"{nm} & random, max (mean) & " + " & ".join(f"{m[k]:.2f}" for k in sel) + r" \\")
    if sc == "RSC": rows.append(r"\midrule")
(D / "appendix/tab_mech_ksweep.tex").write_text("\\begin{tabular}{ll" + "r" * len(sel) + "}\n\\toprule\n & & " + " & ".join(f"$k{{=}}{k}$" for k in sel)
                                                + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
pd.set_option("display.width", 200)
print(T[T.k.isin(sel + [50, 40, 80])].groupby(["score", "source", "k"]).S.mean().unstack(2).round(3).to_string())
print(T[T.source == "qspan"][T.score == "RKC"].pivot(index="setting", columns="k", values="S").round(2).to_string())
