"""Appendix figure: RSC vs steering beta and RKC vs masking strength on the leak-screened grid,
discovered minus random (fraction of ceiling), per setting and by attention source.
Data: logs/clean_v3/betasweep_{cers,ncs}.csv (experiments/73_clean_v3)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"], "pdf.fonttype": 42, "font.size": 7})
R = "/mnt/abka03/Projects/vis-head/"
C = pd.read_csv(R + "logs/clean_v3/betasweep_cers.csv"); N = pd.read_csv(R + "logs/clean_v3/betasweep_ncs.csv")
col = {"last": "#8c8c8c", "out": "#2e6da4", "qspan": "#c0392b"}; lab = {"last": "last token", "qspan": "query span", "out": "output tokens"}
W = 397.5 / 72
fig, axes = plt.subplots(1, 2, figsize=(W, W * 0.36))
for ax, d, sc, xl, t in ((axes[0], C, "cers_norm", r"steering strength $\beta$", "Steerability (RSC)"),
                         (axes[1], N, "ncs_norm", r"masking strength $m$ ($10^4$ = knockout)", "Necessity (RKC)")):
    m = d.groupby(["setting", "strength", "set"])[sc].mean().reset_index(); m["src"] = m.setting.str.split("_").str[-1]
    for src in ("qspan", "out", "last"):
        g = m[m.src == src]
        S = g[g.set == "S"].groupby("strength")[sc].mean(); Rm = g[g.set != "S"].groupby("strength")[sc].mean()
        ax.plot(S.index, S.values, "-o", ms=2.5, lw=1, color=col[src], label=f"{lab[src]}: discovered")
        ax.plot(Rm.index, Rm.values, "--", lw=0.8, color=col[src], alpha=0.7, label=f"{lab[src]}: random")
    ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.4); ax.set_xlabel(xl); ax.set_ylabel("fraction of ceiling"); ax.set_title(t, fontsize=8)
    ax.grid(lw=0.25, alpha=0.5); ax.tick_params(labelsize=6.5, length=2)
axes[0].legend(fontsize=5.5, frameon=False, ncol=1)
fig.tight_layout(pad=0.3); fig.savefig(R + "draft/figures/appendix/fig_strength_sweep.pdf", bbox_inches="tight", pad_inches=0.02)
# heatmap of discovered minus random
fig, axes = plt.subplots(1, 2, figsize=(W, W * 0.5), sharey=True, gridspec_kw={"wspace": 0.06})
order = [f"{c}_{q}_{s}" for c in ("comics", "coco") for q in ("ordinal", "referring") for s in ("last", "out", "qspan")]
short = lambda s: s.replace("comics", "cm").replace("coco", "co").replace("ordinal", "ord").replace("referring", "ref").replace("qspan", "qsp").replace("_", "-")
for ax, d, sc, t in ((axes[0], C, "cers_norm", r"RSC: $S$ $-$ random, by $\beta$"), (axes[1], N, "ncs_norm", r"RKC: $S$ $-$ random, by $m$")):
    m = d.groupby(["setting", "strength", "set"])[sc].mean().reset_index()
    S = m[m.set == "S"].pivot(index="setting", columns="strength", values=sc); Rm = m[m.set != "S"].groupby(["setting", "strength"])[sc].mean().unstack()
    H = (S - Rm).reindex(order)
    im = ax.imshow(H.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(H.shape[1])); ax.set_xticklabels([f"{c:g}" if c < 1e3 else ("$10^{%d}$" % int(np.log10(c))) for c in H.columns])
    ax.set_yticks(range(H.shape[0])); ax.set_yticklabels([short(s) for s in H.index])
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            v = H.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5, color="white" if abs(v) > 0.55 else "black")
    ax.set_title(t, fontsize=8); ax.tick_params(labelsize=6, length=2)
axes[1].tick_params(labelleft=False)
fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02).ax.tick_params(labelsize=6)
fig.savefig(R + "draft/figures/appendix/fig_strength_sweep_heatmap.pdf", bbox_inches="tight", pad_inches=0.02)
print("ok")
