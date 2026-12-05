"""Mean image-attention mass of each head-set vs its CERS and NCS (clean-grid run: 100 layer-matched
random sets per setting, 11 settings, heads and scores stored together). Paper font, printed size."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman"], "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 7})
D = pd.read_csv("/home/abka03/.claude/jobs/942c2ffc/tmp/mass_vs_cers.csv")
R, S = D[D.set == "random"], D[D.set == "discovered"]
col = {"last": "#e69f00", "out": "#2e6da4", "qspan": "#c0392b"}
W = 0.57 * 397.5 / 72
fig, axes = plt.subplots(1, 2, figsize=(W, W * 0.52))
for ax, k, lab in ((axes[0], "cers", "CERS (steerability)"), (axes[1], "ncs", "NCS (necessity)")):
    ax.scatter(R.mass_mean, R[k], s=3, color="#b8b8b8", lw=0, label="random sets", rasterized=True)
    for _, r in S.iterrows():
        src = r.setting.split("_")[-1]
        ax.scatter(r.mass_mean, r[k], s=18, marker="D", color=col[src], edgecolor="black" if "referring" in r.setting else "white", lw=0.6, zorder=3)
    Rc = R.copy(); Rc["m"] = Rc.mass_mean - Rc.groupby("setting").mass_mean.transform("mean"); Rc["y"] = Rc[k] - Rc.groupby("setting")[k].transform("mean")
    rho, p = stats.spearmanr(Rc.m, Rc.y)
    ax.set_title(lab, fontsize=7.5)
    ax.set_ylabel("CERS of the head-set" if k == "cers" else "NCS of the head-set", fontsize=7)
    xt = 0.97 if k == "cers" else 0.04
    ax.text(xt, 0.95, f"random sets:\n$\\rho$ = {rho:+.2f}", transform=ax.transAxes, ha="right" if k == "cers" else "left", va="top", fontsize=6.5)
    ax.axhline(0, color="k", lw=0.4); ax.tick_params(labelsize=6.5, length=2); ax.grid(lw=0.25, alpha=0.5)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color="#b8b8b8", ms=3, label="random (layer-matched)")] + \
    [Line2D([], [], marker="D", ls="", color=col[s], ms=4, label=f"discovered, {n} source") for s, n in (("qspan", "query-span"), ("out", "output-token"), ("last", "last-token"))] + \
    [Line2D([], [], marker="D", ls="", color="white", markeredgecolor="black", mew=0.8, ms=4, label="black edge: referring query")]
fig.supxlabel("image-attention mass of the head-set (mean over its heads)", fontsize=7, y=0.24)
fig.legend(handles=h, fontsize=6, loc="lower center", ncol=2, frameon=False, handletextpad=0.1, columnspacing=0.8, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(pad=0.2, w_pad=0.8, rect=(0, 0.25, 1, 1))
fig.savefig("/mnt/abka03/Projects/vis-head/draft/figures/fig_mass_vs_scores.pdf", bbox_inches="tight", pad_inches=0.02)
print("saved")
