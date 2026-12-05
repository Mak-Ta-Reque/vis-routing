# Main-text Figure 2: 12 discovery settings, discovered head-set vs 20 layer-matched random head-sets,
# NCS (left) and corrected CERS (right). Missing settings are drawn as "pending".
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman"], "pdf.fonttype": 42, "font.size": 7})
R = "/mnt/abka03/Projects/vis-head/logs/"
cers = pd.concat([pd.read_csv(R + f) for f in ["e1fixed_cers_qwen3_vl_instruct_gpu3.csv", "e1fixed_cers_qwen3_vl_instruct_local.csv"]])
cers = cers[cers.control_type.str.startswith("A")].set_index("cell")
n1 = pd.read_csv(R + "e1_random_ensembles_gpu0_comics.csv").rename(columns={"real_nec": "real_ncs", "control_nec_mean": "control_ncs_mean", "control_nec_std": "control_ncs_std"})
n2 = pd.concat([pd.read_csv(R + "e1_random_ensembles_remote_coco_remaining.csv"), pd.read_csv(R + "e1_random_ensembles_local_refqsp_n400.csv")])
ncs = pd.concat([n1, n2]); ncs = ncs[ncs.control_type.str.startswith("A")].drop_duplicates("cell").set_index("cell")
order = [f"{c}_{q}_{s}" for c in ["comics", "coco"] for q in ["ordinal", "referring"] for s in ["last", "out", "qspan"]]
lab = lambda k: k.replace("comics", "cm").replace("coco", "co").replace("ordinal", "ord").replace("referring", "ref").replace("qspan", "qsp").replace("_", "-")
col = {"last": "#e69f00", "qspan": "#c0392b", "out": "#2e6da4"}
fig, axes = plt.subplots(1, 2, figsize=(397.5/72, 1.85), sharey=True)
y = np.arange(len(order))[::-1]
for ax, df, rc, mc, sc, title in [(axes[0], ncs, "real_ncs", "control_ncs_mean", "control_ncs_std", "NCS (necessity)"),
                                   (axes[1], cers, "real_cers", "control_cers_mean", "control_cers_std", "CERS (steerability)")]:
    for yi, k in zip(y, order):
        s = k.split("_")[-1]
        if k not in df.index:
            ax.text(0.0, yi, "pending", va="center", fontsize=6, color="#555"); continue
        m, sd, r = df.loc[k, mc], df.loc[k, sc], df.loc[k, rc]
        ax.plot([m - sd, m + sd], [yi, yi], color="#bbbbbb", lw=4, solid_capstyle="butt", zorder=1)
        ax.plot(m, yi, "|", color="#666", ms=7, zorder=2)
        ax.plot(r, yi, "o", color=col[s], ms=4.5, zorder=3, mec="black" if "referring" in k else col[s], mew=0.6)
    ax.axvline(0, color="black", lw=0.5); ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6.5); ax.grid(axis="x", lw=0.3, alpha=0.5)
axes[0].set_yticks(y); axes[0].set_yticklabels([lab(k) for k in order], fontsize=6.5)
axes[0].set_xlabel("NCS", fontsize=7)
axes[1].set_xlabel("CERS", fontsize=7)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
h = [Line2D([], [], marker="o", ls="", color=col[s], label={"last": "last token", "qspan": "query span", "out": "output tokens"}[s], ms=4.5) for s in ("qspan", "out", "last")] + \
    [Line2D([], [], marker="o", ls="", color="white", markeredgecolor="black", mew=0.8, ms=4.5, label="referring query"),
     Patch(facecolor="#bbbbbb", edgecolor="none", label="random sets: mean $\\pm$ SD")]
fig.legend(handles=h, fontsize=6, loc="lower center", ncol=5, frameon=False, handletextpad=0.5, handlelength=1.2, columnspacing=1.2, bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1))
plt.savefig("/mnt/abka03/Projects/vis-head/draft/figures/fig_main_12setting_controls.pdf", bbox_inches="tight", pad_inches=0.02)
print("missing CERS:", [k for k in order if k not in cers.index], "missing NCS:", [k for k in order if k not in ncs.index])
