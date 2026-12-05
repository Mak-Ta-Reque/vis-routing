import sys
sys.path.insert(0, "/mnt/abka03/Projects/vis-head")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vis_head.vir import flat_topk_head_selection

LOGS = "/mnt/abka03/Projects/vis-head/logs"
TMP = "/home/abka03/.claude/jobs/942c2ffc/tmp"

cm_scores = np.load(f"{LOGS}/n400_comics_referring_qspan_raw_scores.npy")
co_scores = np.load(f"{LOGS}/n400_coco_referring_qspan_raw_scores.npy")

ks = list(range(1, 101))
overlap_counts = []
disjoint_cm_sizes = []
disjoint_co_sizes = []
overlap_frac = []

for k in ks:
    cm_heads = set(tuple(map(int, h)) for h in flat_topk_head_selection(cm_scores, k))
    co_heads = set(tuple(map(int, h)) for h in flat_topk_head_selection(co_scores, k))
    ov = cm_heads & co_heads
    overlap_counts.append(len(ov))
    disjoint_cm_sizes.append(len(cm_heads - ov))
    disjoint_co_sizes.append(len(co_heads - ov))
    overlap_frac.append(len(ov) / k)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 1.0,
    "axes.grid": True,
    "grid.color": "#ececec",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

ax = axes[0]
ax.plot(ks, overlap_counts, "-", color="#2c3e50", lw=2.2, label="shared (overlap)")
ax.plot(ks, disjoint_cm_sizes, "-", color="#3B6FA0", lw=3.5, label="comics-unique", alpha=0.8)
ax.plot(ks, disjoint_co_sizes, "--", color="#D97D3D", lw=1.8, label="coco-unique (same count, different heads)")
ax.plot(ks, ks, ":", color="#999999", lw=1.2, label="$k$ (reference)")
ax.set_xlabel("head-set size $k$ (top-$k$ per corpus)")
ax.set_ylabel("number of heads")
ax.set_title("Head-count breakdown: shared vs.\\ corpus-unique")
ax.legend(fontsize=9.5, loc="upper left")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

ax2 = axes[1]
ax2.plot(ks, overlap_frac, "-", color="#2c3e50", lw=2.2)
ax2.axhline(1.0, color="black", lw=0.6)
ax2.set_xlabel("head-set size $k$ (top-$k$ per corpus)")
ax2.set_ylabel("overlap fraction (shared / $k$)")
ax2.set_title("comics_referring_qspan vs.\\ coco_referring_qspan\noverlap fraction, Qwen3-VL-8B-Instruct")
ax2.set_ylim(0, 1.05)
for spine in ["top", "right"]:
    ax2.spines[spine].set_visible(False)

fig.tight_layout()
fig.savefig(f"{TMP}/fig_overlap_vs_k.pdf", bbox_inches="tight")
fig.savefig(f"{TMP}/fig_overlap_vs_k.png", dpi=150, bbox_inches="tight")
print("saved fig_overlap_vs_k")

# print a few key values
for k in [1, 5, 10, 20, 50, 100]:
    i = k - 1
    print(f"k={k:3d}: overlap={overlap_counts[i]:3d} ({overlap_frac[i]:.0%})  "
          f"disjoint_cm={disjoint_cm_sizes[i]:3d}  disjoint_co={disjoint_co_sizes[i]:3d}")
