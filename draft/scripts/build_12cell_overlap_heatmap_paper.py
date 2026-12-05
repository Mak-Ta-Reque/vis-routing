"""12x12 top-100 head overlap heatmap for the main text, drawn at its printed size
(0.72 * 397.5 pt text width) in the paper's font (Times = Nimbus Roman), no title."""
import sys
sys.path.insert(0, "/mnt/abka03/Projects/vis-head")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vis_head.vir import flat_topk_head_selection

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "font.size": 8})
TOP_K, LOGS = 100, "/mnt/abka03/Projects/vis-head/logs"
CONDITIONS = [(f"{cs}-{qs}-{ss}", f"{c}_{q}_{s}") for c, cs in [("comics", "cm"), ("coco", "co")]
              for q, qs in [("ordinal", "ord"), ("referring", "ref")] for s, ss in [("last", "last"), ("out", "out"), ("qspan", "qsp")]]
sets = {l: set(map(tuple, np.array(flat_topk_head_selection(np.load(f"{LOGS}/n400_{f}_raw_scores.npy"), TOP_K)).tolist())) for l, f in CONDITIONS}
labels = [l for l, _ in CONDITIONS]; n = len(labels)
ov = np.array([[len(sets[a] & sets[b]) for b in labels] for a in labels])

W = 0.72 * 397.5 / 72                       # printed width in inches
fig, ax = plt.subplots(figsize=(W, W * 0.86))
im = ax.imshow(ov, cmap="Blues", vmin=0, vmax=TOP_K)
ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=50, ha="right", rotation_mode="anchor", fontsize=8)
ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=8)
ax.tick_params(length=2, pad=2)
for i in range(n):
    for j in range(n):
        ax.text(j, i, str(ov[i, j]), ha="center", va="center", fontsize=6.5, color="white" if ov[i, j] > 60 else "black")
ax.axhline(5.5, color="#333", lw=0.9); ax.axvline(5.5, color="#333", lw=0.9)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("heads shared (of top-100)", fontsize=8); cb.ax.tick_params(labelsize=7.5, length=2)
fig.tight_layout(pad=0.2)
out = "/mnt/abka03/Projects/vis-head/draft/figures/fig_12cell_overlap_heatmap_main.pdf"
fig.savefig(out, bbox_inches="tight", pad_inches=0.02); print("saved", out, ov[labels.index('cm-ref-qsp'), labels.index('co-ref-qsp')], ov[labels.index('cm-ord-last'), labels.index('cm-ref-qsp')], ov[~np.eye(n, dtype=bool)].min())
