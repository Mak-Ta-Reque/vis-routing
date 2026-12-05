"""Regenerate fig_head_overlap_heatmap.pdf and fig_head_overlap_all_models.pdf with
current, consistent naming (ord-last / ref-qspan / ref-out, matching \\vir/\\virrq/\\virro)
instead of the legacy 'VIR/Gaze' / 'VRH-input' / 'VRH-output' labels baked into the
original images. Pure numpy on cached discovery score matrices -- no GPU needed."""
import sys
sys.path.insert(0, "/mnt/abka03/Projects/vis-head")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vis_head.vir import flat_topk_head_selection

TOP_K = 20
LOGS = "/mnt/abka03/Projects/vis-head/logs"
TMP = "/home/abka03/.claude/jobs/942c2ffc/tmp"


def load_heads(path, k=TOP_K):
    scores = np.load(path)
    heads = flat_topk_head_selection(scores, k)
    return set((int(l), int(h)) for l, h in heads)


# ---------------- Figure 1: fig_head_overlap_heatmap (single model, multiple corpora) ----------------
# ord-last (the Gaze Heads convention) discovered on 4 independent corpora, vs. the
# referring-query score's two attention-source variants (ref-qspan, ref-out), all on
# Qwen3-VL-8B-Instruct, top-20 heads.
METHODS_1 = {
    "ord-last (comics)": f"{LOGS}/vir_vrh_swap_vir_hstrip_comics_raw_scores.npy",
    "ord-last (coco-hstrip)": f"{LOGS}/vir_vrh_swap_vir_hstrip_raw_scores.npy",
    "ord-last (imagenet-grid)": f"{LOGS}/unified_corpus_vir_qwen3_vl_instruct_raw_scores.npy",
    "ref-out (coco-grounding)": f"{LOGS}/vrh_paper_reproduction_qwen3_vl_instruct_coco_grounding_raw_scores.npy",
    "ref-qspan (coco)": f"{LOGS}/unified_corpus_vrh_input_qwen3_vl_instruct_raw_scores.npy",
    "ref-out (coco)": f"{LOGS}/unified_corpus_vrh_output_qwen3_vl_instruct_raw_scores.npy",
}
# Note: `vrh_paper_reproduction_...coco_grounding` was originally mis-assumed to be a 4th
# ord-last corpus (matching its filename's superficial similarity to the others); its
# actual overlap pattern (high with ref-out, low with every ord-last variant) shows it is
# in fact a second ref-out reproduction on a different corpus, and is labeled as such.

head_sets_1 = {}
for name, path in METHODS_1.items():
    try:
        head_sets_1[name] = load_heads(path)
        print(f"{name}: {len(head_sets_1[name])} heads  ({path})")
    except FileNotFoundError as e:
        print(f"SKIP {name}: {e}")

labels_1 = list(head_sets_1.keys())
n1 = len(labels_1)
overlap_1 = np.zeros((n1, n1), dtype=int)
for i, li in enumerate(labels_1):
    for j, lj in enumerate(labels_1):
        overlap_1[i, j] = len(head_sets_1[li] & head_sets_1[lj])

fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(overlap_1, cmap="Blues", vmin=0, vmax=TOP_K)
ax.set_xticks(range(n1)); ax.set_xticklabels(labels_1, rotation=40, ha="right", fontsize=8.5)
ax.set_yticks(range(n1)); ax.set_yticklabels(labels_1, fontsize=8.5)
for i in range(n1):
    for j in range(n1):
        v = overlap_1[i, j]
        color = "white" if v > TOP_K * 0.6 else "black"
        ax.text(j, i, str(v), ha="center", va="center", fontsize=9, color=color)
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label(f"heads shared (out of top-{TOP_K})", fontsize=9)
ax.set_title(f"Pairwise top-{TOP_K} head overlap, six discovery methods\n(Qwen3-VL-8B-Instruct)", fontsize=11)
fig.tight_layout()
fig.savefig(f"{TMP}/fig_head_overlap_heatmap_v2.pdf", bbox_inches="tight")
fig.savefig(f"{TMP}/fig_head_overlap_heatmap_v2.png", dpi=150, bbox_inches="tight")
print("saved fig_head_overlap_heatmap_v2")
plt.close(fig)

# ---------------- Figure 2: fig_head_overlap_all_models (8 extension models, top-100) ----------------
TOP_K2 = 100
MODELS = [
    ("qwen3_vl_2b_instruct", "Qwen3-VL-2B"),
    ("qwen3_vl_4b_instruct", "Qwen3-VL-4B"),
    ("qwen3_vl_32b_instruct", "Qwen3-VL-32B"),
    ("qwen2_vl_7b", "Qwen2-VL-7B"),
    ("qwen3_5_9b", "Qwen3.5-9B"),
    ("gemma4_e4b_it", "Gemma-4-E4B-it"),
    ("ovis15_llama3_8b", "Ovis1.5-Llama3-8B"),
    ("internvl35_14b", "InternVL3.5-14B"),
]

rows = []
rng = np.random.RandomState(0)
for model_key, model_label in MODELS:
    vir_path = f"{LOGS}/unified_corpus_vir_{model_key}_raw_scores.npy"
    vin_path = f"{LOGS}/unified_corpus_vrh_input_{model_key}_raw_scores.npy"
    vout_path = f"{LOGS}/unified_corpus_vrh_output_{model_key}_raw_scores.npy"
    try:
        vir_scores = np.load(vir_path)
    except FileNotFoundError:
        print(f"SKIP {model_label}: missing ord-last scores")
        continue
    ord_last = load_heads(vir_path, TOP_K2)
    n_layers, n_heads = vir_scores.shape
    all_pairs = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    random_ctrl = set(rng.sample(all_pairs, min(TOP_K2, len(all_pairs))) if hasattr(rng, "sample") else [])
    if not random_ctrl:
        idx = rng.choice(len(all_pairs), size=min(TOP_K2, len(all_pairs)), replace=False)
        random_ctrl = set(all_pairs[i] for i in idx)
    row = {"model": model_label, "ord_last": ord_last, "random": random_ctrl}
    try:
        row["ref_qspan"] = load_heads(vin_path, TOP_K2)
        row["ref_out"] = load_heads(vout_path, TOP_K2)
    except FileNotFoundError:
        row["ref_qspan"] = None
        row["ref_out"] = None
        print(f"{model_label}: no ref-qspan/ref-out scores (matches known null/harmful VRH result for this model)")
    rows.append(row)
    print(f"{model_label}: loaded")

n_models = len(rows)
fig, axes = plt.subplots(2, (n_models + 1) // 2, figsize=(4.2 * ((n_models + 1) // 2), 8.4))
axes = axes.flatten()
pair_labels = ["ord-last\nvs ref-qspan", "ord-last\nvs ref-out", "ref-qspan\nvs ref-out",
               "random\nvs ord-last", "random\nvs ref-qspan"]

for ax, row in zip(axes, rows):
    if row["ref_qspan"] is None:
        vals = [None, None, None, len(row["ord_last"] & row["random"]), None]
    else:
        vals = [
            len(row["ord_last"] & row["ref_qspan"]),
            len(row["ord_last"] & row["ref_out"]),
            len(row["ref_qspan"] & row["ref_out"]),
            len(row["ord_last"] & row["random"]),
            len(row["ref_qspan"] & row["random"]),
        ]
    plot_vals = [v if v is not None else 0 for v in vals]
    colors = ["#1f77b4" if v is not None else "#dddddd" for v in vals]
    bars = ax.bar(range(len(pair_labels)), plot_vals, color=colors)
    for b, v, orig in zip(bars, plot_vals, vals):
        if orig is None:
            ax.text(b.get_x() + b.get_width() / 2, 3, "N/A", ha="center", va="bottom",
                     fontsize=8, color="#999999", rotation=90)
            continue
        ax.text(b.get_x() + b.get_width() / 2, v + 1, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(pair_labels)))
    ax.set_xticklabels(pair_labels, fontsize=7, rotation=0)
    ax.set_ylim(0, TOP_K2 * 1.15)
    ax.set_title(row["model"], fontsize=10)
    ax.set_ylabel(f"heads shared /{TOP_K2}", fontsize=8)

for ax in axes[len(rows):]:
    ax.axis("off")

fig.suptitle(f"Pairwise top-{TOP_K2} head overlap across 8 extension models\n"
             "(hatched bars: ref-qspan/ref-out not available for this model)", fontsize=12, y=1.0)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(f"{TMP}/fig_head_overlap_all_models_v2.pdf", bbox_inches="tight")
fig.savefig(f"{TMP}/fig_head_overlap_all_models_v2.png", dpi=150, bbox_inches="tight")
print("saved fig_head_overlap_all_models_v2")
