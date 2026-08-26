#!/usr/bin/env python3
"""New eval task: MCQ pointing game on a COCO 2x2 grid (doesn't exist
elsewhere in this codebase -- prior MCQ evals only ever used ImageNet-grid
data). Cells are distinct-category COCO objects (via vis_head.coco's own
`select_target_objects`, which already filters for single-instance,
unambiguous category-per-image annotations), center-cropped to square and
tiled 2x2 -- same MCQ mechanics (exact-match forced choice, layer-matched
adaptive R_CTRL<=19 control) as the ImageNet-grid MCQ scripts (19-32).

Takes --gaze-ranking so it can be run for any discovered head ranking;
compares two specific rankings this session (comics vs. the new ImageNet
1x6 named-object raw-mass ranking) by running this script twice.

Usage:
    python experiments/34_mcq_r19_coco_grid_2x2_qwen3.py \
        --gaze-ranking /path/to/head_ranking.json --method-name comics
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats
from tqdm.auto import tqdm

REPO_ROOT = Path("/mnt/abka03/Projects/vis-head")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vis_head.common import DEFAULT_SEED, dump_json, make_output_paths
from vis_head.coco import DEFAULT_COCO_ROOT, SelectionConfig, load_coco_index, select_target_objects
from vis_head.vir import load_head_ranking
from vis_head.modeling import decode_generated_text, find_image_token_range, load_model_and_processor, model_dims, prepare_inputs, run_generation
from vis_head.regions import assign_grid_cells_to_tokens, region_positions_from_ids
from vis_head.steering import (
    assert_layer_histogram_matches, group_heads_by_layer, intervention_positions,
    layer_matched_random_controls, make_static_attention_mask_hook,
    permutation_pvalue_floor, register_mask_hooks, remove_handles,
)

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
DEVICE = "cuda:0"
SEED = DEFAULT_SEED

TOP_K_HEADS = 100
N_CONTROLS_MAX = 19
MAX_PAIRWISE_OVERLAP = 0.5
MAX_ATTEMPTS = 500

ROWS, COLS = 2, 2
N_CELLS = ROWS * COLS
N_SAMPLES = 100
CELL_SIZE = 256
GAP = 6
N_OPTIONS = 4
MAX_NEW_TOKENS = 6
OPTION_LETTERS = ["A", "B", "C", "D"][:N_OPTIONS]


def _center_crop_square(image: Image.Image, size: int) -> Image.Image:
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.LANCZOS)


def _assemble_grid(cell_images, rows, cols, cell_size, gap) -> Image.Image:
    width = cols * cell_size + (cols - 1) * gap
    height = rows * cell_size + (rows - 1) * gap
    grid = Image.new("RGB", (width, height), (255, 255, 255))
    for idx, image in enumerate(cell_images):
        r, c = divmod(idx, cols)
        grid.paste(image, (c * (cell_size + gap), r * (cell_size + gap)))
    return grid


def build_coco_grid_sample(targets, rng, rows=ROWS, cols=COLS, cell_size=CELL_SIZE, gap=GAP):
    n_cells = rows * cols
    by_category: dict[str, list] = {}
    for t in targets:
        by_category.setdefault(t.category_name, []).append(t)
    categories = list(by_category.keys())
    chosen_cats = [categories[i] for i in rng.choice(len(categories), size=n_cells, replace=False)]
    chosen_targets = [by_category[c][int(rng.randint(len(by_category[c])))] for c in chosen_cats]

    cell_images = [_center_crop_square(Image.open(t.image_path).convert("RGB"), cell_size) for t in chosen_targets]
    grid_image = _assemble_grid(cell_images, rows, cols, cell_size, gap)

    target_cell = int(rng.randint(n_cells))
    correct_name = chosen_cats[target_cell]
    other_names = [c for i, c in enumerate(chosen_cats) if i != target_cell]
    n_distractors = min(N_OPTIONS - 1, len(other_names))
    distractor_idx = rng.choice(len(other_names), size=n_distractors, replace=False)
    distractors = [other_names[i] for i in distractor_idx]
    options = [correct_name] + distractors
    order = rng.permutation(len(options))
    options = [options[i] for i in order]
    correct_letter = OPTION_LETTERS[int(np.where(order == 0)[0][0])]
    option_lines = "  ".join(f"{letter}) {name}" for letter, name in zip(OPTION_LETTERS[:len(options)], options))
    prompt = f"Which of the following is shown in this image? {option_lines}. Answer with only the letter."
    return {"grid": grid_image, "target_cell": target_cell, "options": options, "correct_letter": correct_letter,
            "prompt": prompt, "rows": rows, "cols": cols}


def extract_letter(text, valid_letters):
    match = re.search(r"\b([" + "".join(valid_letters) + r"])\b", text.upper())
    return match.group(1) if match else None


def run_mcq(model, processor, n_query_heads, spatial_merge, heads_by_layer, sample):
    rows, cols = sample["rows"], sample["cols"]
    n_cells = rows * cols
    inputs = prepare_inputs(processor, sample["grid"], sample["prompt"], DEVICE)
    prompt_length = int(inputs["input_ids"].shape[1])

    handles = []
    if heads_by_layer is not None:
        img_start, img_end = find_image_token_range(inputs, processor)
        region_ids, _ = assign_grid_cells_to_tokens(
            image_grid_thw=inputs["image_grid_thw"], rows=rows, cols=cols, spatial_merge=spatial_merge)
        positions = region_positions_from_ids(img_start=img_start, region_ids=region_ids, n_regions=n_cells)
        target_positions = positions[sample["target_cell"]]
        other_positions = [p for i in range(n_cells) if i != sample["target_cell"] for p in positions[i]]
        suppress_positions, boost_positions, pad = intervention_positions(
            mode="boost_suppress", target_positions=target_positions, other_image_positions=other_positions,
            img_start=img_start, img_end=img_end, prompt_length=prompt_length)
        hook_by_layer = {
            layer_idx: make_static_attention_mask_hook(
                head_indices=heads, suppress_positions=suppress_positions, boost_positions=boost_positions,
                n_query_heads=n_query_heads, device=DEVICE, decode_only=False, pad_with_suppress=pad)
            for layer_idx, heads in heads_by_layer.items()
        }
        handles = register_mask_hooks(model, hook_by_layer)

    try:
        sequences = run_generation(model=model, inputs=inputs, max_new_tokens=MAX_NEW_TOKENS)
    finally:
        remove_handles(handles)

    text = decode_generated_text(processor, sequences, prompt_length)
    valid_letters = OPTION_LETTERS[: len(sample["options"])]
    predicted = extract_letter(text, valid_letters)
    correct = predicted == sample["correct_letter"]
    return {"text": text, "predicted": predicted, "correct": correct}


def mcnemar_p(cond_a, cond_b):
    b = sum(1 for a, c in zip(cond_a, cond_b) if not a["correct"] and c["correct"])
    c = sum(1 for a, c in zip(cond_a, cond_b) if a["correct"] and not c["correct"])
    n_discordant = b + c
    if n_discordant == 0:
        return float("nan"), b, c
    stat = (abs(b - c) - 1) ** 2 / n_discordant
    return float(stats.chi2.sf(stat, df=1)), b, c


def parse_args():
    p = argparse.ArgumentParser(description="MCQ pointing game on a COCO 2x2 grid, adaptive R_CTRL<=19.")
    p.add_argument("--gaze-ranking", type=str, required=True)
    p.add_argument("--method-name", type=str, default="")
    p.add_argument("--coco-root", type=str, default=str(DEFAULT_COCO_ROOT))
    p.add_argument("--output-name", type=str, default="")
    return p.parse_args()


def main():
    args = parse_args()
    ranking_path = Path(args.gaze_ranking)
    method_name = args.method_name or ranking_path.stem.replace("_head_ranking", "")

    print(f"Model: {MODEL_ID}")
    print(f"Gaze ranking: {ranking_path}  method={method_name}")

    model, processor = load_model_and_processor(model_id=MODEL_ID, device=DEVICE)
    n_layers, n_query_heads, spatial_merge = model_dims(model)
    print(f"{n_layers} layers x {n_query_heads} heads")

    gaze_heads = load_head_ranking(ranking_path, top_k=TOP_K_HEADS)
    gaze_heads = [(int(l), int(h)) for l, h in gaze_heads]
    gaze_by_layer = group_heads_by_layer(gaze_heads)
    print(f"Using top-{TOP_K_HEADS} heads across {len(gaze_by_layer)} layers: {sorted(gaze_by_layer.keys())}")

    print("Loading COCO index / selecting unambiguous single-category targets...")
    index = load_coco_index(Path(args.coco_root))
    targets = select_target_objects(index, SelectionConfig(seed=SEED, max_per_category=200))
    cat_counts = {}
    for t in targets:
        cat_counts[t.category_name] = cat_counts.get(t.category_name, 0) + 1
    usable_cats = [c for c, n in cat_counts.items() if n >= 1]
    print(f"{len(targets)} usable COCO targets across {len(usable_cats)} categories")

    rng_ctrl = np.random.RandomState(SEED)
    selected_set = set(gaze_heads)
    accepted_draws, accepted_sets = [], []
    attempts = 0
    capped_layers = {}
    while len(accepted_draws) < N_CONTROLS_MAX and attempts < MAX_ATTEMPTS:
        attempts += 1
        draw_batch, capped = layer_matched_random_controls(
            selected_heads=gaze_heads, n_layers=n_layers, n_heads=n_query_heads,
            n_controls=1, rng=rng_ctrl, cap_to_available=True,
        )
        capped_layers = capped
        candidate_set = set(draw_batch[0])
        max_overlap = max((len(candidate_set & s) / max(len(candidate_set), 1) for s in accepted_sets), default=0.0)
        if max_overlap <= MAX_PAIRWISE_OVERLAP:
            accepted_draws.append(draw_batch[0])
            accepted_sets.append(candidate_set)

    n_controls = len(accepted_draws)
    print(f"Adaptive R_CTRL: accepted {n_controls}/{N_CONTROLS_MAX} draws in {attempts} attempts.")
    for draw in accepted_draws:
        assert_layer_histogram_matches(gaze_heads, draw, capped_layers=capped_layers)
    control_by_layer = [group_heads_by_layer(draw) for draw in accepted_draws]

    conditions = {"no_cue": None, "gaze_top100": gaze_by_layer}
    for i, cbl in enumerate(control_by_layer):
        conditions[f"layer_matched_ctrl{i}"] = cbl
    control_cond_names = [f"layer_matched_ctrl{i}" for i in range(n_controls)]

    rng = np.random.RandomState(SEED)
    cond_results = {c: [] for c in conditions}
    for _ in tqdm(range(N_SAMPLES), desc="MCQ [COCO 2x2]"):
        sample = build_coco_grid_sample(targets, rng, rows=ROWS, cols=COLS, cell_size=CELL_SIZE, gap=GAP)
        for cond_name, heads_by_layer in conditions.items():
            cond_results[cond_name].append(run_mcq(model, processor, n_query_heads, spatial_merge, heads_by_layer, sample))

    accs = {c: float(np.mean([r["correct"] for r in cond_results[c]])) for c in conditions}
    print("  " + "  ".join(f"{c}={a:.3f}" for c, a in accs.items()), flush=True)

    p_gaze_vs_nocue, _, _ = mcnemar_p(cond_results["no_cue"], cond_results["gaze_top100"])
    control_accs = [accs[c] for c in control_cond_names]
    control_mean = float(np.mean(control_accs)) if control_accs else float("nan")
    control_std = float(np.std(control_accs)) if control_accs else float("nan")
    n_ctrl_beats = sum(1 for a in control_accs if a >= accs["gaze_top100"])
    p_perm = max(n_ctrl_beats, 1) / (n_controls + 1) if n_ctrl_beats > 0 else permutation_pvalue_floor(n_controls)

    print(f"\nCOCO 2x2: no_cue={accs['no_cue']:.3f}  gaze_top100={accs['gaze_top100']:.3f}  "
          f"ctrl_mean={control_mean:.3f} ctrl_std={control_std:.3f} n_controls={n_controls}  "
          f"p(gaze vs no_cue)={p_gaze_vs_nocue:.3e}  p(gaze vs ctrl, perm)={p_perm:.4f}  "
          f"controls_beating_gaze={n_ctrl_beats}/{n_controls}")

    output_name = args.output_name or f"mcq_r19_coco_grid_2x2_{method_name}_qwen3"
    outputs = make_output_paths(output_name)
    dump_json(outputs.logs_dir / "summary.json", {
        "config": {"model_id": MODEL_ID, "gaze_ranking_path": str(ranking_path), "method_name": method_name,
                   "top_k_heads": TOP_K_HEADS, "n_controls_max": N_CONTROLS_MAX, "n_controls_used": n_controls,
                   "max_pairwise_overlap": MAX_PAIRWISE_OVERLAP, "rows": ROWS, "cols": COLS,
                   "n_samples": N_SAMPLES, "n_options": N_OPTIONS, "seed": SEED,
                   "capped_layers": {str(k): v for k, v in capped_layers.items()}},
        "no_cue_acc": accs["no_cue"], "gaze_top100_acc": accs["gaze_top100"],
        "control_accuracies": control_accs, "control_mean": control_mean, "control_std": control_std,
        "n_controls_beating_gaze": n_ctrl_beats, "permutation_p_value": p_perm,
        "permutation_p_value_floor": permutation_pvalue_floor(n_controls) if n_controls else None,
        "p_gaze_vs_nocue_mcnemar": p_gaze_vs_nocue,
    })
    print(f"\nSaved to {outputs.logs_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
