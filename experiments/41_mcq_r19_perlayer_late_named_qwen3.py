#!/usr/bin/env python3
"""Head-to-head discovery-corpus comparison, second cell of the 2x2 grid
(discovery corpus x eval task): same as experiment 19, but the heads are
discovered on the ImageNet-grid corpus instead of the raw COMICS corpus
(logs/gaze_discovery_imagenet_snr/gaze_head_ranking.json), evaluated on the
SAME MCQ/ImageNet-grid pointing-game task the heads were discovered on
("home turf"). Same model (Qwen3-VL-8B-Instruct), same steering mechanism,
same layer-matched R_CTRL control as experiment 19 -- only the ranking file
differs.

Conditions per grid size:
  - no_cue        : no steering, no location info in the prompt (baseline)
  - gaze_top100   : steered with the real gaze-score top-100 heads
  - layer_matched_ctrl{0..R_CTRL-1} : steered with R_CTRL independent
    random head sets, each matching gaze_top100's exact per-layer histogram
    (vis_head.steering.layer_matched_random_controls)

No location_cue condition here -- deliberately dropped since the point is
to compare the real heads against a depth-matched random draw, not against
a language-only localization skill.

Usage:
    python experiments/19_mcq_layer_matched_control_gazehead_qwen3.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path("/mnt/abka03/Projects/vis-head")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy import stats
from tqdm.auto import tqdm

from vis_head.common import DEFAULT_SEED, dump_json, make_output_paths
from vis_head.vir import load_head_ranking
from vis_head.imagenet_grid import DEFAULT_IMAGENET_ROOT, list_val_class_dirs, load_class_names, sample_grid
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

GAZE_RANKING_PATH = Path("/mnt/abka03/Projects/vis-head/logs/rawmass_perlayer_named_late/raw_mass_head_ranking.json")
TOP_K_HEADS = 105  # per-layer quota: top-7 of each layer in L20-34 only (matching where comics/COCO naturally concentrate)
N_CONTROLS = 19  # max needed for a permutation p-value floor below 0.05 (1/(19+1)=0.05); layer_matched_random_controls' cap_to_available=True already reduces the per-layer draw (not the control COUNT) if a layer lacks enough non-selected heads

GRID_SIZES = [2]  # 2x2 only, for direct comparison against the COCO-2x2-grid result
N_SAMPLES_PER_SIZE = 100
CELL_SIZE = 256
N_OPTIONS = 4
MAX_NEW_TOKENS = 6
OPTION_LETTERS = ["A", "B", "C", "D", "E", "F"][:N_OPTIONS]


def build_mcq_sample(rows, cols, rng, class_dirs, class_names):
    n_cells = rows * cols
    grid = sample_grid(rows=rows, cols=cols, cell_size=CELL_SIZE, rng=rng,
                        class_dirs=class_dirs, class_names=class_names)
    target_cell = int(rng.randint(n_cells))
    correct_name = grid.cell_names[target_cell]
    other_names = [n for i, n in enumerate(grid.cell_names) if i != target_cell]
    n_distractors = min(N_OPTIONS - 1, len(other_names))
    distractor_idx = rng.choice(len(other_names), size=n_distractors, replace=False)
    distractors = [other_names[i] for i in distractor_idx]
    options = [correct_name] + distractors
    order = rng.permutation(len(options))
    options = [options[i] for i in order]
    correct_letter = OPTION_LETTERS[int(np.where(order == 0)[0][0])]
    option_lines = "  ".join(f"{letter}) {name}" for letter, name in zip(OPTION_LETTERS[:len(options)], options))
    prompt = f"Which of the following is shown in this image? {option_lines}. Answer with only the letter."
    return {"grid": grid, "target_cell": target_cell, "options": options, "correct_letter": correct_letter,
            "prompt": prompt, "rows": rows, "cols": cols}


def extract_letter(text, valid_letters):
    match = re.search(r"\b([" + "".join(valid_letters) + r"])\b", text.upper())
    return match.group(1) if match else None


def run_mcq(model, processor, n_query_heads, spatial_merge, heads_by_layer, sample):
    """heads_by_layer=None -> no_cue baseline, no steering."""
    rows, cols = sample["rows"], sample["cols"]
    n_cells = rows * cols
    inputs = prepare_inputs(processor, sample["grid"].grid, sample["prompt"], DEVICE)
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


def main():
    global N_CONTROLS
    print(f"Model: {MODEL_ID}")
    print(f"Gaze ranking: {GAZE_RANKING_PATH}  top_k={TOP_K_HEADS}  n_controls={N_CONTROLS}")

    model, processor = load_model_and_processor(model_id=MODEL_ID, device=DEVICE)
    n_layers, n_query_heads, spatial_merge = model_dims(model)
    print(f"{n_layers} layers x {n_query_heads} heads")

    gaze_heads = load_head_ranking(GAZE_RANKING_PATH, top_k=TOP_K_HEADS)
    gaze_heads = [(int(l), int(h)) for l, h in gaze_heads]
    gaze_by_layer = group_heads_by_layer(gaze_heads)
    print(f"Using top-{TOP_K_HEADS} gaze heads across {len(gaze_by_layer)} layers: {sorted(gaze_by_layer.keys())}")

    # Adaptive R_CTRL: draw up to N_CONTROLS (max=19) independent
    # layer-matched control sets, but only ACCEPT a draw if its head-overlap
    # with every already-accepted draw is <=MAX_PAIRWISE_OVERLAP. A strict
    # zero-overlap ("fully disjoint") requirement caps out at 1 here (layer
    # 24 has 14/100 top heads in only 32 total, leaving 18 non-selected --
    # not enough for 2 disjoint 14-head draws), so a soft overlap threshold
    # is used instead: accept draws that are still meaningfully DIFFERENT
    # (at most half their heads in common with any prior accepted draw)
    # rather than requiring total non-overlap. Stops early (fewer than 19)
    # once no more acceptable draw is found within the retry budget.
    MAX_PAIRWISE_OVERLAP = 0.5
    MAX_ATTEMPTS = 500
    selected_set = set(gaze_heads)
    capped_layers: dict[int, tuple[int, int]] = {}
    rng_ctrl = np.random.RandomState(SEED)
    accepted_draws: list[list[tuple[int, int]]] = []
    accepted_sets: list[set] = []
    attempts = 0
    while len(accepted_draws) < N_CONTROLS and attempts < MAX_ATTEMPTS:
        attempts += 1
        draw_batch, capped = layer_matched_random_controls(
            selected_heads=gaze_heads, n_layers=n_layers, n_heads=n_query_heads,
            n_controls=1, rng=rng_ctrl, cap_to_available=True,
        )
        capped_layers = capped
        candidate = draw_batch[0]
        candidate_set = set(candidate)
        max_overlap = 0.0
        for prev_set in accepted_sets:
            overlap = len(candidate_set & prev_set) / max(len(candidate_set), 1)
            max_overlap = max(max_overlap, overlap)
        if max_overlap <= MAX_PAIRWISE_OVERLAP:
            accepted_draws.append(candidate)
            accepted_sets.append(candidate_set)

    control_draws = accepted_draws
    n_controls_used = len(control_draws)
    print(f"Adaptive R_CTRL: accepted {n_controls_used}/{N_CONTROLS} draws "
          f"(max pairwise overlap <= {MAX_PAIRWISE_OVERLAP}) in {attempts} attempts.")
    for draw in control_draws:
        assert_layer_histogram_matches(gaze_heads, draw, capped_layers=capped_layers)
    if capped_layers:
        print(f"Capped layers: {capped_layers}")
    control_by_layer = [group_heads_by_layer(draw) for draw in control_draws]

    conditions = {"no_cue": None, "gaze_top100": gaze_by_layer}
    for i, cbl in enumerate(control_by_layer):
        conditions[f"layer_matched_ctrl{i}"] = cbl
    control_cond_names = [f"layer_matched_ctrl{i}" for i in range(n_controls_used)]
    N_CONTROLS = n_controls_used

    class_dirs = list_val_class_dirs(DEFAULT_IMAGENET_ROOT)
    class_names = load_class_names(DEFAULT_IMAGENET_ROOT)

    results_by_size = {}
    for k in GRID_SIZES:
        rng = np.random.RandomState(SEED + k)
        cond_results = {c: [] for c in conditions}
        for _ in tqdm(range(N_SAMPLES_PER_SIZE), desc=f"MCQ [{k}x{k}]"):
            sample = build_mcq_sample(k, k, rng, class_dirs, class_names)
            for cond_name, heads_by_layer in conditions.items():
                cond_results[cond_name].append(
                    run_mcq(model, processor, n_query_heads, spatial_merge, heads_by_layer, sample)
                )
        results_by_size[k] = cond_results
        accs = {c: np.mean([r["correct"] for r in cond_results[c]]) for c in conditions}
        print(f"  [{k}x{k}] " + "  ".join(f"{c}={a:.3f}" for c, a in accs.items()), flush=True)

    chance_rate = 1.0 / N_OPTIONS
    print(f"\nChance rate: {chance_rate:.3f}\n")

    summary_rows = []
    for k in GRID_SIZES:
        cond_results = results_by_size[k]
        accs = {c: float(np.mean([r["correct"] for r in cond_results[c]])) for c in conditions}
        p_gaze_vs_nocue, _, _ = mcnemar_p(cond_results["no_cue"], cond_results["gaze_top100"])

        control_accs = [accs[c] for c in control_cond_names]
        control_mean = float(np.mean(control_accs))
        control_std = float(np.std(control_accs))
        n_ctrl_beats = sum(1 for a in control_accs if a >= accs["gaze_top100"])
        p_perm = max(n_ctrl_beats, 1) / (N_CONTROLS + 1) if n_ctrl_beats > 0 else permutation_pvalue_floor(N_CONTROLS)

        p_gaze_vs_ctrl_mcnemar = {}
        for cname in control_cond_names:
            p, _, _ = mcnemar_p(cond_results[cname], cond_results["gaze_top100"])
            p_gaze_vs_ctrl_mcnemar[cname] = p

        row = {
            "grid": f"{k}x{k}",
            "no_cue_acc": accs["no_cue"],
            "gaze_top100_acc": accs["gaze_top100"],
            "control_accuracies": control_accs,
            "control_mean": control_mean,
            "control_std": control_std,
            "p_gaze_vs_nocue_mcnemar": p_gaze_vs_nocue,
            "n_controls_beating_gaze": n_ctrl_beats,
            "permutation_p_value": p_perm,
            "permutation_p_value_floor": permutation_pvalue_floor(N_CONTROLS),
            "p_gaze_vs_each_control_mcnemar": p_gaze_vs_ctrl_mcnemar,
        }
        summary_rows.append(row)
        print(f"{k}x{k}: no_cue={accs['no_cue']:.3f}  gaze_top100={accs['gaze_top100']:.3f}  "
              f"ctrl_mean={control_mean:.3f} ctrl_std={control_std:.3f}  "
              f"p(gaze vs no_cue)={p_gaze_vs_nocue:.3e}  p(gaze vs ctrl, perm)={p_perm:.4f}")

    outputs = make_output_paths("mcq_r19_perlayer_late_named_qwen3")
    dump_json(outputs.logs_dir / "summary.json", {
        "config": {
            "model_id": MODEL_ID, "gaze_ranking_path": str(GAZE_RANKING_PATH), "top_k_heads": TOP_K_HEADS,
            "n_controls": N_CONTROLS, "grid_sizes": GRID_SIZES, "n_samples_per_size": N_SAMPLES_PER_SIZE,
            "n_options": N_OPTIONS, "seed": SEED, "capped_layers": {str(kk): v for kk, v in capped_layers.items()},
        },
        "results": summary_rows,
    })
    print(f"\nSaved to {outputs.logs_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
