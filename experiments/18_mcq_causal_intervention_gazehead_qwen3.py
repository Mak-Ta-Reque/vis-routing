#!/usr/bin/env python3
"""Same ImageNet-grid pointing-game MCQ causal test as mcq_causal_intervention.ipynb
(no-cue baseline / language location-cue baseline / attention-steered, McNemar
paired comparison, chance = 1/N_OPTIONS), but with the model and head set
swapped: Qwen3-VL-8B-Instruct steered by its gaze-score top-100 heads
(discovered on the 500-strip raw COMICS corpus in the geaze-head reproduction,
logs/gaze_discovery_raw_snr/gaze_head_ranking.json under geaze-head/) instead
of Qwen2-VL-7B-Instruct steered by vis-head's own top-30 VIR heads.

Everything else -- grid sizes, samples/size, option count, prompt wording,
seed, McNemar test -- is identical to the original notebook.

Usage:
    python experiments/18_mcq_causal_intervention_gazehead_qwen3.py
"""
from __future__ import annotations

import re
import sys
import textwrap
from pathlib import Path

REPO_ROOT = Path("/mnt/abka03/Projects/vis-head")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy import stats
from tqdm.auto import tqdm

from vis_head.common import DEFAULT_SEED, dump_json, make_output_paths
from vis_head.vir import load_head_ranking
from vis_head.imagenet_grid import DEFAULT_IMAGENET_ROOT, list_val_class_dirs, load_class_names, mcq_prompt, sample_grid
from vis_head.modeling import decode_generated_text, find_image_token_range, load_model_and_processor, model_dims, prepare_inputs, run_generation
from vis_head.regions import assign_grid_cells_to_tokens, region_positions_from_ids
from vis_head.steering import group_heads_by_layer, intervention_positions, make_static_attention_mask_hook, register_mask_hooks, remove_handles

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
DEVICE = "cuda:0"
SEED = DEFAULT_SEED

GAZE_RANKING_PATH = Path("/mnt/abka03/Projects/geaze-head/logs/gaze_discovery_raw_snr/gaze_head_ranking.json")
TOP_K_HEADS = 100  # matches the paper/gaze-score convention used throughout this session, not vis-head's own top-30

GRID_SIZES = [2, 3, 4]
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


def add_location_cue(sample):
    rows, cols = sample["rows"], sample["cols"]
    prompt = mcq_prompt(sample["target_cell"] + 1, rows, cols, sample["options"],
                         OPTION_LETTERS[:len(sample["options"])])
    new_sample = dict(sample)
    new_sample["prompt"] = prompt
    return new_sample


def extract_letter(text, valid_letters):
    match = re.search(r"\b([" + "".join(valid_letters) + r"])\b", text.upper())
    return match.group(1) if match else None


def run_mcq(model, processor, n_query_heads, spatial_merge, heads_by_layer, sample, steer):
    rows, cols = sample["rows"], sample["cols"]
    n_cells = rows * cols
    inputs = prepare_inputs(processor, sample["grid"].grid, sample["prompt"], DEVICE)
    prompt_length = int(inputs["input_ids"].shape[1])

    handles = []
    if steer:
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
    print(f"Model: {MODEL_ID}")
    print(f"Gaze ranking: {GAZE_RANKING_PATH}")
    print(f"Grid sizes: {GRID_SIZES}  |  samples/size: {N_SAMPLES_PER_SIZE}  |  options: {N_OPTIONS}")

    model, processor = load_model_and_processor(model_id=MODEL_ID, device=DEVICE)
    n_layers, n_query_heads, spatial_merge = model_dims(model)
    print(f"{n_layers} layers x {n_query_heads} heads")

    gaze_heads = load_head_ranking(GAZE_RANKING_PATH, top_k=TOP_K_HEADS)
    gaze_heads = [(int(l), int(h)) for l, h in gaze_heads]
    gaze_by_layer = group_heads_by_layer(gaze_heads)
    print(f"Using top-{TOP_K_HEADS} gaze heads across {len(gaze_by_layer)} layers: {sorted(gaze_by_layer.keys())}")

    class_dirs = list_val_class_dirs(DEFAULT_IMAGENET_ROOT)
    class_names = load_class_names(DEFAULT_IMAGENET_ROOT)

    results_by_size = {}
    for k in GRID_SIZES:
        rng = np.random.RandomState(SEED + k)
        baseline_results, location_cue_results, steered_results = [], [], []
        for _ in tqdm(range(N_SAMPLES_PER_SIZE), desc=f"MCQ [{k}x{k}]"):
            sample = build_mcq_sample(k, k, rng, class_dirs, class_names)
            baseline_results.append(run_mcq(model, processor, n_query_heads, spatial_merge, gaze_by_layer, sample, steer=False))
            location_cue_results.append(run_mcq(model, processor, n_query_heads, spatial_merge, gaze_by_layer, add_location_cue(sample), steer=False))
            steered_results.append(run_mcq(model, processor, n_query_heads, spatial_merge, gaze_by_layer, sample, steer=True))
        results_by_size[k] = {"baseline": baseline_results, "location_cue": location_cue_results, "steered": steered_results}
        b_acc = np.mean([r["correct"] for r in baseline_results])
        l_acc = np.mean([r["correct"] for r in location_cue_results])
        s_acc = np.mean([r["correct"] for r in steered_results])
        print(f"  [{k}x{k}] no-cue baseline={b_acc:.3f}   location-cue baseline={l_acc:.3f}   steered={s_acc:.3f}", flush=True)

    chance_rate = 1.0 / N_OPTIONS
    print(f"\nChance rate (random guessing among {N_OPTIONS} options): {chance_rate:.3f}\n")

    header = "  ".join(["grid".rjust(6), "no-cue".rjust(8), "loc-cue".rjust(8), "steered".rjust(8),
                        "p(steer vs no-cue)".rjust(19), "p(steer vs loc-cue)".rjust(20), "p(loc-cue vs no-cue)".rjust(21)])
    print(header)

    summary_rows = []
    for k in GRID_SIZES:
        baseline = results_by_size[k]["baseline"]
        location_cue = results_by_size[k]["location_cue"]
        steered = results_by_size[k]["steered"]
        b_acc = np.mean([r["correct"] for r in baseline])
        l_acc = np.mean([r["correct"] for r in location_cue])
        s_acc = np.mean([r["correct"] for r in steered])

        p_steer_vs_base, _, _ = mcnemar_p(baseline, steered)
        p_steer_vs_loc, _, _ = mcnemar_p(location_cue, steered)
        p_loc_vs_base, _, _ = mcnemar_p(baseline, location_cue)

        print(f"{k}x{k:<4d}  {b_acc:8.3f}  {l_acc:8.3f}  {s_acc:8.3f}  "
              f"{p_steer_vs_base:19.3e}  {p_steer_vs_loc:20.3e}  {p_loc_vs_base:21.3e}")
        summary_rows.append({"grid": f"{k}x{k}", "no_cue_acc": b_acc, "location_cue_acc": l_acc, "steered_acc": s_acc,
                              "p_steer_vs_nocue": p_steer_vs_base, "p_steer_vs_loccue": p_steer_vs_loc,
                              "p_loccue_vs_nocue": p_loc_vs_base})

    outputs = make_output_paths("mcq_causal_intervention_gazehead_qwen3")
    dump_json(outputs.logs_dir / "summary.json", {
        "config": {
            "model_id": MODEL_ID, "gaze_ranking_path": str(GAZE_RANKING_PATH), "top_k_heads": TOP_K_HEADS,
            "grid_sizes": GRID_SIZES, "n_samples_per_size": N_SAMPLES_PER_SIZE, "n_options": N_OPTIONS, "seed": SEED,
        },
        "results": summary_rows,
    })
    print(f"\nSaved to {outputs.logs_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
