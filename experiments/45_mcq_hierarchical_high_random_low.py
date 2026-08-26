#!/usr/bin/env python3
"""Hierarchical layer x score-band head selection, per explicit user design:
exactly one head per layer (k_l=1 for all layers -- the strongest possible
layer-match constraint), compared across three score bands:

  S_high   -- the highest-scoring head in each layer (comics discovery,
              raw attention mass, positional prompt -- unchanged convention)
  S_random -- adaptive layer-matched random controls (R_CTRL<=19, <=50%
              pairwise overlap). Because S_random is matched to S_high's
              per-layer histogram (k_l=1 everywhere), it is AUTOMATICALLY
              also k_l=1 -- no new control-drawing code needed, this reuses
              layer_matched_random_controls exactly as built earlier this
              session. The same draws serve as the shared baseline for
              both S_high and S_low.
  S_low    -- the lowest-scoring head in each layer

All three (plus a no-cue baseline) share: same model, same K=n_layers=36
heads, same per-layer distribution (1/layer), same intervention magnitude,
same MCQ/ImageNet-2x2 eval samples. The only systematic difference between
S_high and S_low is which end of each layer's own score distribution the
head comes from -- this isolates the causal claim
    S_high > S_random > S_low
as cleanly as this codebase's existing machinery allows.

Usage:
    python experiments/45_mcq_hierarchical_high_random_low.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from tqdm.auto import tqdm

REPO_ROOT = Path("/mnt/abka03/Projects/vis-head")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vis_head.common import DEFAULT_SEED, dump_json, make_output_paths
from vis_head.imagenet_grid import DEFAULT_IMAGENET_ROOT, list_val_class_dirs, load_class_names, sample_grid
from vis_head.modeling import decode_generated_text, find_image_token_range, load_model_and_processor, model_dims, prepare_inputs, run_generation
from vis_head.regions import assign_grid_cells_to_tokens, region_positions_from_ids
from vis_head.steering import (
    assert_layer_histogram_matches, group_heads_by_layer, intervention_positions,
    layer_matched_random_controls, make_static_attention_mask_hook, permutation_pvalue_floor,
    register_mask_hooks, remove_handles,
)

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
DEVICE = "cuda:0"
SEED = DEFAULT_SEED

COMICS_SCORES_PATH = Path("/mnt/abka03/Projects/geaze-head/logs/gaze_discovery_raw_snr/gaze_scores.npy")
R_CTRL_MAX = 19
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


def build_mcq_sample(rng, class_dirs, class_names):
    grid = sample_grid(rows=ROWS, cols=COLS, cell_size=CELL_SIZE, gap=GAP, rng=rng,
                        class_dirs=class_dirs, class_names=class_names)
    target_cell = int(rng.randint(N_CELLS))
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
    return {"grid": grid, "target_cell": target_cell, "options": options, "correct_letter": correct_letter, "prompt": prompt}


def extract_letter(text, valid_letters):
    match = re.search(r"\b([" + "".join(valid_letters) + r"])\b", text.upper())
    return match.group(1) if match else None


def run_mcq(model, processor, n_query_heads, spatial_merge, heads_by_layer, sample):
    rows, cols = ROWS, COLS
    inputs = prepare_inputs(processor, sample["grid"].grid, sample["prompt"], DEVICE)
    prompt_length = int(inputs["input_ids"].shape[1])
    handles = []
    if heads_by_layer is not None:
        img_start, img_end = find_image_token_range(inputs, processor)
        region_ids, _ = assign_grid_cells_to_tokens(image_grid_thw=inputs["image_grid_thw"], rows=rows, cols=cols, spatial_merge=spatial_merge)
        positions = region_positions_from_ids(img_start=img_start, region_ids=region_ids, n_regions=N_CELLS)
        target_positions = positions[sample["target_cell"]]
        other_positions = [p for i in range(N_CELLS) if i != sample["target_cell"] for p in positions[i]]
        suppress_positions, boost_positions, pad = intervention_positions(
            mode="boost_suppress", target_positions=target_positions, other_image_positions=other_positions,
            img_start=img_start, img_end=img_end, prompt_length=prompt_length)
        hook_by_layer = {l: make_static_attention_mask_hook(head_indices=hh, suppress_positions=suppress_positions,
                          boost_positions=boost_positions, n_query_heads=n_query_heads, device=DEVICE,
                          decode_only=False, pad_with_suppress=pad) for l, hh in heads_by_layer.items()}
        handles = register_mask_hooks(model, hook_by_layer)
    try:
        sequences = run_generation(model=model, inputs=inputs, max_new_tokens=MAX_NEW_TOKENS)
    finally:
        remove_handles(handles)
    text = decode_generated_text(processor, sequences, prompt_length)
    predicted = extract_letter(text, OPTION_LETTERS[: len(sample["options"])])
    return {"predicted": predicted, "correct": predicted == sample["correct_letter"]}


def mcnemar_p(a, b):
    bb = sum(1 for x, y in zip(a, b) if not x["correct"] and y["correct"])
    cc = sum(1 for x, y in zip(a, b) if x["correct"] and not y["correct"])
    n = bb + cc
    if n == 0:
        return float("nan")
    stat = (abs(bb - cc) - 1) ** 2 / n
    return float(stats.chi2.sf(stat, df=1))


def main():
    print(f"Model: {MODEL_ID}")
    model, processor = load_model_and_processor(model_id=MODEL_ID, device=DEVICE)
    n_layers, n_query_heads, spatial_merge = model_dims(model)
    print(f"{n_layers} layers x {n_query_heads} heads", flush=True)

    scores = np.load(COMICS_SCORES_PATH)
    assert scores.shape == (n_layers, n_query_heads)

    s_high = [(l, int(np.argmax(scores[l]))) for l in range(n_layers)]
    s_low = [(l, int(np.argmin(scores[l]))) for l in range(n_layers)]
    print(f"S_high: {len(s_high)} heads (1/layer, top score). mean score={np.mean([scores[l,h] for l,h in s_high]):.4f}")
    print(f"S_low:  {len(s_low)} heads (1/layer, bottom score). mean score={np.mean([scores[l,h] for l,h in s_low]):.4f}", flush=True)

    # S_random: adaptive R_CTRL<=19, layer-matched to S_high's histogram
    # (k_l=1 for every layer) -- reused unchanged for comparison against S_low too.
    rng_ctrl = np.random.RandomState(SEED)
    accepted_draws, accepted_sets = [], []
    attempts = 0
    capped_layers = {}
    while len(accepted_draws) < R_CTRL_MAX and attempts < MAX_ATTEMPTS:
        attempts += 1
        draw_batch, capped = layer_matched_random_controls(
            selected_heads=s_high, n_layers=n_layers, n_heads=n_query_heads,
            n_controls=1, rng=rng_ctrl, cap_to_available=True,
        )
        capped_layers = capped
        candidate_set = set(draw_batch[0])
        max_overlap = max((len(candidate_set & s) / max(len(candidate_set), 1) for s in accepted_sets), default=0.0)
        if max_overlap <= MAX_PAIRWISE_OVERLAP:
            accepted_draws.append(draw_batch[0])
            accepted_sets.append(candidate_set)
    n_controls = len(accepted_draws)
    print(f"S_random: adaptive R_CTRL accepted {n_controls}/{R_CTRL_MAX} draws in {attempts} attempts", flush=True)
    for draw in accepted_draws:
        assert_layer_histogram_matches(s_high, draw, capped_layers=capped_layers)
        assert_layer_histogram_matches(s_low, draw, capped_layers=capped_layers)  # same histogram (k_l=1 everywhere)

    conditions = {
        "no_cue": None,
        "S_high": group_heads_by_layer(s_high),
        "S_low": group_heads_by_layer(s_low),
    }
    for i, draw in enumerate(accepted_draws):
        conditions[f"S_random_{i}"] = group_heads_by_layer(draw)
    random_cond_names = [f"S_random_{i}" for i in range(n_controls)]

    class_dirs = list_val_class_dirs(DEFAULT_IMAGENET_ROOT)
    class_names = load_class_names(DEFAULT_IMAGENET_ROOT)
    rng = np.random.RandomState(SEED)
    samples = [build_mcq_sample(rng, class_dirs, class_names) for _ in range(N_SAMPLES)]

    results = {c: [] for c in conditions}
    for cond_name, hbl in conditions.items():
        for s in tqdm(samples, desc=f"MCQ [{cond_name}]", leave=False):
            results[cond_name].append(run_mcq(model, processor, n_query_heads, spatial_merge, hbl, s))

    accs = {c: float(np.mean([r["correct"] for r in results[c]])) for c in conditions}
    random_accs = [accs[c] for c in random_cond_names]
    random_mean = float(np.mean(random_accs))
    random_std = float(np.std(random_accs))

    p_high_vs_nocue = mcnemar_p(results["no_cue"], results["S_high"])
    p_low_vs_nocue = mcnemar_p(results["no_cue"], results["S_low"])
    p_high_vs_low = mcnemar_p(results["S_low"], results["S_high"])

    n_rand_beat_high = sum(1 for a in random_accs if a >= accs["S_high"])
    n_rand_beat_low_from_below = sum(1 for a in random_accs if a <= accs["S_low"])
    perm_p_high = max(n_rand_beat_high, 1) / (n_controls + 1) if n_rand_beat_high > 0 else permutation_pvalue_floor(n_controls)

    print("\n" + "=" * 80)
    print("HIERARCHICAL S_high / S_random / S_low  (k_l=1 per layer, K=%d)" % n_layers)
    print("=" * 80)
    print(f"no_cue    : {accs['no_cue']:.3f}")
    print(f"S_high    : {accs['S_high']:.3f}   (vs no_cue p={p_high_vs_nocue:.3e})")
    print(f"S_random  : {random_mean:.3f} +- {random_std:.3f}  (n={n_controls})  [{', '.join(f'{a:.2f}' for a in random_accs)}]")
    print(f"S_low     : {accs['S_low']:.3f}   (vs no_cue p={p_low_vs_nocue:.3e})")
    print(f"S_high vs S_low: p={p_high_vs_low:.3e}   S_high >= S_low: {accs['S_high'] >= accs['S_low']}")
    print(f"S_random draws beating S_high: {n_rand_beat_high}/{n_controls}  (perm p={perm_p_high:.4f})")
    ordering_holds = accs["S_high"] > random_mean > accs["S_low"]
    print(f"\nOrdering S_high > S_random > S_low holds: {ordering_holds}")
    print(f"  S_high={accs['S_high']:.3f}  S_random={random_mean:.3f}  S_low={accs['S_low']:.3f}")

    outputs = make_output_paths("mcq_hierarchical_high_random_low")
    dump_json(outputs.logs_dir / "summary.json", {
        "config": {"model_id": MODEL_ID, "n_layers": n_layers, "n_heads": n_query_heads, "K": n_layers,
                   "r_ctrl_max": R_CTRL_MAX, "n_controls_used": n_controls, "n_samples": N_SAMPLES, "seed": SEED,
                   "capped_layers": {str(k): v for k, v in capped_layers.items()}},
        "accuracies": accs, "random_accuracies": random_accs, "random_mean": random_mean, "random_std": random_std,
        "p_high_vs_nocue_mcnemar": p_high_vs_nocue, "p_low_vs_nocue_mcnemar": p_low_vs_nocue,
        "p_high_vs_low_mcnemar": p_high_vs_low, "n_random_beating_high": n_rand_beat_high,
        "perm_p_high_vs_random": perm_p_high, "ordering_high_gt_random_gt_low": ordering_holds,
        "s_high_mean_score": float(np.mean([scores[l, h] for l, h in s_high])),
        "s_low_mean_score": float(np.mean([scores[l, h] for l, h in s_low])),
    })
    print(f"\nSaved to {outputs.logs_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
