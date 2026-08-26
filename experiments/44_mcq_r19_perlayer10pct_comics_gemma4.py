#!/usr/bin/env python3
"""Per-layer-10%-quota comics ranking -> MCQ/ImageNet-2x2 causal eval on
Gemma-4-E4B-it, adaptive R_CTRL<=19. Companion to
experiments/42_mcq_r19_perlayer10pct_comics_qwen3vl.py -- same quota
construction (10% of each layer's heads, by that layer's own raw-mass
score, from the comics discovery in experiments/43), same eval task and
R_CTRL methodology, different model family (Gemma-4, via the
demo_adapters-style monkey-patch pattern established in experiments/39).

Usage:
    python experiments/44_mcq_r19_perlayer10pct_comics_gemma4.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sstats
from tqdm.auto import tqdm

REPO_ROOT = Path("/mnt/abka03/Projects/vis-head")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vis_head.common import DEFAULT_SEED, dump_json, make_output_paths
from vis_head.imagenet_grid import DEFAULT_IMAGENET_ROOT, list_val_class_dirs, load_class_names, sample_grid
from vis_head.regions import assign_grid_cells_to_tokens, region_positions_from_ids
from vis_head.steering import (
    assert_layer_histogram_matches, group_heads_by_layer, intervention_positions,
    layer_matched_random_controls, make_static_attention_mask_hook, permutation_pvalue_floor,
    register_mask_hooks, remove_handles,
)

DEVICE = "cuda:0"
SEED = DEFAULT_SEED
MODEL_ID = "google/gemma-4-E4B-it"

RAW_SCORES_PATH = Path("/mnt/abka03/Projects/vis-head/logs/rawmass_discovery_comics_gemma4/raw_scores.npy")
QUOTA_FRACTION = 0.10
N_CAUSAL = 100
R_CTRL_MAX = 19
MAX_PAIRWISE_OVERLAP = 0.5
MAX_ATTEMPTS_CTRL = 500

ROWS, COLS = 2, 2
N_CELLS = ROWS * COLS
CANVAS = 448
CELL_SIZE = CANVAS // ROWS
GRID_GAP = 0
N_OPTIONS = 4
OPTION_LETTERS = ["A", "B", "C", "D"][:N_OPTIONS]
MAX_NEW_TOKENS = 6


def get_letter_token_ids(tokenizer, letters):
    ids = {}
    for letter in letters:
        candidates = set()
        for cand in (letter, f" {letter}"):
            enc = tokenizer.encode(cand, add_special_tokens=False)
            if len(enc) == 1:
                candidates.add(enc[0])
        if not candidates:
            raise ValueError(f"No single-token encoding for letter {letter!r}")
        ids[letter] = sorted(candidates)
    return ids


def run_mcq_generate(model, inputs, prompt_length, heads_by_layer, register_hooks_fn,
                      max_new_tokens, letter_token_ids, all_letter_ids_flat, id_to_letter):
    handles = register_hooks_fn(heads_by_layer) if heads_by_layer is not None else []
    try:
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                  output_scores=True, return_dict_in_generate=True)
    finally:
        remove_handles(handles)
    gen_ids = out.sequences[0, prompt_length:].tolist()
    answer_step = None
    for step in range(len(gen_ids) - 1, -1, -1):
        if gen_ids[step] in all_letter_ids_flat:
            answer_step = step
            break
    if answer_step is None:
        return {"predicted": None, "correct": False}
    predicted = id_to_letter[gen_ids[answer_step]]
    return {"predicted": predicted, "correct": None}


def mcnemar_p(a_correct, b_correct):
    b = sum(1 for a, c in zip(a_correct, b_correct) if not a and c)
    c = sum(1 for a, c in zip(a_correct, b_correct) if a and not c)
    n = b + c
    if n == 0:
        return float("nan")
    stat = (abs(b - c) - 1) ** 2 / n
    return float(sstats.chi2.sf(stat, df=1))


def build_mcq_sample(rng, imagenet_class_dirs, imagenet_class_names):
    grid = sample_grid(rows=ROWS, cols=COLS, cell_size=CELL_SIZE, gap=GRID_GAP, rng=rng,
                        class_dirs=imagenet_class_dirs, class_names=imagenet_class_names)
    target_cell = int(rng.randint(N_CELLS))
    correct_name = grid.cell_names[target_cell]
    other_names = [n for i, n in enumerate(grid.cell_names) if i != target_cell]
    distractor_idx = rng.choice(len(other_names), size=min(N_OPTIONS - 1, len(other_names)), replace=False)
    distractors = [other_names[i] for i in distractor_idx]
    options = [correct_name] + distractors
    order = rng.permutation(len(options))
    options = [options[i] for i in order]
    correct_letter = OPTION_LETTERS[int(np.where(order == 0)[0][0])]
    option_lines = "  ".join(f"{l}) {n}" for l, n in zip(OPTION_LETTERS[:len(options)], options))
    prompt = f"Which of the following is shown in this image? {option_lines}. Answer with only the letter."
    return {"grid": grid, "target_cell": target_cell, "options": options, "correct_letter": correct_letter, "prompt": prompt}


def adaptive_control_draws(selected_heads, n_layers, n_heads, rng_ctrl):
    accepted_draws, accepted_sets = [], []
    attempts = 0
    capped_layers = {}
    while len(accepted_draws) < R_CTRL_MAX and attempts < MAX_ATTEMPTS_CTRL:
        attempts += 1
        draw_batch, capped = layer_matched_random_controls(
            selected_heads=selected_heads, n_layers=n_layers, n_heads=n_heads,
            n_controls=1, rng=rng_ctrl, cap_to_available=True,
        )
        capped_layers = capped
        candidate_set = set(draw_batch[0])
        max_overlap = max((len(candidate_set & s) / max(len(candidate_set), 1) for s in accepted_sets), default=0.0)
        if max_overlap <= MAX_PAIRWISE_OVERLAP:
            accepted_draws.append(draw_batch[0])
            accepted_sets.append(candidate_set)
    return accepted_draws, capped_layers, attempts


def main():
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"Loading {MODEL_ID}", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation="eager").to(DEVICE)
    model.eval()
    n_layers = len(model.model.language_model.layers)
    n_heads = model.config.text_config.num_attention_heads
    print(f"{n_layers} layers x {n_heads} heads", flush=True)

    image_token_id = model.config.image_token_id

    def gemma4_find_image_token_range(inputs, processor=None):
        ids = inputs["input_ids"][0].tolist()
        positions = [i for i, t in enumerate(ids) if t == image_token_id]
        if not positions:
            raise ValueError("No Gemma-4 image tokens found.")
        return positions[0], positions[-1] + 1

    def gemma4_prepare_inputs(processor, image, prompt, device):
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        return processor.apply_chat_template([messages], tokenize=True, add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True).to(device)

    def gemma4_output_grid(pixel_position_ids, output_length):
        from vis_head.demo_adapters import gemma4_output_grid as _f
        return _f(pixel_position_ids, output_length)

    def gemma4_assign_grid(g_h, g_w, rows, cols):
        fake_thw = torch.tensor([[1, g_h, g_w]])
        return assign_grid_cells_to_tokens(image_grid_thw=fake_thw, rows=rows, cols=cols, spatial_merge=1)

    letter_token_ids = get_letter_token_ids(processor.tokenizer, OPTION_LETTERS)
    all_letter_ids_flat = set(i for ids in letter_token_ids.values() for i in ids)
    id_to_letter = {i: l for l, ids in letter_token_ids.items() for i in ids}

    # ---- per-layer 10% quota from precomputed comics raw scores ----
    raw_scores = np.load(RAW_SCORES_PATH)
    assert raw_scores.shape == (n_layers, n_heads), f"{raw_scores.shape} != ({n_layers},{n_heads})"
    n_per_layer = max(1, round(QUOTA_FRACTION * n_heads))
    vir_heads = []
    for l in range(n_layers):
        order = np.argsort(-raw_scores[l])[:n_per_layer]
        for h in order:
            vir_heads.append((int(l), int(h)))
    print(f"Per-layer quota: {n_per_layer}/layer x {n_layers} layers = {len(vir_heads)} heads", flush=True)
    heads_by_layer = group_heads_by_layer(vir_heads)

    ctrl_rng = np.random.RandomState(SEED + 777)
    control_draws, capped_layers, attempts = adaptive_control_draws(vir_heads, n_layers, n_heads, ctrl_rng)
    n_controls = len(control_draws)
    print(f"Adaptive R_CTRL: {n_controls}/{R_CTRL_MAX} accepted in {attempts} attempts", flush=True)
    for draw in control_draws:
        assert_layer_histogram_matches(vir_heads, draw, capped_layers=capped_layers)

    imagenet_class_dirs = list_val_class_dirs(DEFAULT_IMAGENET_ROOT)
    imagenet_class_names = load_class_names(DEFAULT_IMAGENET_ROOT)
    mcq_rng = np.random.RandomState(SEED + 555)
    mcq_samples = [build_mcq_sample(mcq_rng, imagenet_class_dirs, imagenet_class_names) for _ in range(N_CAUSAL)]

    def run_one(sample, hbl):
        inputs = gemma4_prepare_inputs(processor, sample["grid"].grid, sample["prompt"], DEVICE)
        prompt_length = int(inputs["input_ids"].shape[1])

        def hooks_fn(hbl_arg):
            img_start, img_end = gemma4_find_image_token_range(inputs)
            n_image_tokens = img_end - img_start
            g_h, g_w = gemma4_output_grid(inputs["image_position_ids"], n_image_tokens)
            region_ids, _ = gemma4_assign_grid(g_h, g_w, ROWS, COLS)
            positions = region_positions_from_ids(img_start=img_start, region_ids=region_ids, n_regions=N_CELLS)
            target_positions = positions[sample["target_cell"]]
            other_positions = [p for i in range(N_CELLS) if i != sample["target_cell"] for p in positions[i]]
            suppress_positions, boost_positions, pad = intervention_positions(
                mode="boost_suppress", target_positions=target_positions, other_image_positions=other_positions,
                img_start=img_start, img_end=img_end, prompt_length=prompt_length)
            hook_by_layer = {l: make_static_attention_mask_hook(head_indices=hh, suppress_positions=suppress_positions,
                              boost_positions=boost_positions, n_query_heads=n_heads, device=DEVICE,
                              decode_only=False, pad_with_suppress=pad) for l, hh in hbl_arg.items()}
            return register_mask_hooks(model, hook_by_layer)

        r = run_mcq_generate(model, inputs, prompt_length, hbl, hooks_fn, MAX_NEW_TOKENS,
                              letter_token_ids, all_letter_ids_flat, id_to_letter)
        r["correct"] = r["predicted"] == sample["correct_letter"]
        return r

    baseline_res = [run_one(s, None) for s in tqdm(mcq_samples, desc="baseline", leave=False)]
    vir_res = [run_one(s, heads_by_layer) for s in tqdm(mcq_samples, desc="VIR (per-layer quota)", leave=False)]
    control_accs = []
    for draw in tqdm(control_draws, desc="controls", leave=False):
        cbl = group_heads_by_layer(draw)
        ctrl_res = [run_one(s, cbl) for s in mcq_samples]
        control_accs.append(float(np.mean([r["correct"] for r in ctrl_res])))

    b_correct = [r["correct"] for r in baseline_res]
    v_correct = [r["correct"] for r in vir_res]
    baseline_acc = float(np.mean(b_correct))
    vir_acc = float(np.mean(v_correct))
    control_acc_mean = float(np.mean(control_accs)) if control_accs else float("nan")
    control_acc_std = float(np.std(control_accs)) if control_accs else float("nan")
    n_ge = sum(1 for a in control_accs if a >= vir_acc)
    perm_p = max(n_ge, 1) / (n_controls + 1) if n_ge > 0 else permutation_pvalue_floor(n_controls) if n_controls else float("nan")
    p_vs_baseline = mcnemar_p(b_correct, v_correct)

    print(f"\n2x2 (Gemma-4, per-layer-10%-quota comics): no_cue={baseline_acc:.3f}  VIR={vir_acc:.3f}  "
          f"ctrl={control_acc_mean:.3f}+-{control_acc_std:.3f} (n={n_controls})  "
          f"beat={n_ge}/{n_controls}  p_perm={perm_p:.4f}  p_vs_baseline={p_vs_baseline:.3e}", flush=True)

    outputs = make_output_paths("mcq_r19_perlayer10pct_comics_gemma4")
    dump_json(outputs.logs_dir / "summary.json", {
        "config": {"model_id": MODEL_ID, "n_layers": n_layers, "n_heads": n_heads,
                   "quota_fraction": QUOTA_FRACTION, "n_per_layer": n_per_layer, "n_heads_selected": len(vir_heads),
                   "n_controls_max": R_CTRL_MAX, "n_controls_used": n_controls, "n_causal": N_CAUSAL, "seed": SEED},
        "baseline_acc": baseline_acc, "vir_acc": vir_acc, "control_acc_mean": control_acc_mean,
        "control_acc_std": control_acc_std, "control_accuracies": control_accs,
        "n_controls_beating_vir": n_ge, "p_vir_vs_control_perm": perm_p, "p_vir_vs_baseline_mcnemar": p_vs_baseline,
    })
    print(f"Saved to {outputs.logs_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
