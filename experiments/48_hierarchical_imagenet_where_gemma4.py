#!/usr/bin/env python3
"""Gemma-4-E4B-it, new discovery attempt: ImageNet 2x2 grid data (home-turf
domain, matching the eval task), but with a DIFFERENT prompt style than
either the comics positional query or the earlier "What shows the
{name}?" concept-naming prompt -- a spatial/localization framing,
"Where is the {name}?", to see if a different linguistic framing surfaces
a causally-relevant signal for Gemma-4 that comics discovery never did.

Selection style: k_l=1 hierarchical (S_high/S_random/S_low), the ONE
selection strategy that produced a clean, real causal effect on Qwen3-VL
(twice, on two different discovery corpora) -- global top-K and per-layer
10% quota were already tried on Gemma-4 and both failed, so this tests the
strategy most likely to succeed if there's any real signal to find.

Usage:
    python experiments/48_hierarchical_imagenet_where_gemma4.py
"""
from __future__ import annotations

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
from vis_head.vir import aggregate_region_attention, collect_last_query_attentions, rank_heads_by_score, save_head_ranking
from vis_head.regions import assign_grid_cells_to_tokens, region_positions_from_ids
from vis_head.steering import (
    assert_layer_histogram_matches, group_heads_by_layer, intervention_positions,
    layer_matched_random_controls, make_static_attention_mask_hook, permutation_pvalue_floor,
    register_mask_hooks, remove_handles,
)
import vis_head.vir as _vir_module
import vis_head.modeling as _modeling_module

DEVICE = "cuda:0"
SEED = DEFAULT_SEED
MODEL_ID = "google/gemma-4-E4B-it"

N_DISCOVERY = 300
DISCOVERY_PROMPT = lambda name: f"Where is the {name}?"  # new spatial/localization framing

R_CTRL_MAX = 19
MAX_PAIRWISE_OVERLAP = 0.5
MAX_ATTEMPTS = 500

ROWS, COLS = 2, 2
N_CELLS = ROWS * COLS
CANVAS = 448
CELL_SIZE = CANVAS // ROWS
GRID_GAP = 0
N_OPTIONS = 4
OPTION_LETTERS = ["A", "B", "C", "D"][:N_OPTIONS]
MAX_NEW_TOKENS = 6
N_SAMPLES = 100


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


def mcnemar_p(a, b):
    bb = sum(1 for x, y in zip(a, b) if not x["correct"] and y["correct"])
    cc = sum(1 for x, y in zip(a, b) if x["correct"] and not y["correct"])
    n = bb + cc
    if n == 0:
        return float("nan")
    stat = (abs(bb - cc) - 1) ** 2 / n
    return float(sstats.chi2.sf(stat, df=1))


def build_mcq_sample(rng, class_dirs, class_names):
    grid = sample_grid(rows=ROWS, cols=COLS, cell_size=CELL_SIZE, gap=GRID_GAP, rng=rng, class_dirs=class_dirs, class_names=class_names)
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

    _vir_module.find_image_token_range = gemma4_find_image_token_range
    _modeling_module.find_image_token_range = gemma4_find_image_token_range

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

    class_dirs = list_val_class_dirs(DEFAULT_IMAGENET_ROOT)
    class_names = load_class_names(DEFAULT_IMAGENET_ROOT)

    # ---- Discovery: ImageNet 2x2 grid, "Where is the {name}?" prompt ----
    rng = np.random.RandomState(SEED + 100)
    gaze_sum = np.zeros((N_CELLS, n_layers, n_heads, N_CELLS), dtype=np.float64)
    valid = 0
    for _ in tqdm(range(N_DISCOVERY), desc="ImageNet-grid 'Where is' discovery (Gemma-4)", leave=False):
        grid = sample_grid(rows=ROWS, cols=COLS, cell_size=CELL_SIZE, gap=GRID_GAP, rng=rng, class_dirs=class_dirs, class_names=class_names)
        region_ids = None
        per_cell = []
        ok = True
        for cell_idx in range(N_CELLS):
            prompt = DISCOVERY_PROMPT(grid.cell_names[cell_idx])
            try:
                inputs = gemma4_prepare_inputs(processor, grid.grid, prompt, DEVICE)
                img_start, img_end = gemma4_find_image_token_range(inputs)
                n_image_tokens = img_end - img_start
                g_h, g_w = gemma4_output_grid(inputs["image_position_ids"], n_image_tokens)
                assert n_image_tokens == g_h * g_w, f"{n_image_tokens} != {g_h*g_w}"
                if region_ids is None:
                    region_ids, _ = gemma4_assign_grid(g_h, g_w, ROWS, COLS)
                attn = collect_last_query_attentions(model, inputs)
                region_attn = aggregate_region_attention(attn_at_query=attn, inputs=inputs, processor=processor, region_ids=region_ids, n_regions=N_CELLS)
                per_cell.append(region_attn)
            except AssertionError:
                raise
            except Exception as exc:
                print(f"Skipping cell {cell_idx}: {exc}")
                ok = False
                break
        if not ok or len(per_cell) != N_CELLS:
            continue
        for c_idx in range(N_CELLS):
            gaze_sum[c_idx] += per_cell[c_idx]
        valid += 1
    print(f"discovery valid={valid}/{N_DISCOVERY}", flush=True)

    mean_cell_attn = gaze_sum / max(valid, 1)
    scores = np.zeros((n_layers, n_heads), dtype=np.float32)
    for l in range(n_layers):
        for h in range(n_heads):
            scores[l, h] = float(np.mean([mean_cell_attn[c, l, h, c] for c in range(N_CELLS)]))
    ranked = rank_heads_by_score(scores)
    outputs_disc = make_output_paths("imagenet2x2_where_discovery_gemma4")
    np.save(outputs_disc.logs_dir / "scores.npy", scores)
    save_head_ranking(outputs_disc.logs_dir / "head_ranking.json", ranked)
    print(f"Discovery scores saved to {outputs_disc.logs_dir}", flush=True)

    # ---- Hierarchical k_l=1 selection ----
    s_high = [(l, int(np.argmax(scores[l]))) for l in range(n_layers)]
    s_low = [(l, int(np.argmin(scores[l]))) for l in range(n_layers)]
    print(f"S_high: {len(s_high)} heads (1/layer). mean score={np.mean([scores[l,h] for l,h in s_high]):.4f}")
    print(f"S_low:  {len(s_low)} heads (1/layer). mean score={np.mean([scores[l,h] for l,h in s_low]):.4f}", flush=True)

    rng_ctrl = np.random.RandomState(SEED)
    accepted_draws, accepted_sets = [], []
    attempts = 0
    capped_layers = {}
    while len(accepted_draws) < R_CTRL_MAX and attempts < MAX_ATTEMPTS:
        attempts += 1
        draw_batch, capped = layer_matched_random_controls(
            selected_heads=s_high, n_layers=n_layers, n_heads=n_heads,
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
        assert_layer_histogram_matches(s_low, draw, capped_layers=capped_layers)

    conditions = {"no_cue": None, "S_high": group_heads_by_layer(s_high), "S_low": group_heads_by_layer(s_low)}
    for i, draw in enumerate(accepted_draws):
        conditions[f"S_random_{i}"] = group_heads_by_layer(draw)
    random_cond_names = [f"S_random_{i}" for i in range(n_controls)]

    mcq_rng = np.random.RandomState(SEED + 555)
    samples = [build_mcq_sample(mcq_rng, class_dirs, class_names) for _ in range(N_SAMPLES)]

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

    results = {c: [] for c in conditions}
    for cond_name, hbl in conditions.items():
        for s in tqdm(samples, desc=f"MCQ [{cond_name}]", leave=False):
            results[cond_name].append(run_one(s, hbl))

    accs = {c: float(np.mean([r["correct"] for r in results[c]])) for c in conditions}
    random_accs = [accs[c] for c in random_cond_names]
    random_mean = float(np.mean(random_accs)) if random_accs else float("nan")
    random_std = float(np.std(random_accs)) if random_accs else float("nan")

    p_high_vs_nocue = mcnemar_p(results["no_cue"], results["S_high"])
    p_low_vs_nocue = mcnemar_p(results["no_cue"], results["S_low"])
    p_high_vs_low = mcnemar_p(results["S_low"], results["S_high"])
    n_rand_beat_high = sum(1 for a in random_accs if a >= accs["S_high"])
    perm_p_high = max(n_rand_beat_high, 1) / (n_controls + 1) if n_rand_beat_high > 0 else permutation_pvalue_floor(n_controls) if n_controls else float("nan")

    print("\n" + "=" * 80)
    print(f"HIERARCHICAL S_high/S_random/S_low -- Gemma-4, ImageNet-grid 'Where is' discovery (k_l=1, K={n_layers})")
    print("=" * 80)
    print(f"no_cue    : {accs['no_cue']:.3f}")
    print(f"S_high    : {accs['S_high']:.3f}   (vs no_cue p={p_high_vs_nocue:.3e})")
    print(f"S_random  : {random_mean:.3f} +- {random_std:.3f}  (n={n_controls})  [{', '.join(f'{a:.2f}' for a in random_accs)}]")
    print(f"S_low     : {accs['S_low']:.3f}   (vs no_cue p={p_low_vs_nocue:.3e})")
    print(f"S_high vs S_low: p={p_high_vs_low:.3e}")
    print(f"S_random draws beating S_high: {n_rand_beat_high}/{n_controls}  (perm p={perm_p_high:.4f})")
    ordering_holds = accs["S_high"] > random_mean > accs["S_low"]
    print(f"\nOrdering S_high > S_random > S_low holds: {ordering_holds}")
    print(f"  S_high={accs['S_high']:.3f}  S_random={random_mean:.3f}  S_low={accs['S_low']:.3f}")

    outputs = make_output_paths("mcq_hierarchical_imagenet_where_gemma4")
    dump_json(outputs.logs_dir / "summary.json", {
        "config": {"model_id": MODEL_ID, "n_layers": n_layers, "n_heads": n_heads, "K": n_layers,
                   "discovery": "imagenet2x2_where_is_prompt", "n_discovery": N_DISCOVERY, "n_discovery_valid": valid,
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
