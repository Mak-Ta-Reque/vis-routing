#!/usr/bin/env python3
"""Cross-model VIR discovery + causal MCQ sweep, adapted from
multistage_vis_head_causality.ipynb's Section 1/2 pattern (which does this
for ImageNet-grid discovery across Qwen2.5-VL and Gemma-4 checkpoints) --
same family-generic machinery (vis_head.demo_adapters dispatch, the
monkey-patch trick for Gemma-4's find_image_token_range, the notebook's
logit-based MCQ letter decoding), but:

  - discovery corpus swapped from ImageNet-grid to COMICS (1x6 uniform-cell
    grid of raw comic panels, positional "what is happening in panel N"
    prompt -- matching this session's gaze-score convention, scored by raw
    attention mass, NOT the notebook's own composite methods)
  - causal eval stays on ImageNet 2x2 grid (this session's other standard
    eval task), unchanged from the notebook's own Section 1/2 setup
  - random control uses this session's adaptive-overlap-threshold R_CTRL
    (draw up to R_CTRL_MAX=10, accept only if <=50% head-overlap with every
    prior accepted draw) instead of the notebook's fixed R_CTRL=5

Models (by explicit choice, avoiding the InternVL env blocker):
  Qwen2.5-VL-3B-Instruct, Qwen2.5-VL-7B-Instruct, Gemma-4-E4B-it

Usage:
    python experiments/39_multimodel_comics_vir_mcq_imagenet2x2.py
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sstats
from tqdm.auto import tqdm

REPO_ROOT = Path("/mnt/abka03/Projects/vis-head")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vis_head.common import DEFAULT_SEED, dump_json, make_output_paths, ordinal
from vis_head.data import _open_rgb, sample_raw_panel_paths
from vis_head.imagenet_grid import DEFAULT_IMAGENET_ROOT, list_val_class_dirs, load_class_names, sample_grid, _open_rgb_square, _assemble_grid, _cell_bboxes
from vis_head.vir import aggregate_region_attention, collect_last_query_attentions, per_sample_head_scores, rank_heads_by_score, save_head_ranking
from vis_head.modeling import decode_generated_text, find_image_token_range as _qwen_find_image_token_range, load_model_and_processor, model_dims as _qwen_model_dims, prepare_inputs as _qwen_prepare_inputs, run_generation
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

MODEL_SPECS = {
    "qwen25vl_3b": {"family": "qwen", "model_id": "Qwen/Qwen2.5-VL-3B-Instruct", "max_new_tokens": 6},
    "qwen25vl_7b": {"family": "qwen", "model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "max_new_tokens": 6},
    "gemma4_e4b_it": {"family": "gemma4", "model_id": "google/gemma-4-E4B-it", "max_new_tokens": 6},
}

N_DISCOVERY = 300
N_CAUSAL = 100
N_PANELS = 6
PANEL_CELL_SIZE = 224
PANEL_GAP = 0
K_FRACTION = 0.10
R_CTRL_MAX = 10
MAX_PAIRWISE_OVERLAP = 0.5
MAX_ATTEMPTS = 200

CANVAS = 448
ROWS, COLS = 2, 2
N_CELLS = ROWS * COLS
CELL_SIZE = CANVAS // ROWS
GRID_GAP = 0
N_OPTIONS = 4
OPTION_LETTERS = ["A", "B", "C", "D"][:N_OPTIONS]
DISCOVERY_PROMPT_MCQ = lambda name: f"What shows the {name}?"

RAW_PANEL_ROOT = Path("/mnt/abka03/Projects/geaze-head/raw_panel_images")


def free_gpu(*objs):
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


def panel_query_prompt(panel_index: int, n_panels: int = N_PANELS) -> str:
    words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
    count = words.get(n_panels, str(n_panels))
    return (f"Look carefully at this {count}-panel comic strip. "
            f"What is happening in the {ordinal(panel_index)} panel from the left? Answer briefly.")


def build_comic_panel_grid(rng: np.random.RandomState):
    """Uniform-cell 1x6 grid of raw comic panels, square-cropped like
    vis_head.imagenet_grid's own cell convention -- lets the SAME
    assign_grid_cells_to_tokens / gemma4-grid-derivation machinery used for
    the 2x2 ImageNet grid work unchanged for a 1-row, 6-col comic layout."""
    _, _, _, panel_paths = sample_raw_panel_paths(raw_panel_root=RAW_PANEL_ROOT, rng=rng, n_panels=N_PANELS)
    cell_images = [_open_rgb_square(p, PANEL_CELL_SIZE) for p in panel_paths]
    grid_image = _assemble_grid(cell_images, 1, N_PANELS, PANEL_CELL_SIZE, PANEL_GAP)
    return grid_image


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


def gemma4_output_grid(pixel_position_ids, output_length):
    from vis_head.demo_adapters import gemma4_output_grid as _f
    return _f(pixel_position_ids, output_length)


def adaptive_control_draws(selected_heads, n_layers, n_heads, rng_ctrl):
    accepted_draws, accepted_sets = [], []
    attempts = 0
    capped_layers = {}
    while len(accepted_draws) < R_CTRL_MAX and attempts < MAX_ATTEMPTS:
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


def run_qwen_checkpoint(tag, cfg, imagenet_class_dirs, imagenet_class_names):
    model_id_str = cfg["model_id"]
    print(f"\n=== [{tag}] Loading {model_id_str} (Qwen family) ===", flush=True)
    model, processor = load_model_and_processor(model_id=model_id_str, device=DEVICE)
    n_layers, n_heads, spatial_merge = _qwen_model_dims(model)
    total_heads = n_layers * n_heads
    K = max(1, round(K_FRACTION * total_heads))
    print(f"{n_layers} layers x {n_heads} heads = {total_heads}  ->  K={K}", flush=True)

    letter_token_ids = get_letter_token_ids(processor.tokenizer, OPTION_LETTERS)
    all_letter_ids_flat = set(i for ids in letter_token_ids.values() for i in ids)
    id_to_letter = {i: l for l, ids in letter_token_ids.items() for i in ids}

    # ---- comics discovery ----
    rng = np.random.RandomState(SEED + 100)
    gaze_sum = np.zeros((N_PANELS, n_layers, n_heads, N_PANELS), dtype=np.float64)
    valid = 0
    for _ in tqdm(range(N_DISCOVERY), desc=f"[{tag}] comics discovery", leave=False):
        grid_image = build_comic_panel_grid(rng)
        region_ids = None
        per_prompt = []
        ok = True
        for panel_idx0 in range(N_PANELS):
            prompt = panel_query_prompt(panel_idx0 + 1, N_PANELS)
            try:
                inputs = _qwen_prepare_inputs(processor, grid_image, prompt, DEVICE)
                if region_ids is None:
                    region_ids, _ = assign_grid_cells_to_tokens(
                        image_grid_thw=inputs["image_grid_thw"], rows=1, cols=N_PANELS, spatial_merge=spatial_merge)
                attn = collect_last_query_attentions(model, inputs)
                region_attn = aggregate_region_attention(attn_at_query=attn, inputs=inputs, processor=processor,
                                                           region_ids=region_ids, n_regions=N_PANELS)
                per_prompt.append(region_attn)
            except Exception as exc:
                print(f"  Skipping panel {panel_idx0}: {exc}")
                ok = False
                break
        if not ok or len(per_prompt) != N_PANELS:
            continue
        for p_idx in range(N_PANELS):
            gaze_sum[p_idx] += per_prompt[p_idx]
        valid += 1
    print(f"  [{tag}] discovery valid={valid}/{N_DISCOVERY}", flush=True)

    mean_panel_attn = gaze_sum / max(valid, 1)
    raw_scores = np.zeros((n_layers, n_heads), dtype=np.float32)
    for l in range(n_layers):
        for h in range(n_heads):
            raw_scores[l, h] = float(np.mean([mean_panel_attn[p, l, h, p] for p in range(N_PANELS)]))
    ranked = rank_heads_by_score(raw_scores)
    vir_heads = [(r["layer"], r["head"]) for r in ranked[:K]]
    heads_by_layer = group_heads_by_layer(vir_heads)

    result = run_causal_eval_qwen(tag, model, processor, model_id_str, n_layers, n_heads, spatial_merge,
                                   vir_heads, heads_by_layer, K, cfg, letter_token_ids, all_letter_ids_flat,
                                   id_to_letter, imagenet_class_dirs, imagenet_class_names, raw_scores)
    free_gpu(model, processor)
    return result


def run_causal_eval_qwen(tag, model, processor, model_id_str, n_layers, n_heads, spatial_merge,
                          vir_heads, heads_by_layer, K, cfg, letter_token_ids, all_letter_ids_flat,
                          id_to_letter, imagenet_class_dirs, imagenet_class_names, raw_scores):
    ctrl_rng = np.random.RandomState(SEED + 777)
    control_draws, capped_layers, attempts = adaptive_control_draws(vir_heads, n_layers, n_heads, ctrl_rng)
    n_controls = len(control_draws)
    print(f"  [{tag}] adaptive R_CTRL: {n_controls}/{R_CTRL_MAX} accepted in {attempts} attempts", flush=True)
    for draw in control_draws:
        assert_layer_histogram_matches(vir_heads, draw, capped_layers=capped_layers)

    mcq_rng = np.random.RandomState(SEED + 555)
    mcq_samples = [build_mcq_sample(mcq_rng, imagenet_class_dirs, imagenet_class_names) for _ in range(N_CAUSAL)]

    def run_one(sample, hbl):
        inputs = _qwen_prepare_inputs(processor, sample["grid"].grid, sample["prompt"], DEVICE)
        prompt_length = int(inputs["input_ids"].shape[1])

        def hooks_fn(hbl_arg):
            img_start, img_end = _qwen_find_image_token_range(inputs, processor)
            region_ids, _ = assign_grid_cells_to_tokens(image_grid_thw=inputs["image_grid_thw"], rows=ROWS, cols=COLS, spatial_merge=spatial_merge)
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

        r = run_mcq_generate(model, inputs, prompt_length, hbl, hooks_fn, cfg["max_new_tokens"],
                              letter_token_ids, all_letter_ids_flat, id_to_letter)
        r["correct"] = r["predicted"] == sample["correct_letter"]
        return r

    baseline_res = [run_one(s, None) for s in tqdm(mcq_samples, desc=f"[{tag}] baseline", leave=False)]
    vir_res = [run_one(s, heads_by_layer) for s in tqdm(mcq_samples, desc=f"[{tag}] VIR", leave=False)]
    control_accs = []
    for draw in tqdm(control_draws, desc=f"[{tag}] controls", leave=False):
        cbl = group_heads_by_layer(draw)
        ctrl_res = [run_one(s, cbl) for s in mcq_samples]
        control_accs.append(float(np.mean([r["correct"] for r in ctrl_res])))

    return finalize_summary(tag, model_id_str, "qwen", n_layers, n_heads, K, baseline_res, vir_res,
                             control_accs, n_controls, raw_scores)


def finalize_summary(tag, model_id_str, family, n_layers, n_heads, K, baseline_res, vir_res, control_accs, n_controls, raw_scores):
    b_correct = [r["correct"] for r in baseline_res]
    v_correct = [r["correct"] for r in vir_res]
    baseline_acc = float(np.mean(b_correct))
    vir_acc = float(np.mean(v_correct))
    control_acc_mean = float(np.mean(control_accs)) if control_accs else float("nan")
    control_acc_std = float(np.std(control_accs)) if control_accs else float("nan")
    n_ge = sum(1 for a in control_accs if a >= vir_acc)
    perm_p = max(n_ge, 1) / (n_controls + 1) if n_ge > 0 else permutation_pvalue_floor(n_controls) if n_controls else float("nan")
    p_vs_baseline = mcnemar_p(b_correct, v_correct)
    summary = {
        "family": family, "checkpoint": tag, "model_id": model_id_str, "n_layers": n_layers, "n_heads": n_heads, "K": K,
        "n_controls": n_controls, "baseline_acc": baseline_acc, "vir_acc": vir_acc,
        "control_acc_mean": control_acc_mean, "control_acc_std": control_acc_std,
        "control_accuracies": control_accs, "n_controls_beating_vir": n_ge,
        "p_vir_vs_control_perm": perm_p, "p_vir_vs_baseline_mcnemar": p_vs_baseline,
        "raw_score_mean": float(raw_scores.mean()), "raw_score_max": float(raw_scores.max()),
    }
    print(f"  [{tag}] baseline_acc={baseline_acc:.3f}  VIR_acc={vir_acc:.3f}  "
          f"control_acc={control_acc_mean:.3f}+-{control_acc_std:.3f} (n={n_controls})  "
          f"n_beating_vir={n_ge}/{n_controls}  p(perm)={perm_p:.4f}  p(vs baseline)={p_vs_baseline:.3e}", flush=True)
    return summary


def run_gemma4_checkpoint(tag, cfg, imagenet_class_dirs, imagenet_class_names):
    from transformers import AutoModelForImageTextToText, AutoProcessor as _AutoProcessor2
    model_id_str = cfg["model_id"]
    print(f"\n=== [{tag}] Loading {model_id_str} (Gemma-4 family) ===", flush=True)
    processor = _AutoProcessor2.from_pretrained(model_id_str)
    model = AutoModelForImageTextToText.from_pretrained(model_id_str, torch_dtype=torch.bfloat16, attn_implementation="eager").to(DEVICE)
    model.eval()
    n_layers = len(model.model.language_model.layers)
    n_heads = model.config.text_config.num_attention_heads
    total_heads = n_layers * n_heads
    K = max(1, round(K_FRACTION * total_heads))
    print(f"{n_layers} layers x {n_heads} heads = {total_heads}  ->  K={K}", flush=True)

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

    def gemma4_assign_grid(g_h, g_w, rows, cols):
        fake_thw = torch.tensor([[1, g_h, g_w]])
        return assign_grid_cells_to_tokens(image_grid_thw=fake_thw, rows=rows, cols=cols, spatial_merge=1)

    letter_token_ids = get_letter_token_ids(processor.tokenizer, OPTION_LETTERS)
    all_letter_ids_flat = set(i for ids in letter_token_ids.values() for i in ids)
    id_to_letter = {i: l for l, ids in letter_token_ids.items() for i in ids}

    # ---- comics discovery ----
    rng = np.random.RandomState(SEED + 100)
    gaze_sum = np.zeros((N_PANELS, n_layers, n_heads, N_PANELS), dtype=np.float64)
    valid = 0
    for _ in tqdm(range(N_DISCOVERY), desc=f"[{tag}] comics discovery", leave=False):
        grid_image = build_comic_panel_grid(rng)
        region_ids = None
        per_prompt = []
        ok = True
        for panel_idx0 in range(N_PANELS):
            prompt = panel_query_prompt(panel_idx0 + 1, N_PANELS)
            try:
                inputs = gemma4_prepare_inputs(processor, grid_image, prompt, DEVICE)
                img_start, img_end = gemma4_find_image_token_range(inputs)
                n_image_tokens = img_end - img_start
                g_h, g_w = gemma4_output_grid(inputs["image_position_ids"], n_image_tokens)
                assert n_image_tokens == g_h * g_w, f"{n_image_tokens} != {g_h*g_w}"
                if region_ids is None:
                    region_ids, _ = gemma4_assign_grid(g_h, g_w, 1, N_PANELS)
                attn = collect_last_query_attentions(model, inputs)
                region_attn = aggregate_region_attention(attn_at_query=attn, inputs=inputs, processor=processor,
                                                           region_ids=region_ids, n_regions=N_PANELS)
                per_prompt.append(region_attn)
            except AssertionError:
                raise
            except Exception as exc:
                print(f"  Skipping panel {panel_idx0}: {exc}")
                ok = False
                break
        if not ok or len(per_prompt) != N_PANELS:
            continue
        for p_idx in range(N_PANELS):
            gaze_sum[p_idx] += per_prompt[p_idx]
        valid += 1
    print(f"  [{tag}] discovery valid={valid}/{N_DISCOVERY}", flush=True)

    mean_panel_attn = gaze_sum / max(valid, 1)
    raw_scores = np.zeros((n_layers, n_heads), dtype=np.float32)
    for l in range(n_layers):
        for h in range(n_heads):
            raw_scores[l, h] = float(np.mean([mean_panel_attn[p, l, h, p] for p in range(N_PANELS)]))
    ranked = rank_heads_by_score(raw_scores)
    vir_heads = [(r["layer"], r["head"]) for r in ranked[:K]]
    heads_by_layer = group_heads_by_layer(vir_heads)

    ctrl_rng = np.random.RandomState(SEED + 777)
    control_draws, capped_layers, attempts = adaptive_control_draws(vir_heads, n_layers, n_heads, ctrl_rng)
    n_controls = len(control_draws)
    print(f"  [{tag}] adaptive R_CTRL: {n_controls}/{R_CTRL_MAX} accepted in {attempts} attempts", flush=True)
    for draw in control_draws:
        assert_layer_histogram_matches(vir_heads, draw, capped_layers=capped_layers)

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

        r = run_mcq_generate(model, inputs, prompt_length, hbl, hooks_fn, cfg["max_new_tokens"],
                              letter_token_ids, all_letter_ids_flat, id_to_letter)
        r["correct"] = r["predicted"] == sample["correct_letter"]
        return r

    baseline_res = [run_one(s, None) for s in tqdm(mcq_samples, desc=f"[{tag}] baseline", leave=False)]
    vir_res = [run_one(s, heads_by_layer) for s in tqdm(mcq_samples, desc=f"[{tag}] VIR", leave=False)]
    control_accs = []
    for draw in tqdm(control_draws, desc=f"[{tag}] controls", leave=False):
        cbl = group_heads_by_layer(draw)
        ctrl_res = [run_one(s, cbl) for s in mcq_samples]
        control_accs.append(float(np.mean([r["correct"] for r in ctrl_res])))

    result = finalize_summary(tag, model_id_str, "gemma4", n_layers, n_heads, K, baseline_res, vir_res,
                               control_accs, n_controls, raw_scores)
    free_gpu(model, processor)
    return result


def main():
    imagenet_class_dirs = list_val_class_dirs(DEFAULT_IMAGENET_ROOT)
    imagenet_class_names = load_class_names(DEFAULT_IMAGENET_ROOT)
    print(f"{len(imagenet_class_dirs)} ImageNet classes available", flush=True)

    all_results = {}
    for tag, cfg in MODEL_SPECS.items():
        if cfg["family"] == "qwen":
            all_results[tag] = run_qwen_checkpoint(tag, cfg, imagenet_class_dirs, imagenet_class_names)
        elif cfg["family"] == "gemma4":
            all_results[tag] = run_gemma4_checkpoint(tag, cfg, imagenet_class_dirs, imagenet_class_names)
        else:
            raise ValueError(cfg["family"])

    outputs = make_output_paths("multimodel_comics_vir_mcq_imagenet2x2")
    dump_json(outputs.logs_dir / "summary.json", {
        "config": {"n_discovery": N_DISCOVERY, "n_causal": N_CAUSAL, "n_panels": N_PANELS,
                   "k_fraction": K_FRACTION, "r_ctrl_max": R_CTRL_MAX, "max_pairwise_overlap": MAX_PAIRWISE_OVERLAP,
                   "rows": ROWS, "cols": COLS, "cell_size": CELL_SIZE, "seed": SEED},
        "results": all_results,
    })
    print(f"\nSaved to {outputs.logs_dir / 'summary.json'}")

    print("\n" + "=" * 90)
    print("FINAL CROSS-MODEL SUMMARY (comics VIR discovery -> ImageNet 2x2 grid MCQ, adaptive R_CTRL<=10)")
    print("=" * 90)
    for tag, r in all_results.items():
        print(f"{tag:16s} baseline={r['baseline_acc']:.3f}  VIR={r['vir_acc']:.3f}  "
              f"ctrl={r['control_acc_mean']:.3f}+-{r['control_acc_std']:.3f} (n={r['n_controls']})  "
              f"beat={r['n_controls_beating_vir']}/{r['n_controls']}  p_perm={r['p_vir_vs_control_perm']:.4f}")


if __name__ == "__main__":
    main()
