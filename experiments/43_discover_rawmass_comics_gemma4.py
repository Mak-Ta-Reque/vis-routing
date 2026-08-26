#!/usr/bin/env python3
"""Comics discovery (raw mass, positional prompt -- unchanged convention)
on Gemma-4-E4B-it, saving the full score matrix to disk this time (script
39's cross-model sweep discovered comics heads for this model too but never
persisted the raw scores, only the aggregate causal-eval result). Needed to
build a per-layer-10% quota ranking for the per-layer-quota-rescue test
(see GAZE_HEAD_REPRODUCTION_NOTES.md's "Per-layer quota selection" section)
on a second model, alongside Qwen3-VL-8B-Instruct.

Reuses the same 1x6 comic-panel grid + monkey-patch pattern from
experiments/39's run_gemma4_checkpoint.

Usage:
    python experiments/43_discover_rawmass_comics_gemma4.py --n-samples 300
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

REPO_ROOT = Path("/mnt/abka03/Projects/vis-head")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vis_head.common import DEFAULT_N_PANELS, DEFAULT_SEED, DEFAULT_TARGET_HEIGHT, DEFAULT_GAP, dump_json, make_output_paths, ordinal, seed_everything
from vis_head.data import sample_raw_panel_paths, _open_rgb
from vis_head.imagenet_grid import _open_rgb_square, _assemble_grid
from vis_head.vir import aggregate_region_attention, collect_last_query_attentions, rank_heads_by_score, save_head_ranking
from vis_head.regions import assign_grid_cells_to_tokens
import vis_head.vir as _vir_module
import vis_head.modeling as _modeling_module

DEVICE = "cuda:0"
SEED = DEFAULT_SEED
MODEL_ID = "google/gemma-4-E4B-it"
RAW_PANEL_ROOT = Path("/mnt/abka03/Projects/geaze-head/raw_panel_images")
N_PANELS = DEFAULT_N_PANELS
PANEL_CELL_SIZE = 224
PANEL_GAP = 0


def panel_query_prompt(panel_index: int, n_panels: int = N_PANELS) -> str:
    words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
    count = words.get(n_panels, str(n_panels))
    return (f"Look carefully at this {count}-panel comic strip. "
            f"What is happening in the {ordinal(panel_index)} panel from the left? Answer briefly.")


def build_comic_panel_grid(rng: np.random.RandomState):
    _, _, _, panel_paths = sample_raw_panel_paths(raw_panel_root=RAW_PANEL_ROOT, rng=rng, n_panels=N_PANELS)
    cell_images = [_open_rgb_square(p, PANEL_CELL_SIZE) for p in panel_paths]
    return _assemble_grid(cell_images, 1, N_PANELS, PANEL_CELL_SIZE, PANEL_GAP)


def gemma4_output_grid(pixel_position_ids, output_length):
    from vis_head.demo_adapters import gemma4_output_grid as _f
    return _f(pixel_position_ids, output_length)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Comics raw-mass discovery on Gemma-4-E4B-it, saving score matrix.")
    p.add_argument("--n-samples", type=int, default=300)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output-name", type=str, default="rawmass_discovery_comics_gemma4")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    outputs = make_output_paths(args.output_name)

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

    def gemma4_assign_grid(g_h, g_w, rows, cols):
        fake_thw = torch.tensor([[1, g_h, g_w]])
        return assign_grid_cells_to_tokens(image_grid_thw=fake_thw, rows=rows, cols=cols, spatial_merge=1)

    rng = np.random.RandomState(args.seed)
    gaze_sum = np.zeros((N_PANELS, n_layers, n_heads, N_PANELS), dtype=np.float64)
    valid = 0

    for _ in tqdm(range(args.n_samples), desc="Comics discovery (Gemma-4)"):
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
                print(f"Skipping panel {panel_idx0}: {exc}")
                ok = False
                break
        if not ok or len(per_prompt) != N_PANELS:
            continue
        for p_idx in range(N_PANELS):
            gaze_sum[p_idx] += per_prompt[p_idx]
        valid += 1

    print(f"discovery valid={valid}/{args.n_samples}", flush=True)
    if valid == 0:
        raise RuntimeError("No valid samples.")

    mean_panel_attn = gaze_sum / valid
    raw_scores = np.zeros((n_layers, n_heads), dtype=np.float32)
    for l in range(n_layers):
        for h in range(n_heads):
            raw_scores[l, h] = float(np.mean([mean_panel_attn[p, l, h, p] for p in range(N_PANELS)]))

    ranked = rank_heads_by_score(raw_scores)
    np.save(outputs.logs_dir / "raw_scores.npy", raw_scores)
    save_head_ranking(outputs.logs_dir / "raw_head_ranking.json", ranked)
    dump_json(outputs.logs_dir / "summary.json", {
        "config": {"model_id": MODEL_ID, "n_samples": args.n_samples, "n_panels": N_PANELS, "seed": args.seed},
        "n_layers": n_layers, "n_heads": n_heads, "n_valid": valid,
        "top_heads": ranked[:50],
    })
    print(f"Saved outputs to {outputs.logs_dir}", flush=True)
    print("Top 10 heads:", flush=True)
    for row in ranked[:10]:
        print(f"  L{row['layer']:02d} H{row['head']:02d} score={row['score']:.4f}")


if __name__ == "__main__":
    main()
