#!/usr/bin/env python3
"""Discovery on the raw COMICS corpus with Gaussian blur applied to each
panel before compositing -- tests whether blur helps or hurts comics
discovery the same way it was tested on the ImageNet 2x3 grid earlier
(GAZE_HEAD_REPRODUCTION_NOTES.md's blur sigma=3/8 sweep). Comics is
currently the ONLY ranking in this whole investigation with a solid causal
effect on ImageNet-2x2-grid MCQ (gaze=0.31, ctrl=0.183, 2/19 beat, p=0.10);
this checks whether blur pushes that further or hurts it, mirroring the
2x3-grid finding that mild blur can help but excessive blur backfires.

Prompt and scoring are UNCHANGED from the original comics discovery
(positional "what is happening in panel N", raw attention mass = gaze
score) -- only the panel images are blurred. Two sigma levels run
separately (sigma=3, sigma=8, matching the earlier ImageNet-grid sweep).

Usage:
    python experiments/36_discover_rawmass_comics_blur.py --sigma 3 --n-samples 500
    python experiments/36_discover_rawmass_comics_blur.py --sigma 8 --n-samples 500
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from tqdm.auto import tqdm

REPO_ROOT = Path("/mnt/abka03/Projects/vis-head")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vis_head.common import DEFAULT_MODEL_ID, DEFAULT_N_PANELS, DEFAULT_SEED, DEFAULT_TARGET_HEIGHT, DEFAULT_GAP, dump_json, make_output_paths, ordinal, seed_everything
from vis_head.data import ComicStrip, _assemble_strip, _resize_panels, sample_raw_panel_paths, _open_rgb
from vis_head.vir import aggregate_region_attention, collect_last_query_attentions, rank_heads_by_score, save_head_ranking
from vis_head.modeling import load_model_and_processor, model_dims, prepare_inputs
from vis_head.regions import assign_panels_to_tokens

RAW_PANEL_ROOT = Path("/mnt/abka03/Projects/geaze-head/raw_panel_images")
_NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def panel_query_prompt(panel_index: int, n_panels: int = 6) -> str:
    """Unchanged from the original comics discovery prompt."""
    count = _NUMBER_WORDS.get(n_panels, str(n_panels))
    return (
        f"Look carefully at this {count}-panel comic strip. "
        f"What is happening in the {ordinal(panel_index)} panel from the left? "
        "Answer briefly."
    )


def build_blurred_raw_strip(
    raw_panel_root: Path, rng: np.random.RandomState, sigma: float,
    n_panels: int = DEFAULT_N_PANELS, target_height: int = DEFAULT_TARGET_HEIGHT, gap: int = DEFAULT_GAP,
) -> ComicStrip:
    comic_id, page_num, start_idx, panel_paths = sample_raw_panel_paths(
        raw_panel_root=raw_panel_root, rng=rng, n_panels=n_panels,
    )
    raw_images = [_open_rgb(path) for path in panel_paths]
    blurred_images = [img.filter(ImageFilter.GaussianBlur(radius=sigma)) for img in raw_images]
    resized, widths = _resize_panels(blurred_images, target_height=target_height)
    strip = _assemble_strip(resized, widths, gap=gap)
    return ComicStrip(
        name=f"{comic_id}_page{page_num}_start{start_idx}",
        strip=strip, panels=resized, panel_widths=widths, panel_paths=panel_paths,
        target_height=int(strip.size[1]),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Raw-mass discovery on blurred comics panels.")
    p.add_argument("--raw-panel-root", type=str, default=str(RAW_PANEL_ROOT))
    p.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n-samples", type=int, default=500)
    p.add_argument("--n-panels", type=int, default=DEFAULT_N_PANELS)
    p.add_argument("--target-height", type=int, default=DEFAULT_TARGET_HEIGHT)
    p.add_argument("--gap", type=int, default=DEFAULT_GAP)
    p.add_argument("--sigma", type=float, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output-name", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    output_name = args.output_name or f"rawmass_discovery_comics_blur_sigma{args.sigma:g}"
    outputs = make_output_paths(output_name)
    n_panels = args.n_panels

    raw_panel_root = Path(args.raw_panel_root)
    print(f"Comics corpus: {raw_panel_root}  blur sigma={args.sigma}", flush=True)

    model, processor = load_model_and_processor(model_id=args.model_id, device=args.device)
    n_layers, n_heads, spatial_merge = model_dims(model)

    rng = np.random.RandomState(args.seed)

    gaze_sum = np.zeros((n_panels, n_layers, n_heads, n_panels), dtype=np.float64)
    sampled_names: list[str] = []
    valid_samples = 0

    for _ in tqdm(range(args.n_samples), desc=f"Raw-mass discovery (comics, blur sigma={args.sigma})"):
        try:
            strip = build_blurred_raw_strip(
                raw_panel_root=raw_panel_root, rng=rng, sigma=args.sigma,
                n_panels=n_panels, target_height=args.target_height, gap=args.gap,
            )
        except (RuntimeError, FileNotFoundError) as exc:
            print(f"Sampling failed: {exc}")
            continue

        region_ids = None
        ok = True
        per_prompt = []

        for panel_index in range(1, n_panels + 1):
            prompt = panel_query_prompt(panel_index, n_panels=n_panels)
            try:
                inputs = prepare_inputs(processor, strip.strip, prompt, args.device)
                if region_ids is None:
                    region_ids, _, _ = assign_panels_to_tokens(
                        image_grid_thw=inputs["image_grid_thw"], panel_widths=strip.panel_widths,
                        spatial_merge=spatial_merge,
                    )
                attn_at_query = collect_last_query_attentions(model, inputs)
                panel_attention = aggregate_region_attention(
                    attn_at_query=attn_at_query, inputs=inputs, processor=processor,
                    region_ids=region_ids, n_regions=n_panels,
                )
                per_prompt.append(panel_attention)
            except Exception as exc:
                print(f"Skipping sample {strip.name} on panel {panel_index}: {exc}")
                ok = False
                break

        if not ok or len(per_prompt) != n_panels:
            continue

        for prompt_idx in range(n_panels):
            gaze_sum[prompt_idx] += per_prompt[prompt_idx]

        sampled_names.append(strip.name)
        valid_samples += 1

    if valid_samples == 0:
        raise RuntimeError("No valid samples were processed.")

    mean_panel_attention = gaze_sum / float(valid_samples)
    raw_mass_scores = np.zeros((n_layers, n_heads), dtype=np.float32)
    for layer_idx in range(n_layers):
        for head_idx in range(n_heads):
            diag = [mean_panel_attention[p, layer_idx, head_idx, p] for p in range(n_panels)]
            raw_mass_scores[layer_idx, head_idx] = float(np.mean(diag))

    raw_mass_ranked = rank_heads_by_score(raw_mass_scores)

    np.save(outputs.logs_dir / "raw_mass_scores.npy", raw_mass_scores)
    save_head_ranking(outputs.logs_dir / "raw_mass_head_ranking.json", raw_mass_ranked)

    summary = {
        "config": {
            "data_source": "comics_raw_blurred", "raw_panel_root": args.raw_panel_root, "model_id": args.model_id,
            "n_samples_requested": args.n_samples, "n_panels": n_panels, "target_height": args.target_height,
            "gap": args.gap, "seed": args.seed, "blur_sigma": args.sigma,
        },
        "n_valid_samples": valid_samples,
        "sample_names": sampled_names[:50],
        "raw_mass_top_heads": raw_mass_ranked[:50],
    }
    dump_json(outputs.logs_dir / "summary.json", summary)

    print(f"\nSaved outputs to {outputs.logs_dir}")
    print(f"\nTop 10 heads (raw mass, comics blur sigma={args.sigma:g}):")
    for row in raw_mass_ranked[:10]:
        print(f"  L{row['layer']:02d} H{row['head']:02d} score={row['score']:.4f}")


if __name__ == "__main__":
    main()
