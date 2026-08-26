#!/usr/bin/env python3
"""Compute vis-head's own composite VIR score (compute_visual_head_scores --
the z-scored sum of spatial_sensitivity + object_localization +
spatial_correspondence, NOT the plain gaze/diagonal score) on the COCO 1x6
horizontal-strip corpus -- the best-performing discovery corpus found in
the geaze-head reproduction arc (GAZE_HEAD_REPRODUCTION_NOTES.md), but
using vis-head's stricter composite scoring method instead of raw gaze
score, to see if the composite VIR score does even better.

Mirrors the exact discovery pattern from vir_scoring_ablation_qwen3vl.ipynb's
run_comics_discovery(), swapping comic panels for random COCO val2014
photos (same 1x6 horizontal-strip tiling as geaze-head/01h).

Usage:
    python experiments/29_discover_vir_score_coco_hstrip.py --n-samples 500
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

REPO_ROOT = Path("/mnt/abka03/Projects/vis-head")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vis_head.common import DEFAULT_MODEL_ID, DEFAULT_N_PANELS, DEFAULT_SEED, DEFAULT_TARGET_HEIGHT, DEFAULT_GAP, dump_json, make_output_paths, ordinal, seed_everything
from vis_head.data import ComicStrip, _assemble_strip, _open_rgb, _resize_panels
from vis_head.vir import (
    aggregate_region_attention, collect_last_query_attentions, compute_visual_head_scores,
    per_sample_head_scores, rank_heads_by_score, save_head_ranking,
)
from vis_head.modeling import load_model_and_processor, model_dims, prepare_inputs
from vis_head.regions import assign_panels_to_tokens

DEFAULT_COCO_ROOT = Path("/mnt/abka03/raw_data_download/mscoco2024/val2014")
_NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def strip_query_prompt(panel_index: int, n_panels: int = 6) -> str:
    """Same as gaze_heads.gaze.panel_query_prompt with 'comic' removed."""
    count = _NUMBER_WORDS.get(n_panels, str(n_panels))
    return (
        f"Look carefully at this {count}-panel strip. "
        f"What is happening in the {ordinal(panel_index)} panel from the left? "
        "Answer briefly."
    )


def list_coco_images(coco_root: Path) -> list[Path]:
    return sorted(p for p in coco_root.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def build_coco_hstrip(
    rng: np.random.RandomState,
    image_paths: list[Path],
    n_panels: int = DEFAULT_N_PANELS,
    target_height: int = DEFAULT_TARGET_HEIGHT,
    gap: int = DEFAULT_GAP,
) -> ComicStrip:
    chosen_idx = rng.choice(len(image_paths), size=n_panels, replace=False)
    chosen_paths = [image_paths[i] for i in chosen_idx]
    raw_images = [_open_rgb(p) for p in chosen_paths]
    resized, widths = _resize_panels(raw_images, target_height=target_height)
    strip = _assemble_strip(resized, widths, gap=gap)
    return ComicStrip(
        name="_".join(p.stem for p in chosen_paths[:3]) + (f"_+{n_panels - 3}" if n_panels > 3 else ""),
        strip=strip, panels=resized, panel_widths=widths, panel_paths=chosen_paths,
        target_height=int(strip.size[1]),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Composite VIR-score discovery on a COCO horizontal strip.")
    p.add_argument("--coco-root", type=str, default=str(DEFAULT_COCO_ROOT))
    p.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n-samples", type=int, default=500)
    p.add_argument("--n-panels", type=int, default=DEFAULT_N_PANELS)
    p.add_argument("--target-height", type=int, default=DEFAULT_TARGET_HEIGHT)
    p.add_argument("--gap", type=int, default=DEFAULT_GAP)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output-name", type=str, default="vir_discovery_coco_hstrip")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    outputs = make_output_paths(args.output_name)
    n_panels = args.n_panels

    coco_root = Path(args.coco_root)
    image_paths = list_coco_images(coco_root)
    print(f"{len(image_paths)} COCO images available under {coco_root}", flush=True)
    print(f"Prompt example: {strip_query_prompt(3, n_panels)!r}", flush=True)

    model, processor = load_model_and_processor(model_id=args.model_id, device=args.device)
    n_layers, n_heads, spatial_merge = model_dims(model)

    rng = np.random.RandomState(args.seed)

    per_sample_raw: list[np.ndarray] = []       # (L,H), one per (strip, panel) sub-sample
    region_attn_all: list[np.ndarray] = []       # (L,H,n_panels), one per sub-sample
    target_cells_all: list[int] = []
    sampled_names: list[str] = []
    valid = 0

    for _ in tqdm(range(args.n_samples), desc="VIR discovery (COCO horizontal strip)"):
        strip = build_coco_hstrip(
            rng=rng, image_paths=image_paths,
            n_panels=n_panels, target_height=args.target_height, gap=args.gap,
        )
        region_ids = None
        per_query_region_attn = []
        ok = True

        for panel_index in range(1, n_panels + 1):
            prompt = strip_query_prompt(panel_index, n_panels=n_panels)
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
                per_query_region_attn.append(panel_attention)
            except Exception as exc:
                print(f"Skipping sample {strip.name} on panel {panel_index}: {exc}")
                ok = False
                break

        if not ok or len(per_query_region_attn) != n_panels:
            continue

        region_attn_by_query = np.stack(per_query_region_attn, axis=0)  # (n_panels, L, H, n_panels)
        for panel_idx0 in range(n_panels):
            scores = per_sample_head_scores(region_attn_by_query[panel_idx0], panel_idx0)
            per_sample_raw.append(scores["raw_target_mass"])
            region_attn_all.append(region_attn_by_query[panel_idx0])
            target_cells_all.append(panel_idx0)

        sampled_names.append(strip.name)
        valid += 1

    if valid == 0:
        raise RuntimeError("No valid samples were processed.")

    per_sample_raw_arr = np.stack(per_sample_raw, axis=0)          # (n_sub, L, H)
    region_attn_all_arr = np.stack(region_attn_all, axis=0)        # (n_sub, L, H, n_panels)
    target_cells_arr = np.asarray(target_cells_all)

    vhs_out = compute_visual_head_scores(region_attn_all_arr, target_cells_arr, prompt_ids=None)
    vhs = vhs_out["visual_head_score"].astype(np.float32)
    vhs_ranked = rank_heads_by_score(vhs)

    # "Raw" vir score -- per_sample_head_scores' raw_target_mass, averaged
    # across sub-samples. Per vir.py's own module docstring this is defined
    # identically to geaze-head's gaze score (mean diagonal attention mass
    # on the queried region) -- computed here via vis_head's own function
    # (per_sample_head_scores), not geaze-head's, to directly verify the two
    # measures actually agree rather than just match in prose.
    raw_vir_scores = per_sample_raw_arr.mean(axis=0).astype(np.float32)  # (L,H)
    raw_vir_ranked = rank_heads_by_score(raw_vir_scores)

    np.save(outputs.logs_dir / "visual_head_score.npy", vhs)
    np.save(outputs.logs_dir / "raw_vir_score.npy", raw_vir_scores)
    for key in ("object_localization", "spatial_correspondence", "spatial_sensitivity"):
        if key in vhs_out:
            np.save(outputs.logs_dir / f"{key}.npy", vhs_out[key].astype(np.float32))
    save_head_ranking(outputs.logs_dir / "vir_head_ranking.json", vhs_ranked)
    save_head_ranking(outputs.logs_dir / "raw_vir_head_ranking.json", raw_vir_ranked)

    top_k_overlap_check = 100
    vhs_top = {(r["layer"], r["head"]) for r in vhs_ranked[:top_k_overlap_check]}
    raw_top = {(r["layer"], r["head"]) for r in raw_vir_ranked[:top_k_overlap_check]}
    composite_vs_raw_overlap = len(vhs_top & raw_top) / top_k_overlap_check

    summary = {
        "config": {
            "data_source": "coco_horizontal_strip_composite_vir", "coco_root": args.coco_root, "model_id": args.model_id,
            "n_samples_requested": args.n_samples, "n_panels": n_panels, "target_height": args.target_height,
            "gap": args.gap, "seed": args.seed, "prompt_example": strip_query_prompt(3, n_panels),
        },
        "n_valid_strips": valid,
        "n_sub_samples": len(per_sample_raw),
        "sample_names": sampled_names[:50],
        "vir_top_heads": vhs_ranked[:50],
        "raw_vir_top_heads": raw_vir_ranked[:50],
        "top100_overlap_composite_vs_raw": composite_vs_raw_overlap,
    }
    dump_json(outputs.logs_dir / "summary.json", summary)

    print(f"\nSaved outputs to {outputs.logs_dir}")
    print(f"Top-100 overlap, composite VIR vs raw VIR: {composite_vs_raw_overlap:.2f}")
    print("\nTop 10 heads (composite VIR score, COCO horizontal strip):")
    for row in vhs_ranked[:10]:
        print(f"  L{row['layer']:02d} H{row['head']:02d} score={row['score']:.4f}")
    print("\nTop 10 heads (raw VIR score, COCO horizontal strip):")
    for row in raw_vir_ranked[:10]:
        print(f"  L{row['layer']:02d} H{row['head']:02d} score={row['score']:.4f}")


if __name__ == "__main__":
    main()
