#!/usr/bin/env python3
"""Discovery on a horizontal strip of 6 ImageNet images, using a NAMED-OBJECT
prompt ("Find the {class_name}.") instead of the positional "what is
happening in panel N" query used in experiments/29 and geaze-head's 01g/01h.
The named object is only present in ONE of the 6 panels (distinct classes
per panel), so the query is unambiguous and the target panel is the one
containing that class -- same diagonal-attention structure as the
positional-query variant, but the query itself names the content instead of
asking about position, matching vis_head.coco's own "Find the {category}."
convention (`instruction_for_category`) and the ImageNet-grid MCQ notebook's
"What shows the {name}?" discovery prompt style.

Heads are scored by raw attention mass on the target/queried panel, averaged
across samples -- the same measure as gaze score / raw VIR score (see
GAZE_HEAD_REPRODUCTION_NOTES.md's "raw VIR score = gaze score" verification),
computed directly here rather than via the composite VIR score.

Usage:
    python experiments/33_discover_rawmass_imagenet_hstrip_namedobject.py --n-samples 500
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

from vis_head.common import DEFAULT_MODEL_ID, DEFAULT_N_PANELS, DEFAULT_SEED, DEFAULT_TARGET_HEIGHT, DEFAULT_GAP, dump_json, make_output_paths, seed_everything
from vis_head.data import ComicStrip, _assemble_strip, _open_rgb, _resize_panels
from vis_head.vir import aggregate_region_attention, collect_last_query_attentions, rank_heads_by_score, save_head_ranking
from vis_head.modeling import load_model_and_processor, model_dims, prepare_inputs
from vis_head.regions import assign_panels_to_tokens
from vis_head.imagenet_grid import DEFAULT_IMAGENET_ROOT, list_val_class_dirs, load_class_names


def named_object_prompt(class_name: str) -> str:
    """Matches vis_head.coco.instruction_for_category's convention."""
    return f"Find the {class_name.strip()}."


def build_imagenet_hstrip_named(
    rng: np.random.RandomState,
    class_dirs: list[Path],
    class_names: dict[str, str],
    n_panels: int = DEFAULT_N_PANELS,
    target_height: int = DEFAULT_TARGET_HEIGHT,
    gap: int = DEFAULT_GAP,
) -> tuple[ComicStrip, list[str]]:
    chosen = [class_dirs[i] for i in rng.choice(len(class_dirs), size=n_panels, replace=False)]
    raw_images, names = [], []
    for class_dir in chosen:
        images = sorted(p for p in class_dir.iterdir() if p.suffix.upper() in (".JPEG", ".JPG", ".PNG"))
        image_path = images[int(rng.randint(len(images)))]
        raw_images.append(_open_rgb(image_path))
        names.append(class_names.get(class_dir.name, class_dir.name))

    resized, widths = _resize_panels(raw_images, target_height=target_height)
    strip = _assemble_strip(resized, widths, gap=gap)
    comic_strip = ComicStrip(
        name="_".join(names[:3]) + (f"_+{n_panels - 3}" if n_panels > 3 else ""),
        strip=strip, panels=resized, panel_widths=widths, panel_paths=[],
        target_height=int(strip.size[1]),
    )
    return comic_strip, names


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Raw-mass discovery on an ImageNet horizontal strip, named-object prompt.")
    p.add_argument("--imagenet-root", type=str, default=str(DEFAULT_IMAGENET_ROOT))
    p.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n-samples", type=int, default=500)
    p.add_argument("--n-panels", type=int, default=DEFAULT_N_PANELS)
    p.add_argument("--target-height", type=int, default=DEFAULT_TARGET_HEIGHT)
    p.add_argument("--gap", type=int, default=DEFAULT_GAP)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output-name", type=str, default="rawmass_discovery_imagenet_hstrip_namedobject")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    outputs = make_output_paths(args.output_name)
    n_panels = args.n_panels

    imagenet_root = Path(args.imagenet_root)
    class_dirs = list_val_class_dirs(imagenet_root)
    class_names = load_class_names(imagenet_root)
    print(f"{len(class_dirs)} ImageNet classes available under {imagenet_root}", flush=True)

    model, processor = load_model_and_processor(model_id=args.model_id, device=args.device)
    n_layers, n_heads, spatial_merge = model_dims(model)

    rng = np.random.RandomState(args.seed)

    gaze_sum = np.zeros((n_panels, n_layers, n_heads, n_panels), dtype=np.float64)
    sampled_names: list[str] = []
    valid_samples = 0
    example_prompt = None

    for _ in tqdm(range(args.n_samples), desc="Raw-mass discovery (ImageNet hstrip, named-object prompt)"):
        strip, panel_names = build_imagenet_hstrip_named(
            rng=rng, class_dirs=class_dirs, class_names=class_names,
            n_panels=n_panels, target_height=args.target_height, gap=args.gap,
        )
        region_ids = None
        ok = True
        per_prompt = []

        for panel_idx0 in range(n_panels):
            prompt = named_object_prompt(panel_names[panel_idx0])
            if example_prompt is None:
                example_prompt = prompt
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
                print(f"Skipping sample {strip.name} on panel {panel_idx0}: {exc}")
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
    np.save(outputs.logs_dir / "mean_panel_attention.npy", mean_panel_attention.astype(np.float32))
    save_head_ranking(outputs.logs_dir / "raw_mass_head_ranking.json", raw_mass_ranked)

    summary = {
        "config": {
            "data_source": "imagenet_horizontal_strip_named_object", "imagenet_root": args.imagenet_root,
            "model_id": args.model_id, "n_samples_requested": args.n_samples, "n_panels": n_panels,
            "target_height": args.target_height, "gap": args.gap, "seed": args.seed,
            "prompt_example": example_prompt,
        },
        "n_valid_samples": valid_samples,
        "sample_names": sampled_names[:50],
        "raw_mass_top_heads": raw_mass_ranked[:50],
    }
    dump_json(outputs.logs_dir / "summary.json", summary)

    print(f"\nSaved outputs to {outputs.logs_dir}")
    print(f"Prompt example: {example_prompt!r}")
    print("\nTop 10 heads (raw mass, ImageNet hstrip, named-object prompt):")
    for row in raw_mass_ranked[:10]:
        print(f"  L{row['layer']:02d} H{row['head']:02d} score={row['score']:.4f}")


if __name__ == "__main__":
    main()
