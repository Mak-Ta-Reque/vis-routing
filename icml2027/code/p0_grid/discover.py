"""E15/E20 (icml2027, 2026-12-02): copy of session_handoff_2026-09-25/scripts/discover_persample.py with one added cell,
"referring_qspan_imgmass" (E20): the referring question-word score with the target box replaced by the whole image, i.e.
total image attention at the question words, no region. Output dir via --out (default unchanged).

Per-sample discovery scores for the query x attention-source cells, same
corpora/prompts/scoring as discover_all12_n400.py / discover_coco_n400.py, but
keeping every strip's (L, H) score so split-half noise ceilings can be computed.
Also used to run discovery on a second model (--model-key).
Saves logs/persample/{model_key}/{corpus}_{cell}_persample.npy (N, L, H) and
logs/persample/{model_key}/n400_{corpus}_{cell}_raw_scores.npy (mean over N).
"""
import argparse, importlib.util, os, sys, tempfile, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--repo-root", default="/mnt/abka03/Projects/vis-head")
p.add_argument("--model-key", default="qwen3_vl_instruct")
p.add_argument("--corpus", choices=["comics", "coco"], required=True)
p.add_argument("--cells", default="ordinal_last,ordinal_qspan,referring_last,referring_qspan,referring_out")
p.add_argument("--n-strips", type=int, default=400)
p.add_argument("--device", default="cuda:0")
p.add_argument("--out", default="")
args = p.parse_args()

REPO_ROOT = Path(args.repo_root)
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch
from PIL import Image

from vis_head.common import DEFAULT_COMICS_ROOT, DEFAULT_N_PANELS, DEFAULT_TARGET_HEIGHT, DEFAULT_GAP
from vis_head.data import ensure_comics_downloaded, build_strip
from vis_head.regions import assign_panels_to_tokens
from vis_head.vir import aggregate_region_attention, collect_last_query_attentions, per_sample_head_scores, ordinal
from vis_head.vrh import VrhSample, compute_vrh_scores
from vis_head import multi_family as mf
from vis_head.steering import wait_for_gpu_memory
from vis_head.modeling import decode_generated_text, run_generation

spec = importlib.util.spec_from_file_location(
    "crossover60", REPO_ROOT / "experiments" / "60_mechanism_query_vs_attnsource_crossover.py")
crossover60 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crossover60)

SEED = 0
N_PANELS = DEFAULT_N_PANELS
DEVICE = args.device
CELLS = args.cells.split(",")
OUT = Path(args.out) if args.out else REPO_ROOT / "logs" / "persample" / args.model_key
OUT.mkdir(parents=True, exist_ok=True)
_NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def strip_query_prompt(panel_index_1based, n_panels=N_PANELS):
    count = _NUMBER_WORDS.get(n_panels, str(n_panels))
    return (f"Look carefully at this {count}-panel strip. "
            f"What is happening in the {ordinal(panel_index_1based)} panel from the left? "
            "Answer briefly.")


def build_comics_strips(model, processor, family, rng, tmp_dir, n):
    comic_dirs = ensure_comics_downloaded(DEFAULT_COMICS_ROOT, n_panels=N_PANELS, min_count=n)
    idx = rng.choice(len(comic_dirs), size=n, replace=len(comic_dirs) < n)
    strips = []
    caption_prompt = "Name the main subject of this image in 2 to 4 words. Answer with only the short phrase, nothing else."
    for i in idx:
        cs = build_strip(comic_dirs[i], n_panels=N_PANELS, target_height=DEFAULT_TARGET_HEIGHT, gap=DEFAULT_GAP)
        target_panel = int(rng.randint(N_PANELS))
        x_offset = int(sum(cs.panel_widths[:target_panel]))
        panel_w = int(cs.panel_widths[target_panel])
        panel_h = int(cs.strip.size[1])
        strip_path = tmp_dir / f"comics_{len(strips):05d}.png"
        cs.strip.convert("RGB").save(strip_path)
        inputs = mf.prepare_inputs(family, processor, cs.panels[target_panel], caption_prompt, DEVICE)
        prompt_length = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            seq = run_generation(model=model, inputs=inputs, max_new_tokens=12)
        text = decode_generated_text(processor, seq, prompt_length).strip().strip(".").lower() or "the scene"
        strips.append({
            "image_path": str(strip_path), "panel_widths": cs.panel_widths, "target_panel": target_panel,
            "category": text, "query": f"Find the {text}.",
            "bbox_xywh": [x_offset, 0, panel_w, panel_h],
            "image_width": int(cs.strip.size[0]), "image_height": panel_h,
        })
        torch.cuda.empty_cache()
    return strips


def ordinal_last_one(model, processor, family, s):
    image = Image.open(s["image_path"]).convert("RGB")
    region_ids, per_panel = None, []
    for panel_1based in range(1, N_PANELS + 1):
        prompt = strip_query_prompt(panel_1based, N_PANELS)
        inputs = mf.prepare_inputs(family, processor, image, prompt, DEVICE)
        if region_ids is None:
            region_ids, _, _ = assign_panels_to_tokens(
                image_grid_thw=inputs["image_grid_thw"], panel_widths=s["panel_widths"],
                spatial_merge=mf._qwen_spatial_merge(model))
        attn = collect_last_query_attentions(model, inputs)
        pa = aggregate_region_attention(attn_at_query=attn, inputs=inputs, processor=processor,
                                        region_ids=region_ids, n_regions=N_PANELS)
        per_panel.append(per_sample_head_scores(pa, panel_1based - 1)["raw_target_mass"])
    return np.mean(per_panel, axis=0)


def vrh_one(model, processor, family, s, query_type):
    vs = [VrhSample(sample_id=0, image_id=0, image_path=s["image_path"], query=s["query"],
                    bbox_xywh=s["bbox_xywh"], image_width=s["image_width"], image_height=s["image_height"])]
    kw = {"output_max_new_tokens": 16} if query_type == "output" else {}
    score, _ = compute_vrh_scores(model, processor, family, vs, DEVICE, query_type=query_type, aggregation="sum", **kw)
    return score


def score_one(cell, model, processor, family, s):
    if cell == "ordinal_last":
        return ordinal_last_one(model, processor, family, s)
    if cell == "ordinal_qspan":
        return crossover60.score_ordinal_qspan(model, processor, family, [s], DEVICE)
    if cell == "ordinal_out":
        return crossover60.score_ordinal_out(model, processor, family, [s], DEVICE)
    if cell == "referring_last":
        return crossover60.score_referring_last(model, processor, family, [s], DEVICE)
    if cell == "referring_qspan":
        return vrh_one(model, processor, family, s, "input")
    if cell == "referring_qspan_imgmass":
        s2 = dict(s); s2["bbox_xywh"] = [0, 0, int(s["image_width"]), int(s["image_height"])]
        return vrh_one(model, processor, family, s2, "input")
    if cell == "referring_out":
        return vrh_one(model, processor, family, s, "output")
    raise ValueError(cell)


wait_for_gpu_memory(16.0, device=int(DEVICE.split(":")[-1] or 0), timeout_s=3600.0)
model, processor, family, n_layers, n_heads = mf.load_model(args.model_key, device=DEVICE)
print(f"Loaded {args.model_key} ({n_layers}x{n_heads} heads)", flush=True)

tmp_dir = Path(tempfile.mkdtemp(prefix=f"persample_{args.corpus}_"))
if args.corpus == "comics":
    strips = build_comics_strips(model, processor, family, np.random.RandomState(SEED), tmp_dir, args.n_strips)
else:
    strips = crossover60.build_corpus(args.n_strips, tmp_dir, seed=SEED)
print(f"Built {len(strips)} {args.corpus} strips", flush=True)

for cell in CELLS:
    path = OUT / f"{args.corpus}_{cell}_persample.npy"
    if path.exists():
        print(f"[skip] {path} exists", flush=True)
        continue
    rows, t0 = [], time.time()
    for i, s in enumerate(strips):
        try:
            rows.append(np.asarray(score_one(cell, model, processor, family, s), dtype=np.float32))
        except Exception as exc:
            print(f"  [{cell}] strip {i} failed: {exc}", flush=True)
            rows.append(np.full((n_layers, n_heads), np.nan, dtype=np.float32))
        torch.cuda.empty_cache()
        if (i + 1) % 50 == 0:
            print(f"  [{cell}] {i + 1}/{len(strips)}  {time.time() - t0:.0f}s", flush=True)
    arr = np.stack(rows)
    np.save(path, arr)
    np.save(OUT / f"n400_{args.corpus}_{cell}_raw_scores.npy", np.nanmean(arr, axis=0).astype(np.float32))
    print(f"saved {cell}: {arr.shape}, {int(np.isnan(arr[:, 0, 0]).sum())} failed strips", flush=True)

print("Done.", flush=True)
