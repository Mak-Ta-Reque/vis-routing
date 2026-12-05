"""E14 (icml2027 LIMITATIONS_PLAN, 2026-12-02): hook check on Gemma-4-E4B and the steered heads' attention at beta=3 vs 1e4.

(A) Per-layer hook check. For each language-model layer l alone, the steering edit (+beta on cell 0, -beta on the other cells)
    is applied to ALL heads of layer l only. We read layer l's attention at the last prompt row with and without the edit and
    report the share on cell 0 and the max absolute change. A layer whose attention does not move ignores the hook. Layer type
    (sliding / full attention, KV-shared or not) from the model config. 5 grids, betas 3 and 1e4.
(B) The steered heads of 4 settings (k = 29, gridkit head-group files) at beta 3 and 1e4, steer to each cell, rotation 0:
    last-row attention share on the boosted cell, other cells, all image, text; non-finite rows; letter mass. 20 grids.
Grids: the first N leak-screened ImageNet 2x2 grids of the Qwen v3 pool (items_e14.json: paths + class names, exported from
v3_lib.load_items; composed with gridkit cells, the same 224 px geometry). Hooks only
read; nothing is trained. Output: $E14_OUT/{A,B}/item_XXXXX.json (atomic writes, skip existing).
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch

from PIL import Image  # noqa: E402
from gridkit.models.generic import GenericModel  # noqa: E402
from gridkit import headsets_io as HI  # noqa: E402
from gridkit.grids import cells as GC  # noqa: E402
from vis_head.steering import register_mask_hooks, remove_handles, _lm_layers  # noqa: E402

OUT = Path(os.environ.get("E14_OUT", "e14_out")); MODEL = os.environ.get("E14_MODEL", "gemma4_e4b_it"); KH = int(os.environ.get("E14_K", "29"))
NA, NB = int(os.environ.get("E14_NA", "5")), int(os.environ.get("E14_NB", "20"))
SETTINGS = ["comics_referring_qspan", "coco_ordinal_out", "comics_ordinal_last", "coco_referring_last"]
IMROOT = Path(os.environ["VIR_IMAGENET_ROOT"])
grid = lambda it: GC.compose([GC.square_tile(Image.open(IMROOT / p).convert("RGB")) for p in it["paths"]])
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def dump(obj, f):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp"); t.write_text(json.dumps(obj)); os.replace(t, f)


def layer_types(model):
    cfg = getattr(model.config, "text_config", model.config)
    lt = list(getattr(cfg, "layer_types", []) or [])
    n = len(_lm_layers(model)); shared = int(getattr(cfg, "num_kv_shared_layers", 0) or 0)
    return [{"layer": l, "type": (lt[l] if l < len(lt) else "?"), "kv_shared": l >= n - shared} for l in range(n)]


@torch.no_grad()
def attn_last(m, inp, hooks):
    hs = register_mask_hooks(m.model, hooks) if hooks else []
    try:
        o = m.model(**inp, use_cache=False, output_attentions=True, logits_to_keep=1)
    finally:
        remove_handles(hs)
    logits = o.logits[0, -1].float(); mass = float(torch.softmax(logits, -1)[m.letter_ids].sum())
    return [a[0, :, -1].float().cpu() for a in o.attentions], mass


def part_a(m, items):
    lts = layer_types(m.model); nL = len(lts)
    for it in items:
        f = OUT / "A" / f"item_{it['id']:05d}.json"
        if f.exists(): continue
        co = GC.cers_options(it["cell_names"], 0); inp = m.inputs(grid(it), GC.cers_prompt(co)); pos, s0, s1 = m.cell_positions(inp)
        others = [x for i in (1, 2, 3) for x in pos[i]]; length = max(others + pos[0]) + 1
        base, _ = attn_last(m, inp, None); rec = {"layers": lts, "n_image_tokens": s1 - s0, "rows": []}
        for beta in (3.0, 1e4):
            for l in range(nL):
                A, mass = attn_last(m, inp, {l: m._hook(list(range(base[l].shape[0])), others, pos[0], length, beta)})
                b0, a0 = base[l], A[l]
                rec["rows"].append({"beta": beta, "layer": l, "share_cell0_before": float(b0[:, pos[0]].sum(-1).mean()),
                                    "share_cell0_after": float(a0[:, pos[0]].sum(-1).mean()) if torch.isfinite(a0).all() else float("nan"),
                                    "max_abs_change": float((a0 - b0).abs().max()) if torch.isfinite(a0).all() else float("nan"),
                                    "nonfinite": int((~torch.isfinite(a0)).any(-1).sum()), "letter_mass": mass})
        dump(rec, f); log(f"A item {it['id']}")


def part_b(m, items):
    for setting in SETTINGS:
        real, _ = HI.load(MODEL, setting, KH, 0); hbl = m.hbl(real)
        for it in items:
            f = OUT / "B" / setting / f"item_{it['id']:05d}.json"
            if f.exists(): continue
            co = GC.cers_options(it["cell_names"], 0); inp = m.inputs(grid(it), GC.cers_prompt(co)); pos, s0, s1 = m.cell_positions(inp)
            T = int(inp["input_ids"].shape[1]); txt = [t for t in range(T) if not (s0 <= t < s1)]; rows = []
            for beta in (3.0, 1e4):
                for j in range(4):
                    others = [x for i in range(4) if i != j for x in pos[i]]; length = max(others + pos[j]) + 1
                    A, mass = attn_last(m, inp, {l: m._hook(h, others, pos[j], length, beta) for l, h in hbl.items()})
                    v = {"target": [], "other_cells": [], "image": [], "text": []}; bad = 0
                    for l, hs in hbl.items():
                        for h in hs:
                            a = A[l][h]
                            if not torch.isfinite(a).all(): bad += 1; continue
                            v["target"].append(float(a[pos[j]].sum())); v["other_cells"].append(float(a[others].sum()))
                            v["image"].append(float(a[s0:s1].sum())); v["text"].append(float(a[txt].sum()))
                    rows.append({"beta": beta, "cell": j, "letter_mass": mass, "nonfinite_heads": bad, **{k: float(np.mean(x)) if x else float("nan") for k, x in v.items()}})
            dump({"setting": setting, "k": KH, "n_heads": len(real), "rows": rows}, f)
        log(f"B {setting} done")


if __name__ == "__main__":
    items = json.loads(Path(os.environ.get("E14_ITEMS", "items_e14.json")).read_text())
    m = GenericModel(MODEL); log(f"{MODEL}: {len(_lm_layers(m.model))} LM layers, {m.n_heads} heads, {m.n_layers} discovery layers")
    part_a(m, items[:NA]); part_b(m, items[:NB]); log("E14_DONE")
