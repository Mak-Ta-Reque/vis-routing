"""P0 grid experiments on Qwen3-VL-8B (icml2027 LIMITATIONS_PLAN, 2026-12-02). Same items, prompts, edits and cache layout as
experiments/73_clean_v3 (v3_lib): 199 leak-screened ImageNet grids, 4 option rotations, knockout -1e4, steering beta.

  E20  region-free control: S = top-100 heads by total image attention at the question words (no target region; discovery cell
       referring_qspan_imgmass, 400 strips per corpus, from discover.py), 20 layer-matched random groups; RKC (knockout) and
       RSC (beta=3) on all 199 items. Settings e20_comics, e20_coco.
         python grid_eval.py e20 --disc <dir with n400_*_referring_qspan_imgmass_raw_scores.npy> [--n-items N] [--R 20]
  E3   float32 vs bfloat16 at beta=1e4 (and beta=3 as reference): first 20 items, 4 settings (S only, heads from
       eval600/<setting>/k0100/heads.json); readouts as in v3 + attention of the steered heads at the last prompt row
       (share on the boosted cell, other cells, all image, text) for rotation 0.
         python grid_eval.py e3 --dtype float32|bfloat16 [--n-items 20]
Workers share units through claim directories (stale after 2 h) and write atomically. Output: $P0_OUT (default $V3_ROOT/p0).
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

V3 = Path(os.environ.get("V3_CODE", Path(__file__).resolve().parents[3] / "experiments" / "73_clean_v3"))
sys.path.insert(0, str(V3))
import v3_lib as V  # noqa: E402

K, CG = V.K, V.CG
OUT = Path(os.environ.get("P0_OUT", V.ROOT / "p0"))
STALE = 7200
E3_SETTINGS = ["comics_referring_qspan", "coco_ordinal_out", "comics_ordinal_last", "coco_referring_last"]
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def claim(name):
    c = OUT / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try:
        c.mkdir(); return True
    except FileExistsError:
        if (c / "done").exists() or time.time() - c.stat().st_mtime < STALE:
            return False
        os.utime(c); return True


def done(name):
    (OUT / "claims" / name / "done").touch()


def dump(obj, f):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp"); t.write_text(json.dumps(obj)); os.replace(t, f)


# ------------------------------------------------------------------ E20 --------------------------------------------------------
def e20(a):
    items = V.load_items(); items = items[: a.n_items] if a.n_items else items
    M = V.K.Model()
    for corpus in ("comics", "coco"):
        setting = f"e20_{corpus}"; base = OUT / "e20" / setting
        hf = base / "heads.json"
        if not hf.exists():
            sc = np.load(Path(a.disc) / f"n400_{corpus}_referring_qspan_imgmass_raw_scores.npy")
            real, ctrls = K.head_sets(sc, 100, a.R, M.n_layers, M.n_heads, setting)
            dump({"real": real, "random": ctrls, "source": str(a.disc)}, hf)
    for corpus in ("comics", "coco"):
        setting = f"e20_{corpus}"; base = OUT / "e20" / setting; h = json.loads((base / "heads.json").read_text())
        sets = [("S", h["real"])] + [(f"rand{i:03d}", r) for i, r in enumerate(h["random"][: a.R])]
        for name, heads in sets:
            unit = f"e20_{setting}_{name}_{len(items)}"
            if not claim(unit):
                continue
            heads = [tuple(x) for x in heads]; t0 = time.time()
            for it in items:
                f = base / "hide" / name / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(V.eval_hide(M, it, heads), f)
                f = base / "steer_beta3" / name / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(V.eval_steer(M, it, heads, 3.0), f)
            done(unit); log(f"E20 {setting} {name} ({time.time() - t0:.0f}s)")
    log("E20_DONE")


# ------------------------------------------------------------------ E3 ---------------------------------------------------------
@torch.no_grad()
def steered_attention(M, it, heads, beta):
    """Rotation 0, steer to each cell j: mean over the steered heads of their last-row attention share on cell j, the other
    cells, all image tokens and the text tokens. Edit applied through the attention mask, so the weights include it."""
    CG.BETA = float(beta); hbl = M.hbl(heads); img = V.grid(it); co = V.cers_options(it, 0)
    inp = M.inputs(img, V.cers_prompt(co)); cells, s0, s1 = M.cell_positions(inp); T = int(inp["input_ids"].shape[1])
    img_pos = set(range(s0, s1)); out = []
    try:
        for j in range(4):
            others = [t for i in range(4) if i != j for t in cells[i]]
            length = max(others + cells[j]) + 1
            hs = CG.register_mask_hooks(M.model, {l: M._hook(h, others, cells[j], length) for l, h in hbl.items()})
            try:
                o = M.model(**inp, use_cache=False, output_attentions=True, logits_to_keep=1)
            finally:
                CG.remove_handles(hs)
            vals = {"target": [], "other_cells": [], "image": [], "text": []}
            txt = [t for t in range(T) if t not in img_pos]
            for (L, H) in [(l, hh) for l, hs_ in hbl.items() for hh in hs_]:
                A = o.attentions[L][0, H, -1].float()
                if not torch.isfinite(A).all():
                    vals["target"].append(float("nan")); vals["other_cells"].append(float("nan")); vals["image"].append(float("nan")); vals["text"].append(float("nan")); continue
                vals["target"].append(float(A[cells[j]].sum())); vals["other_cells"].append(float(A[others].sum()))
                vals["image"].append(float(A[s0:s1].sum())); vals["text"].append(float(A[txt].sum()))
            out.append({k: float(np.nanmean(v)) for k, v in vals.items()} | {"n_nonfinite_heads": int(sum(np.isnan(vals["target"])))})
    finally:
        CG.BETA = float(CG.DEFAULT_SWAP_BIAS)
    return out


def e3(a):
    items = V.load_items()[: a.n_items]
    M = V.K.Model()
    if a.dtype == "float32":
        M.model = M.model.float(); _inputs = M.inputs
        M.inputs = lambda image, prompt: {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in _inputs(image, prompt).items()}
    log(f"E3 dtype {next(M.model.parameters()).dtype}")
    for setting in E3_SETTINGS:
        heads = [tuple(x) for x in json.loads((V.EVAL600 / setting / "k0100" / "heads.json").read_text())["real"]]
        unit = f"e3_{a.dtype}_{setting}_{len(items)}"
        if not claim(unit):
            continue
        base = OUT / "e3" / a.dtype / setting; t0 = time.time()
        for it in items:
            for beta in (3.0, 10000.0):
                f = base / f"steer_beta{int(beta)}" / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(V.eval_steer(M, it, heads, beta), f)
                f = base / f"attn_beta{int(beta)}" / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(steered_attention(M, it, heads, beta), f)
            f = base / "hide" / f"item_{it['id']:05d}.json"
            if not f.exists(): dump(V.eval_hide(M, it, heads), f)
        done(unit); log(f"E3 {a.dtype} {setting} ({time.time() - t0:.0f}s)")
    log("E3_DONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["e20", "e3"]); p.add_argument("--disc", default="")
    p.add_argument("--n-items", type=int, default=0); p.add_argument("--R", type=int, default=20); p.add_argument("--dtype", default="bfloat16")
    a = p.parse_args()
    if a.mode == "e3" and not a.n_items:
        a.n_items = 20
    {"e20": e20, "e3": e3}[a.mode](a)
