"""E17 (icml2027 LIMITATIONS_PLAN, 2026-12-02): mechanism checks on Gemma-4-E4B, ported from experiments/76_robustness
(patch_ncs.py = output swap, patch_decomp.py = split swap) and the head-count sweep, through gridkit (Gemma-4 own screen, items,
head groups k=29). Gemma-4 specifics: per-layer head size (full-attention layers use global_head_dim), KV-shared layers reuse the
K/V of an earlier layer (recorded and patched per layer as they are used).

  swap   For head group S and cell i, the heads' outputs at every position after the image are replaced by their outputs from a run
         with cell i grayed (output swap), or recomputed from reference attention weights and/or reference values at the image
         positions (split swap: "pattern" = look, "value" = pass on, "both"). NCS = mean_{i != t} P(c | patch i) - P(c | patch t),
         located question, 4 rotations. Groups: 12 settings S + 10 layer-matched random groups for the 4 control settings.
         First 100 test items (gridkit split, n_dev=30). Gate: no-op patch exact; patching ALL heads removes the answer.
  ksweep Head count k in {1, 2, 4, 8, 16, 29} (29 = the paper's group, 8.7% of 336 heads): top-k of the discovery mean, 10
         layer-matched random groups per k, gridkit eval_item (steer beta=3 + knockout), first 50 test items, 12 settings.
Usage: python e17.py swap|ksweep|gate. Output: $E17_OUT/... (claims, atomic writes).
"""
import json, os, sys, time, zlib
from pathlib import Path

import numpy as np
import torch

from gridkit import config, screen as S, split as SP, headsets_io as HI, headsets as H
from gridkit.grids import cells
from gridkit.evaluate import item_tiles, eval_item
from gridkit.models.generic import GenericModel
import transformers.models.gemma4.modeling_gemma4 as GM
from vis_head.steering import _lm_layers

MODEL = os.environ.get("E17_MODEL", "gemma4_e4b_it"); KH = 29; OUT = Path(os.environ.get("E17_OUT", "e17_out")); STALE = 7200
CTRL4 = ["comics_referring_qspan", "coco_ordinal_out", "comics_ordinal_last", "coco_referring_last"]
MODES = ("output", "pattern", "value", "both")
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def claim(name):
    c = OUT / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try:
        c.mkdir(); return True
    except FileExistsError:
        if (c / "done").exists() or time.time() - c.stat().st_mtime < STALE: return False
        os.utime(c); return True


def done(name): (OUT / "claims" / name / "done").touch()


def dump(obj, f):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp"); t.write_text(json.dumps(obj)); os.replace(t, f)


def test_items(n):
    items = S.load_clean(MODEL, "imagenet", config.DATA / "imagenet"); _, test = SP.split_items(items, 30, 10 ** 6); return test[:n]


# ------------------------------------------------------------------ patching machinery ---------------------------------------
class ST:
    mode = None; lo = 0; img = None; ref = {}; heads = {}; pm = None; calls = 0


_orig = GM.eager_attention_forward


def _wrapped(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kw):
    out, w = _orig(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, softcap=softcap, **kw)
    if ST.mode is None or not isinstance(module, GM.Gemma4TextAttention): return out, w
    l = module.layer_idx
    if ST.mode == "record":
        ST.ref[l] = {"w": w[:, :, ST.lo:, :].detach().clone(), "v": value[:, :, ST.img, :].detach().clone(), "o": out[:, ST.lo:].detach().clone()}
        return out, w
    hs = ST.heads.get(l)
    if not hs: return out, w
    ST.calls += 1; R = ST.ref[l]; out = out.clone(); g = module.num_key_value_groups
    if ST.pm == "output":
        for h in hs: out[:, ST.lo:, h, :] = R["o"][:, :, h, :]
        return out, w
    Vmix = value.clone(); Vmix[:, :, ST.img, :] = R["v"]
    for h in hs:
        kv = h // g
        Wh = R["w"][:, h] if ST.pm in ("pattern", "both") else w[:, h, ST.lo:, :]
        Vh = (Vmix if ST.pm in ("value", "both") else value)[:, kv]
        out[:, ST.lo:, h, :] = torch.einsum("bqk,bkd->bqd", Wh.to(Vh.dtype), Vh).to(out.dtype)
    return out, w


GM.eager_attention_forward = _wrapped


@torch.no_grad()
def probs(m, inp):
    o = m.model(**inp, use_cache=False, logits_to_keep=1); lg = o.logits[0, -1].float(); lp = torch.softmax(lg[m.letter_ids], -1)
    return [round(float(v), 6) for v in lp], round(float(torch.softmax(lg, -1)[m.letter_ids].sum()), 6)


def record(m, inp, lo, img):
    ST.mode, ST.lo, ST.img, ST.ref = "record", lo, img, {}
    try: probs(m, inp)
    finally: ST.mode = None
    return dict(ST.ref)


def patched(m, inp, lo, img, ref, heads, pm):
    by = {}
    for l, h in heads: by.setdefault(l, []).append(h)
    ST.mode, ST.lo, ST.img, ST.ref, ST.heads, ST.pm = "patch", lo, img, ref, by, pm
    try: return probs(m, inp)
    finally: ST.mode, ST.heads = None, {}


def real_groups(m, groups):
    return {k: [(l, h) for l, hs in m.hbl(v).items() for h in hs] for k, v in groups.items()}


def run_item(m, it, tiles, groups, check=False):
    rec = {"item": it["id"], "rotations": []}; t = it["target_cell"]; full = cells.compose(tiles)
    ALL = [(l, h) for l in range(len(_lm_layers(m.model))) for h in range(m.n_heads)]
    for r in range(4):
        no = cells.ncs_options(it["target"], it["absent"], r); prompt = cells.ncs_prompt(t, no)
        inp = m.inputs(full, prompt); pos, _, _ = m.cell_positions(inp); lo = max(max(c) for c in pos) + 1; IMG = [x for c in pos for x in c]
        rr = {"rotation": r, "options": no, "correct": no.index(it["target"]), "baseline": probs(m, inp), "sets": {md: {} for md in MODES}}
        if check:
            same = record(m, inp, lo, IMG); gi = m.inputs(cells.compose(tiles, blank_cell=t), prompt); gray = record(m, gi, lo, IMG)
            rr["noop"] = {md: patched(m, inp, lo, IMG, same, ALL, md) for md in MODES}
            rr["all"] = {md: patched(m, inp, lo, IMG, gray, ALL, md) for md in MODES}; rr["gray_input"] = probs(m, gi); rr["calls"] = ST.calls
        for i in range(4):
            ref = record(m, m.inputs(cells.compose(tiles, blank_cell=i), prompt), lo, IMG)
            for key, hs in groups.items():
                for md in MODES: rr["sets"][md].setdefault(key, []).append(patched(m, inp, lo, IMG, ref, hs, md))
        rec["rotations"].append(rr)
    return rec


def swap_groups():
    g = {}
    for s in HI.SETTINGS:
        real, rnd = HI.load(MODEL, s, KH, 10 if s in CTRL4 else 0)
        g[f"{s}|S"] = real; g.update({f"{s}|rand{i:03d}": r for i, r in enumerate(rnd)})
    return g


def gate(m, n=6):
    rows = []
    for it in test_items(n):
        rec = run_item(m, it, item_tiles(it, config.DATA / "imagenet"), {}, check=True)
        for r0 in rec["rotations"]:
            c = r0["correct"]; rows.append({"base": r0["baseline"][0][c], "gray_input": r0["gray_input"][0][c],
                                            **{f"noop_{k}": v[0][c] for k, v in r0["noop"].items()}, **{f"all_{k}": v[0][c] for k, v in r0["all"].items()}})
    dump(rows, OUT / "gate.json"); import pandas as pd; d = pd.DataFrame(rows)
    print(d.describe().loc[["mean", "min", "max"]].round(4).to_string())
    print("max |noop - base|:", {k: float((d[f"noop_{k}"] - d.base).abs().max()) for k in MODES})


def swap(m, n=100):
    groups = real_groups(m, swap_groups()); items = test_items(n)
    for it in items:
        f = OUT / "swap" / f"item_{it['id']:05d}.json"
        if f.exists() or not claim(f"swap_{it['id']}"): continue
        t0 = time.time(); dump(run_item(m, it, item_tiles(it, config.DATA / "imagenet"), groups), f); done(f"swap_{it['id']}")
        log(f"swap item {it['id']} ({time.time() - t0:.0f}s)")


def ksweep(m, n=50):
    items = test_items(n); tiles = {it["id"]: item_tiles(it, config.DATA / "imagenet") for it in items}
    for s in HI.SETTINGS:
        sc = np.load(config.RESULTS / MODEL / "discovery" / "mean" / f"{s}.npy")
        for k in (1, 2, 4, 8, 16, 29):
            real = H.top_k(sc, k); rnd = H.layer_matched_random(real, m.n_layers, m.n_heads, 10, zlib.crc32(f"{s}|{k}|e17".encode()) % 100000)
            for name, heads in [("S", real)] + [(f"rand{i:02d}", r) for i, r in enumerate(rnd)]:
                unit = f"ks_{s}_{k}_{name}"
                if not claim(unit): continue
                heads = [tuple(x) for x in heads]
                for it in items:
                    f = OUT / "ksweep" / s / f"k{k:03d}" / name / f"item_{it['id']:05d}.json"
                    if not f.exists(): dump(eval_item(m, it, tiles[it["id"]], heads, 3.0), f)
                done(unit); log(f"ksweep {s} k={k} {name}")


if __name__ == "__main__":
    mode = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    m = GenericModel(MODEL)
    {"gate": lambda: gate(m, n or 6), "swap": lambda: swap(m, n or 100), "ksweep": lambda: ksweep(m, n or 50)}[mode](); log("E17_DONE")
