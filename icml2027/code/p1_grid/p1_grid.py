"""P1 grid experiments on Qwen3-VL-8B (icml2027 LIMITATIONS_PLAN, 2026-12-02). Same items, prompts, edits and cache layout as
experiments/73_clean_v3 (v3_lib.eval_hide = knockout -1e4, v3_lib.eval_steer = steering beta). Heads from the 600-strip discovery
means (DISC_ROOT/mean) unless stated. Workers share units through claim directories (stale after 2 h), atomic writes.

  e18dip  k=50 dip: for the 4 question-word settings, groups top40, top50, top63, r41_50 (ranks 41-50 alone) and loo_r (top50
          without the head of rank r, r = 41..50); knockout on all 199 items. Plus the unedited last-row attention of the
          rank-41..50 heads per cell on the NCS prompt (first 50 items).
  e18col  cm-ord-last exception: steering (beta=3) with its top-5 and top-20 heads alone and 10 layer-matched random groups each,
          first 100 items.
  e22     any-layer random control: 4 settings (cm-ref-qsp, co-ord-out, cm-ord-last, co-ref-last), 20 random groups of 100 heads
          drawn uniformly from ALL heads (S excluded), first 100 items, knockout + steering beta=3.
  e16     gradient finder test: top-100 of each E16 score (E16_OUT/<corpus>_<q>_grad.npy) + 20 layer-matched random groups, 199
          items, knockout + steering beta=3.
  e25     discovery bootstrap: 4 settings (cm/co-ref-qsp, cm/co-ref-last), 10 bootstrap resamples of the 400 per-strip discovery
          scores (PERSAMPLE dir, the noise-ceiling data), top-100 of each resample, all 199 items, knockout + steering beta=3.
Usage: python p1_grid.py <mode> [--n-items N]. Output: $P1_OUT/<mode>/<setting>/<group>/{hide,steer_beta3}/item_XXXXX.json
"""
import argparse, json, os, sys, time, zlib
from pathlib import Path

import numpy as np
import torch

V3 = Path(os.environ.get("V3_CODE", Path(__file__).resolve().parents[3] / "experiments" / "73_clean_v3"))
sys.path.insert(0, str(V3))
import v3_lib as V  # noqa: E402
from vis_head.vir import flat_topk_head_selection  # noqa: E402

K, CG = V.K, V.CG
OUT = Path(os.environ.get("P1_OUT", V.ROOT / "p1"))
PERSAMPLE = Path(os.environ.get("PERSAMPLE", "persample_old"))
STALE = 7200
QSP = ["comics_ordinal_qspan", "comics_referring_qspan", "coco_ordinal_qspan", "coco_referring_qspan"]
CTRL4 = ["comics_referring_qspan", "coco_ordinal_out", "comics_ordinal_last", "coco_referring_last"]
BOOT4 = ["comics_referring_qspan", "coco_referring_qspan", "comics_referring_last", "coco_referring_last"]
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


def ranked(setting):
    corpus, q, src = setting.split("_"); sc = np.load(V.DISC600 / f"{corpus}_{q}_{src}.npy")
    return [(int(l), int(h)) for l, h in flat_topk_head_selection(sc, 200)], sc


def groups_file(mode, setting, make):
    f = OUT / mode / setting / "groups.json"
    if not f.exists():
        dump(make(), f)
    return {k: [tuple(x) for x in v] for k, v in json.loads(f.read_text()).items()}


def run_groups(M, mode, setting, groups, items, hide=True, steer=True):
    base = OUT / mode / setting
    for name, heads in groups.items():
        unit = f"{mode}_{setting}_{name}_{len(items)}"
        if not claim(unit):
            continue
        t0 = time.time()
        for it in items:
            if hide:
                f = base / name / "hide" / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(V.eval_hide(M, it, heads), f)
            if steer:
                f = base / name / "steer_beta3" / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(V.eval_steer(M, it, heads, 3.0), f)
        done(unit); log(f"{mode} {setting} {name} ({time.time() - t0:.0f}s)")


@torch.no_grad()
def cell_attention(M, it, heads):
    """Unedited last-row attention of each head on the 4 cells (NCS prompt, rotation 0)."""
    inp = M.inputs(V.grid(it), V.ncs_prompt(it, V.ncs_options(it, 0))); cells, s0, s1 = M.cell_positions(inp)
    o = M.model(**inp, use_cache=False, output_attentions=True, logits_to_keep=1)
    out = []                                                     # Qwen3-VL: discovery layer index = LM layer index (no remap)
    for l, h in heads:
        a = o.attentions[l][0, h, -1].float()
        out.append({"head": [l, h], "cells": [float(a[c].sum()) for c in cells], "image": float(a[s0:s1].sum()), "target_cell": it["target_cell"]})
    return out


def e18dip(M, items):
    for s in QSP:
        r, _ = ranked(s)
        groups = groups_file("e18dip", s, lambda: {"top40": r[:40], "top50": r[:50], "top63": r[:63], "r41_50": r[40:50],
                                                   **{f"loo{q}": [h for i, h in enumerate(r[:50]) if i != q - 1] for q in range(41, 51)}})
        run_groups(M, "e18dip", s, groups, items, steer=False)
        unit = f"e18dip_{s}_attn"
        if claim(unit):
            for it in items[:50]:
                f = OUT / "e18dip" / s / "attn_r41_50" / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(cell_attention(M, it, r[40:50]), f)
            done(unit)


def e18col(M, items):
    s = "comics_ordinal_last"; r, _ = ranked(s)

    def make():
        g = {}
        for k in (5, 20):
            real = r[:k]; rng = np.random.RandomState(K.SEED + zlib.crc32(f"{s}|{k}|e18".encode()) % 100000)
            ctrls, _ = K.layer_matched_random_controls(real, M.n_layers, M.n_heads, 10, rng, cap_to_available=True)
            g[f"top{k}"] = real; g.update({f"top{k}_rand{i:02d}": [tuple(map(int, x)) for x in c] for i, c in enumerate(ctrls)})
        return g
    run_groups(M, "e18col", s, groups_file("e18col", s, make), items, hide=False)


def e22(M, items):
    for s in CTRL4:
        real = [tuple(x) for x in json.loads((V.EVAL600 / s / "k0100" / "heads.json").read_text())["real"]]

        def make():
            rng = np.random.RandomState(K.SEED + zlib.crc32(f"{s}|e22".encode()) % 100000); S = set(real)
            pool = [(l, h) for l in range(M.n_layers) for h in range(M.n_heads) if (l, h) not in S]
            return {f"anyrand{i:02d}": [pool[j] for j in rng.choice(len(pool), len(real), replace=False)] for i in range(20)}
        run_groups(M, "e22", s, groups_file("e22", s, make), items)


def e16(M, items):
    """E16 test: top-100 of each gradient x activation score (e16_discover.py) + 20 layer-matched random groups, knockout + beta=3."""
    D = Path(os.environ["E16_OUT"])
    for corpus in ("comics", "coco"):
        for q in ("ordinal", "referring"):
            s = f"e16_{corpus}_{q}"; f = D / f"{corpus}_{q}_grad.npy"
            if not f.exists(): log(f"missing {f}"); continue
            def make(f=f, s=s):
                real, ctrls = K.head_sets(np.load(f), 100, 20, M.n_layers, M.n_heads, s)
                return {"S": real, **{f"rand{i:03d}": c for i, c in enumerate(ctrls)}}
            run_groups(M, "e16", s, groups_file("e16", s, make), items)


def e25(M, items):
    for s in BOOT4:
        corpus, q, src = s.split("_")

        def make():
            a = np.load(PERSAMPLE / f"{corpus}_{q}_{src}_persample.npy"); n = a.shape[0]
            rng = np.random.RandomState(K.SEED + zlib.crc32(f"{s}|e25".encode()) % 100000); g = {}
            g["full400"] = [(int(l), int(h)) for l, h in flat_topk_head_selection(np.nanmean(a, 0), 100)]
            for b in range(10):
                idx = rng.randint(0, n, n); g[f"boot{b:02d}"] = [(int(l), int(h)) for l, h in flat_topk_head_selection(np.nanmean(a[idx], 0), 100)]
            return g
        run_groups(M, "e25", s, groups_file("e25", s, make), items)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["e18dip", "e18col", "e22", "e25", "e16", "all"]); p.add_argument("--n-items", type=int, default=0)
    a = p.parse_args(); items = V.load_items()
    M = V.K.Model()
    plan = {"e18dip": (e18dip, 199), "e18col": (e18col, 100), "e22": (e22, 100), "e25": (e25, 199), "e16": (e16, 199)}
    for mode in ([m for m in plan if m != "e16"] if a.mode == "all" else [a.mode]):
        fn, n = plan[mode]; fn(M, items[: (a.n_items or n)])
    log("P1_GRID_DONE")
