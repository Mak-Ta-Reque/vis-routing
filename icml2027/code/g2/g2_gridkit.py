"""G2 for gridkit models (Gemma-4-E4B k=29, LLaVA-1.5-7B k=89): the same halves test as g2_qwen.py, plus (LLaVA) a head-count sweep.
Ranking = flat order of the model's own discovery mean (results/<model>/discovery/mean/<setting>.npy), highest first.
  halves : A (odd ranks), B (even ranks), S (top-k), 5 random 50/50 splits P_r/Q_r; gridkit eval_item (steer beta=3 + knockout).
  ksweep : top-k for k in {4, 16, 45, 89} + 5 layer-matched random groups per k (LLaVA only).
Items: gridkit ImageNet screen of the model, test split (Gemma: n_dev=30, first 100; LLaVA: n_dev=0, first 50).
Usage: python g2_gridkit.py --model gemma4_e4b_it|llava_1_5_7b --mode halves|ksweep [--n-items N] [--settings a,b]
"""
import argparse, json, os, time, zlib
from pathlib import Path
import numpy as np

from gridkit import config, screen as S, split as SP, headsets_io as HI, headsets as H
from gridkit.evaluate import item_tiles, eval_item
from gridkit.models.generic import GenericModel

STALE = 7200
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
CFG = {"gemma4_e4b_it": {"k": 29, "n_dev": 30, "n": 100}, "llava_1_5_7b": {"k": 89, "n_dev": 0, "n": 50}}


def claim(root, name):
    c = root / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try: c.mkdir(); return True
    except FileExistsError:
        if (c / "done").exists() or time.time() - c.stat().st_mtime < STALE: return False
        os.utime(c); return True


def dump(obj, f):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp"); t.write_text(json.dumps(obj)); os.replace(t, f)


def ranking(model, s, n_heads):
    sc = np.load(config.RESULTS / model / "discovery" / "mean" / f"{s}.npy")
    flat = np.argsort(-np.nan_to_num(sc, nan=-np.inf).ravel(), kind="stable")
    return [(int(i // sc.shape[1]), int(i % sc.shape[1])) for i in flat]


def make_groups(root, model, s, mode, k, n_layers, n_heads):
    f = root / s / mode / "groups.json"
    if f.exists(): return json.loads(f.read_text())
    r = ranking(model, s, n_heads); g = {}
    if mode == "halves":
        top = r[:k]; g = {"A": top[0::2], "B": top[1::2], "S": top}
        rng = np.random.RandomState(zlib.crc32(f"{model}|{s}|g2".encode()) % 100000)
        for i in range(5):
            p = rng.permutation(k); h = k // 2; g[f"P{i}"] = [top[j] for j in sorted(p[:h])]; g[f"Q{i}"] = [top[j] for j in sorted(p[h:])]
    else:
        for kk in (4, 16, 45, 89):
            top = r[:kk]; g[f"k{kk:03d}_S"] = top
            for i, rr in enumerate(H.layer_matched_random(top, n_layers, n_heads, 5, zlib.crc32(f"{model}|{s}|{kk}|g2".encode()) % 100000)):
                g[f"k{kk:03d}_rand{i}"] = [tuple(map(int, x)) for x in rr]
    dump(g, f); return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--mode", default="halves")
    ap.add_argument("--n-items", type=int, default=0); ap.add_argument("--settings", default=""); a = ap.parse_args()
    c = CFG[a.model]; root = Path(os.environ.get("G2_OUT", "g2_out")) / a.model
    items = S.load_clean(a.model, "imagenet", config.DATA / "imagenet"); _, test = SP.split_items(items, c["n_dev"], 10 ** 6)
    test = test[: a.n_items or c["n"]]; tiles = {it["id"]: item_tiles(it, config.DATA / "imagenet") for it in test}
    m = GenericModel(a.model); log(f"{a.model}: {len(test)} items, {m.n_layers}x{m.n_heads}")
    for s in (a.settings.split(",") if a.settings else HI.SETTINGS):
        for name, heads in make_groups(root, a.model, s, a.mode, c["k"], m.n_layers, m.n_heads).items():
            unit = f"{s}_{a.mode}_{name}_{len(test)}"
            if not claim(root, unit): continue
            heads = [tuple(x) for x in heads]; t0 = time.time()
            for it in test:
                f = root / s / a.mode / name / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(eval_item(m, it, tiles[it["id"]], heads, 3.0), f)
            (root / "claims" / unit / "done").touch(); log(f"{s} {a.mode} {name} ({time.time() - t0:.0f}s)")
    log("G2_GRIDKIT_DONE")
