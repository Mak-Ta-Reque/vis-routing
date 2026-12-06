"""G2 (Qwen3-VL-8B): redundancy between the heads of a group. For each of the 12 settings, the top-100 group S (600-strip discovery,
flat top-100, as in the main table) is split into A = odd ranks and B = even ranks, and into 5 random 50/50 splits (P_r, Q_r). Knockout
(-1e4) and steering (beta=3) of A, B, S, P_r, Q_r on the first N items (v3_lib.eval_hide / eval_steer).
Redundancy index RI = RKC(S) - RKC(A) - RKC(B): > 0 the halves add up to more than their parts (they cover different paths),
< 0 they back each other up (either half alone already blocks most). Collect: collect_g2.py.
Usage: python g2_qwen.py [--n-items 100]. Output: $G2_OUT/qwen/<setting>/<group>/{hide,steer_beta3}/item_XXXXX.json
"""
import argparse, json, os, sys, time, zlib
from pathlib import Path
import numpy as np

sys.path.insert(0, os.environ["V3_CODE"])
import v3_lib as V  # noqa: E402
from vis_head.vir import flat_topk_head_selection  # noqa: E402

OUT = Path(os.environ.get("G2_OUT", "g2_out")) / "qwen"; STALE = 7200
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def claim(name):
    c = OUT / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try: c.mkdir(); return True
    except FileExistsError:
        if (c / "done").exists() or time.time() - c.stat().st_mtime < STALE: return False
        os.utime(c); return True


def dump(obj, f):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp"); t.write_text(json.dumps(obj)); os.replace(t, f)


def groups(s):
    f = OUT / s / "groups.json"
    if f.exists(): return json.loads(f.read_text())
    corpus, q, src = s.split("_"); sc = np.load(V.DISC600 / f"{corpus}_{q}_{src}.npy")
    r = [(int(l), int(h)) for l, h in flat_topk_head_selection(sc, 100)]
    g = {"A": r[0::2], "B": r[1::2], "S": r}
    rng = np.random.RandomState(zlib.crc32(f"{s}|g2".encode()) % 100000)
    for i in range(5):
        p = rng.permutation(100); g[f"P{i}"] = [r[j] for j in sorted(p[:50])]; g[f"Q{i}"] = [r[j] for j in sorted(p[50:])]
    dump(g, f); return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n-items", type=int, default=100); ap.add_argument("--settings", default=""); a = ap.parse_args()
    items = V.load_items()[: a.n_items]; M = V.K.Model()
    for s in (a.settings.split(",") if a.settings else V.SETTINGS):
        for name, heads in groups(s).items():
            unit = f"{s}_{name}_{len(items)}"
            if not claim(unit): continue
            heads = [tuple(x) for x in heads]; t0 = time.time()
            for it in items:
                f = OUT / s / name / "hide" / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(V.eval_hide(M, it, heads), f)
                f = OUT / s / name / "steer_beta3" / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(V.eval_steer(M, it, heads, 3.0), f)
            (OUT / "claims" / unit / "done").touch(); log(f"{s} {name} ({time.time() - t0:.0f}s)")
    log("G2_QWEN_DONE")
