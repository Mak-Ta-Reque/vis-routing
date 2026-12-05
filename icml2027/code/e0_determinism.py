"""E0: determinism and throughput of RSC (steer to every cell, beta=3) and RKC (hide cell, -1e4) of the discovered head-set S on the 199 screened items.
Runs the new pipeline (experiments/73_clean_v3/v3_lib.py, unchanged) twice (tags A, B) into icml2027/out/E0 and compares with the stored main-run outputs
(logs/clean_v3/eval600/<setting>/k0100/{steer_beta3,hide}/S). Never writes into the stored results."""
import sys, time, json, argparse
from pathlib import Path
import os
REPO = Path(os.environ.get("VIS_HEAD_REPO", "/mnt/abka03/Projects/vis-head")); sys.path.insert(0, str(REPO / "experiments" / "73_clean_v3")); sys.path.insert(0, str(REPO))
import numpy as np, v3_lib as V
SETTINGS = ["comics_referring_qspan", "coco_referring_qspan", "comics_ordinal_last", "coco_referring_last"]
OUT = REPO / "icml2027" / "out" / "E0"
ap = argparse.ArgumentParser(); ap.add_argument("--tag", choices=["A", "B", "compare"], required=True); ap.add_argument("--n-items", type=int, default=0); a = ap.parse_args()
items = V.load_items(); items = items[:a.n_items] if a.n_items else items
def heads_of(setting): return [tuple(x) for x in V.K.jload(V.EVAL600 / setting / "k0100" / "heads.json")["real"]]
def scores(it, steer_rec, hide_rec):
    cp = V._cers_from(V.cers_mats(it, steer_rec["rotations"], "steer_to_cell"), lambda P: P)
    npr = V._ncs_from(V.ncs_vecs(it, hide_rec["rotations"], "hide_cell"), it["target_cell"], lambda x: x)
    return float(cp), float(npr)
if a.tag in ("A", "B"):
    M = V.K.Model(); t0 = time.time(); n = 0
    for s in SETTINGS:
        heads = heads_of(s); base = OUT / a.tag / s
        for it in items:
            f1 = base / "steer_beta3" / f"item_{it['id']:05d}.json"; f2 = base / "hide" / f"item_{it['id']:05d}.json"
            if not f1.exists(): V.K.jdump(V.eval_steer(M, it, heads, 3.0), f1)
            if not f2.exists(): V.K.jdump(V.eval_hide(M, it, heads), f2); n += 1
        print(f"{time.strftime('%H:%M:%S')} {a.tag} {s} done ({time.time()-t0:.0f}s, {n} items computed)", flush=True)
    json.dump({"tag": a.tag, "seconds": time.time() - t0, "pairs_computed": n}, open(OUT / f"time_{a.tag}.json", "w"))
else:
    rows = []; ref = V.EVAL600
    for s in SETTINGS:
        sc = {}
        for src, d in (("stored", ref / s / "k0100"), ("A", OUT / "A" / s), ("B", OUT / "B" / s)):
            sd = d / "steer_beta3" / ("S" if src == "stored" else ""); hd = d / "hide" / ("S" if src == "stored" else "")
            sc[src] = {}
            for it in items:
                f1 = sd / f"item_{it['id']:05d}.json"; f2 = hd / f"item_{it['id']:05d}.json"
                if f1.exists() and f2.exists():
                    r1, r2 = V.K.jload(f1), V.K.jload(f2); sc[src][it["id"]] = scores(it, r1, r2) + (r1, r2)
        for x, y in (("stored", "A"), ("A", "B"), ("stored", "B")):
            ids = sorted(set(sc[x]) & set(sc[y]))
            if not ids: continue
            dr = np.array([sc[x][i][0] - sc[y][i][0] for i in ids]); dk = np.array([sc[x][i][1] - sc[y][i][1] for i in ids])
            mx = 0.0
            for i in ids:
                for k, ridx in (("steer_to_cell", 2), ("hide_cell", 3)):
                    for ra, rb in zip(sc[x][i][ridx]["rotations"], sc[y][i][ridx]["rotations"]):
                        for oa, ob in zip(ra[k], rb[k]):
                            pa = np.array(oa["p"], dtype=float); pb = np.array(ob["p"], dtype=float); mx = max(mx, float(np.max(np.abs(pa - pb))))
            rows.append(dict(setting=s, a=x, b=y, n_items=len(ids), max_abs_letter_prob_diff=mx,
                             rsc_mean_a=float(np.mean([sc[x][i][0] for i in ids])), rsc_mean_b=float(np.mean([sc[y][i][0] for i in ids])), rsc_max_abs_item_diff=float(np.abs(dr).max()), rsc_mean_abs_item_diff=float(np.abs(dr).mean()),
                             rkc_mean_a=float(np.mean([sc[x][i][1] for i in ids])), rkc_mean_b=float(np.mean([sc[y][i][1] for i in ids])), rkc_max_abs_item_diff=float(np.abs(dk).max()), rkc_mean_abs_item_diff=float(np.abs(dk).mean())))
    import pandas as pd; df = pd.DataFrame(rows); df.to_csv(OUT / "E0_summary.csv", index=False); pd.set_option("display.width", 250); print(df.round(5).to_string())
