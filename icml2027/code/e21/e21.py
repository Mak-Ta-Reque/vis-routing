"""E21 (icml2027 LIMITATIONS_PLAN L4c, user 2026-12-02 "do all"): R = 500 layer-matched random groups for the KNOCKOUT test of the
main table (two-sided Holm over the 12 settings needs R >= 479). The main table has random groups 0-249 (eval600/<s>/k0100/
heads_r250.json, readouts on the local machine); this run adds groups 250-499 on all 199 items, knockout only (v3_lib.eval_hide).
Groups 250-499: K.head_sets(score, 100, 500, ...) with the main table's seed rule; groups 0-249 of that draw must equal heads_r250
(checked and written to heads_r500.json; if they differ the run stops). Output: $E21_OUT/<setting>/hide/randNNN/item_XXXXX.json.
Units: (setting, block of 10 groups), claims (stale 3 h). Usage: python e21.py [--n-items N] [--max-block B]
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.environ["V3_CODE"])
import v3_lib as V  # noqa: E402

K = V.K; OUT = Path(os.environ.get("E21_OUT", "e21_out")); STALE = 10800; BLOCK = 10
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def claim(name):
    c = OUT / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try: c.mkdir(); return True
    except FileExistsError:
        if (c / "done").exists() or time.time() - c.stat().st_mtime < STALE: return False
        os.utime(c); return True


def heads500(M, s):
    f = OUT / s / "heads_r500.json"
    if f.exists(): return json.loads(f.read_text())
    corpus, q, src = s.split("_"); sc = np.load(V.DISC600 / f"{corpus}_{q}_{src}.npy")
    real, rnd = K.head_sets(sc, 100, 500, M.n_layers, M.n_heads, s)
    old = json.loads((V.EVAL600 / s / "k0100" / "heads_r250.json").read_text())
    same_real = sorted(map(tuple, old["real"])) == sorted(map(tuple, real))
    same_rand = all(sorted(map(tuple, a)) == sorted(map(tuple, b)) for a, b in zip(old["random"][:250], rnd[:250]))
    if not (same_real and same_rand):
        raise SystemExit(f"{s}: draw of 500 does not reproduce heads_r250 (real {same_real}, random {same_rand}); stop")
    d = {"real": real, "random": rnd, "checked_first_250_equal_heads_r250": True}
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp"); t.write_text(json.dumps(d)); os.replace(t, f); return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--n-items", type=int, default=0); p.add_argument("--max-block", type=int, default=0); a = p.parse_args()
    items = V.load_items(); items = items[: a.n_items] if a.n_items else items
    M = V.K.Model(); t0 = time.time()
    units = [(s, lo) for lo in range(250, 500, BLOCK) for s in V.SETTINGS][: a.max_block or None]
    for s, lo in units:
        unit = f"{s}_{lo:03d}_{len(items)}"
        if not claim(unit): continue
        h = heads500(M, s)
        for i in range(lo, lo + BLOCK):
            heads = [tuple(x) for x in h["random"][i]]
            for it in items:
                f = OUT / s / "hide" / f"rand{i:03d}" / f"item_{it['id']:05d}.json"
                if not f.exists():
                    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(V.eval_hide(M, it, heads))); os.replace(tmp, f)
        (OUT / "claims" / unit / "done").touch(); log(f"{s} rand{lo:03d}-{lo + BLOCK - 1:03d} ({time.time() - t0:.0f}s)")
    log("E21_DONE")
