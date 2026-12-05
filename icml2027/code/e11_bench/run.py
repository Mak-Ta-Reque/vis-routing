"""E11 worker: leak screen, then steering (RSC, beta=3) and knockout (RKC, -1e4) on the question-answer grids of 8 benchmarks.

Uses gridkit (GenericModel, head-set files, metrics) with a 320 px cell (640 px canvas). Several workers (one per GPU) share the work
through claim directories; a claim older than STALE seconds without a result is taken over (a crashed worker).
  phase 1  screen   every grid of every benchmark: 4 positions x 4 letter rotations x {full, target cell gray, all gray}
  phase 2  wait     until every grid is screened (so all workers agree on the clean items)
  phase 3  bounds   ceilings of the first N_TEST clean items per benchmark
  phase 4  units    (benchmark, setting, set): 4 rotations x (4 steers + 4 hides) per item
Head counts and strength from the ablations (E1 strength sweep, E10 head-count sweep; mean over the 8 question-word/answer groups):
  steering: k=100, beta=3; knockout: k=100, -1e4 (the E10 ablation covers 1-100 heads; both scores peak at 100). The first run used
  knockout k=200 (files S.json); the k=100 knockout is in S_hide100.json and is the one reported.
Layout under $E11_ROOT: screen/<b>/grid_XXXXX.json, bounds/<b>/item_XXXXX.json, eval/<b>/<setting>/<set>.json
Usage: python run.py --model qwen3_vl_instruct [--benches ...] [--n-test 50] [--R 0] [--beta 3]   (R=0: found groups only; user 2026-11-29: random groups are already in the main grid results)
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, time
from pathlib import Path
import numpy as np

GRIDKIT = Path(os.environ.get("GRIDKIT_REPO", "/mnt/abka03/Projects/vis-head-grid")); sys.path.insert(0, str(GRIDKIT))
from gridkit.grids import cells as C                       # noqa: E402
from gridkit.models import generic as G                     # noqa: E402
from gridkit import headsets_io as HI, split as SP          # noqa: E402

CELL, MARGIN = 320, 4
C.CELL, C.MARGIN, C.TILE = CELL, MARGIN, CELL - 2 * MARGIN; G.CELL = CELL      # 640 px canvas (20 x 20 tokens of 32 px, 100 per cell)
DATA = Path(os.environ.get("E11_DATA", "/mnt/abka03/Projects/vis-head/data/e11_bench"))
ROOT = Path(os.environ.get("E11_ROOT", "/mnt/abka03/Projects/vis-head/logs/e11_bench"))
BENCHES = ["imagenet", "vaw", "countbench", "cvbench", "mathvista", "mmstar", "spatial457", "spatialrgpt"]
FULL_MIN, GRAYED_MAX, GRAY_MAX = 0.9, 0.4, 0.4
STALE = 1800


def opts(names):
    return "\n".join(f"{l}) {n}" for l, n in zip(C.LETTERS, names))


def rsc_prompt(options):
    return ("Each option is a question about one part of this image, followed by its answer. Which option is about this image?\n"
            f"{opts(options)}\nAnswer with only the letter.")


def rkc_prompt(cell, question, options):
    return f"Look at the {C.CELL_WORDS[cell]} cell of this image. {question}\n{opts(options)}\nAnswer with only the letter."


def claim(d: Path, name: str) -> bool:
    c = d / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try:
        c.mkdir(); return True
    except FileExistsError:
        if time.time() - c.stat().st_mtime > STALE:
            shutil.rmtree(c, ignore_errors=True)
            try: c.mkdir(); return True
            except FileExistsError: return False
        return False


def atomic(f: Path, obj):
    t = f.with_suffix(f".tmp{os.getpid()}"); t.write_text(json.dumps(obj)); t.rename(f)


def tiles_of(b, g):
    return C.load_tiles(DATA / b, g["tiles"])


# ---------------------------------------------------------------- phase 1: screen
def screen_grid(m, g, tiles):
    tc = g["target_cell"]; others = [k for k in range(4) if k != tc]; rows = []
    for pos in range(4):
        order = others[:]; order.insert(pos, tc); t4 = [tiles[k] for k in order]
        imgs = {"full": C.compose(t4), "target_grayed": C.compose(t4, blank_cell=pos), "gray_image": C.gray_image()}
        for rot in range(4):
            o = C.ncs_options(g["target"], g["absent"], rot); pr = rkc_prompt(pos, g["question"], o); row = {"position": pos, "rotation": rot}
            for cond, img in imgs.items(): row[cond] = m.readout(m.inputs(img, pr))["p"]
            rows.append(row)
    s = {c: float(np.mean([r[c][r["rotation"]] for r in rows])) for c in ("full", "target_grayed", "gray_image")}
    s["pass"] = bool(s["full"] >= FULL_MIN and s["target_grayed"] <= GRAYED_MAX and s["gray_image"] <= GRAY_MAX)
    return {"id": g["id"], "summary": s, "rows": rows}


def run_screen(m, benches, log):
    for b in benches:
        d = ROOT / "screen" / b; d.mkdir(parents=True, exist_ok=True)
        for g in json.loads((DATA / b / "pool.json").read_text()):
            f = d / f"grid_{g['id']:05d}.json"
            if f.exists() or not claim(d, str(g["id"])): continue
            atomic(f, screen_grid(m, g, tiles_of(b, g))); log(f"screen {b} {g['id']}")


def wait_screen(m, benches, log):
    while True:
        missing = 0
        for b in benches:
            n = len(json.loads((DATA / b / "pool.json").read_text())); missing += n - len(list((ROOT / "screen" / b).glob("grid_*.json")))
        if missing <= 0: return
        run_screen(m, benches, log)                                 # take over stale claims, if any
        log(f"waiting for {missing} grids to be screened"); time.sleep(60)


def clean_items(b, n_test):
    pool = {g["id"]: g for g in json.loads((DATA / b / "pool.json").read_text())}; items = []
    for f in sorted((ROOT / "screen" / b).glob("grid_*.json")):
        r = json.loads(f.read_text())
        if r["summary"]["pass"]: items.append({**pool[r["id"]], "dataset": b, "screen": r["summary"]})
    _, test = SP.split_items(items, 0, n_test, salt="e11"); return items, test


# ---------------------------------------------------------------- phase 3/4: bounds and units (same record layout as gridkit.metrics)
def bounds(m, it, tiles):
    rec = {"rotations": []}; t = it["target_cell"]; full = C.compose(tiles)
    for r in range(4):
        co, no = C.cers_options(it["labels"], r), C.ncs_options(it["target"], it["absent"], r); cp, npr = rsc_prompt(co), rkc_prompt(t, it["question"], no)
        rec["rotations"].append({"rotation": r, "cers_options": co, "ncs_options": no,
            "cers_grid": m.readout(m.inputs(full, cp)), "cers_gray": m.readout(m.inputs(C.gray_image(), cp)),
            "cers_only_cell": [m.readout(m.inputs(C.compose(tiles, keep=j), cp)) for j in range(4)],
            "ncs_grid": m.readout(m.inputs(full, npr)), "ncs_gray": m.readout(m.inputs(C.gray_image(), npr)),
            "ncs_cell_grayed": [m.readout(m.inputs(C.compose(tiles, blank_cell=j), npr)) for j in range(4)]})
    return rec


def eval_item(m, it, tiles, heads, beta, heads_hide=None, only_hide=False):
    hbl = m.hbl(heads); hbh = m.hbl(heads_hide) if heads_hide else hbl; t = it["target_cell"]; img = C.compose(tiles); rec = {"beta": beta, "rotations": []}
    for r in range(4):
        co, no = C.cers_options(it["labels"], r), C.ncs_options(it["target"], it["absent"], r)
        inp = m.inputs(img, rsc_prompt(co)); pos, _, _ = m.cell_positions(inp); steer = []
        for j in ([] if only_hide else range(4)):
            steer.append(m.readout(inp, hbl, sup=[x for i in range(4) if i != j for x in pos[i]], boo=pos[j], beta=beta))
        inp = m.inputs(img, rkc_prompt(t, it["question"], no)); pos, _, _ = m.cell_positions(inp)
        hide = [m.readout(inp, hbh, sup=pos[j], beta=G.HIDE_BETA) for j in range(4)]
        rec["rotations"].append({"rotation": r, "cers_options": co, "ncs_options": no, "steer_to_cell": steer, "hide_cell": hide})
    return rec


def run_eval(m, model_key, benches, n_test, R, beta, log, settings=None, k_steer=100, k_hide=200, only_hide=False, tag=""):
    tests = {b: clean_items(b, n_test)[1] for b in benches}
    for b in benches:
        d = ROOT / "bounds" / b; d.mkdir(parents=True, exist_ok=True)
        for it in tests[b]:
            f = d / f"item_{it['id']:05d}.json"
            if f.exists() or not claim(d, str(it["id"])): continue
            atomic(f, bounds(m, it, tiles_of(b, it))); log(f"bounds {b} {it['id']}")
    t0 = time.time()
    for b in benches:
        if not tests[b]: continue
        tl = {it["id"]: tiles_of(b, it) for it in tests[b]}
        for s in (settings or HI.SETTINGS):
            real, rnd = HI.load(model_key, s, k_steer, R); hide, _ = HI.load(model_key, s, k_hide, 0); d = ROOT / "eval" / b / s; d.mkdir(parents=True, exist_ok=True)
            for name, heads in [("S", real)] + [(f"rand{i:03d}", r) for i, r in enumerate(rnd)]:
                f = d / f"{name}{tag}.json"
                if f.exists() or not claim(d, name + tag): continue
                hh = hide if name == "S" else None                   # random groups (if any) use one size for both tests
                rec = {"beta": beta, "k_steer": len(heads), "k_hide": len(hh or heads), "items": {str(it["id"]): eval_item(m, it, tl[it["id"]], heads, beta, hh, only_hide) for it in tests[b]}}
                atomic(f, rec); log(f"eval {b} {HI.short(s)} {name} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="qwen3_vl_instruct"); ap.add_argument("--benches", nargs="*", default=BENCHES)
    ap.add_argument("--n-test", type=int, default=50); ap.add_argument("--R", type=int, default=0); ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--settings", nargs="*", default=None)   # default: all 12 head-finding settings
    ap.add_argument("--k-steer", type=int, default=100); ap.add_argument("--k-hide", type=int, default=100)   # E10 ablation (1-100 heads): both scores peak at k=100
    ap.add_argument("--only-hide", action="store_true"); ap.add_argument("--tag", default="")   # e.g. --only-hide --k-hide 100 --tag _hide100
    ap.add_argument("--phase", default="all", choices=["all", "screen", "eval"]); ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(); log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    m = G.GenericModel(a.model, device=a.device)
    if a.phase in ("all", "screen"): run_screen(m, a.benches, log); wait_screen(m, a.benches, log)
    if a.phase in ("all", "eval"): run_eval(m, a.model, a.benches, a.n_test, a.R, a.beta, log, a.settings, a.k_steer, a.k_hide, a.only_hide, a.tag)
    log("E11_DONE")
