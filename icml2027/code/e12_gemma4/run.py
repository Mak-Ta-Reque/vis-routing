# e12_gemma4 (2026-12-02): copy of e12_coco_caption with MODEL/K from env (E12_MODEL, E12_K); everything else unchanged.
"""E12 full run (SPEC.md v4, approved by the user 2026-12-01): object captioning on natural COCO photos, Qwen3-VL-8B.

Several workers (packed on one GPU, and on several GPUs) share the work through claim directories; a claim older than STALE
seconds without a result is taken over. Results are written atomically; nothing existing is overwritten.
  phase 1  screen   per photo: for each target t and knockout prompt: full, gray_t; per steering prompt: full, only_a, only_b.
                    The all-gray-canvas captions do not depend on the photo and are made once (gray_image.json).
  phase 2  wait     until every photo is screened (all workers then agree on the kept targets)
  phase 3  heads    per unit = (head group, chunk of CHUNK photos): knockout (hide_t, hide_o) for kept targets and steering
                    (steer_a, steer_b) for kept pairs. Head groups: 12 found groups (k=100) + 10 random groups for 4 settings.
Layout under $E12_ROOT: screen/photo_XXXXX.json, gray_image.json, heads/<group>/chunk_XXX.json, claims/...
Functions for canvas, regions and generation are those checked in test runs 1-4 (testrun.py)."""
import argparse, json, os, shutil, time
from pathlib import Path
import numpy as np
from PIL import Image
import testrun as TR                       # canvas, box_mask, gray_region, region_tokens, gen (checked in the test runs)
from testrun import G, HI, mentions, P_KO, P_ST, MAX_NEW_ST, CANVAS, GRAY, MODEL, K

ROOT = Path(os.environ.get("E12_ROOT", "/mnt/abka03/Projects/vis-head/logs/e12_coco_caption/full"))
ITEMS = TR.DATA / os.environ.get("E12_ITEMS", "items_v4.json")
STALE, CHUNK, R_RAND = 1800, 20, 10
RAND_SETTINGS = ["comics_referring_qspan", "coco_ordinal_out", "comics_ordinal_last", "coco_referring_last"]


def claim(name):
    c = ROOT / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try:
        c.mkdir(parents=True); return True
    except FileExistsError:
        if time.time() - c.stat().st_mtime > STALE:
            shutil.rmtree(c, ignore_errors=True)
            try: c.mkdir(parents=True); return True
            except FileExistsError: return False
        return False


def atomic(f, obj):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(f".tmp{os.getpid()}"); t.write_text(json.dumps(obj)); t.rename(f)


def cap(v):
    return {"text": v["text"], "n_new": v["n_new"], "mentions": sorted(mentions(v["text"]))}


def prep(m, it):
    """canvas, boxes, region tokens of both targets and the image span (checked: same image start for every prompt)."""
    c, boxes = TR.canvas(it); inp = m.inputs(c, P_KO[0]); regs = [TR.region_tokens(m, inp, b) for b in boxes]
    return c, boxes, [r[0] for r in regs], regs[0][1]


# ---------------------------------------------------------------- phase 1
def screen_photo(m, it):
    c, boxes, toks, span = prep(m, it); out = {"id": it["id"], "categories": [t["category"] for t in it["targets"]],
                                               "n_tokens": [len(t) for t in toks], "span": list(span), "ko": [], "steer": []}
    for t in range(2):
        rows = []
        for p in P_KO:
            inp = m.inputs(c, p); assert m.mf.find_image_token_range(m.family, inp, m.processor)[0] == span[0]
            rows.append({"prompt": p, "full": cap(TR.gen(m, inp)), "gray_t": cap(TR.gen(m, m.inputs(TR.gray_region(c, boxes[t]), p)))})
        out["ko"].append(rows)
    for q in P_ST:
        inp = m.inputs(c, q)
        out["steer"].append({"prompt": q, "full": cap(TR.gen(m, inp, max_new=MAX_NEW_ST)),
                             "only_a": cap(TR.gen(m, m.inputs(TR.gray_region(c, boxes[0], keep=True), q), max_new=MAX_NEW_ST)),
                             "only_b": cap(TR.gen(m, m.inputs(TR.gray_region(c, boxes[1], keep=True), q), max_new=MAX_NEW_ST))})
    return out


def gray_image_captions(m):
    g = Image.new("RGB", (CANVAS, CANVAS), GRAY); return {p: cap(TR.gen(m, m.inputs(g, p))) for p in P_KO}


def kept(scr, gray):
    """SPEC 3a/3b and section 6: knockout keeps t if mean_p m_full >= 2/3, m_gray_t <= 1/3, m_gray_image <= 1/3;
    steering keeps the pair if both only-x contrasts are >= 1/3."""
    cats = scr["categories"]; ko = []
    for t in range(2):
        c = cats[t]; mf = np.mean([c in r["full"]["mentions"] for r in scr["ko"][t]]); mg = np.mean([c in r["gray_t"]["mentions"] for r in scr["ko"][t]])
        mi = np.mean([c in gray[p]["mentions"] for p in P_KO]); ko.append(bool(mf >= 2 / 3 and mg <= 1 / 3 and mi <= 1 / 3))
    n = lambda k, c: np.mean([c in r[k]["mentions"] for r in scr["steer"]])
    st = bool(n("only_a", cats[0]) - n("only_b", cats[0]) >= 1 / 3 and n("only_b", cats[1]) - n("only_a", cats[1]) >= 1 / 3)
    return ko, st


# ---------------------------------------------------------------- phase 3
def heads_photo(m, it, scr, ko, st, hbl):
    c, boxes, toks, span = prep(m, it); img = list(range(span[0], span[1])); rec = {"id": it["id"], "ko": [None, None], "steer": None}
    for t in range(2):
        if not ko[t]: continue
        o = 1 - t; rows = []
        for p in P_KO:
            inp = m.inputs(c, p)
            rows.append({"hide_t": cap(TR.gen(m, inp, hbl, sup=toks[t], beta=G.HIDE_BETA)), "hide_o": cap(TR.gen(m, inp, hbl, sup=toks[o], beta=G.HIDE_BETA))})
        rec["ko"][t] = rows
    if st:
        a, b = set(toks[0]), set(toks[1]); rows = []
        for q in P_ST:
            inp = m.inputs(c, q)
            rows.append({"steer_a": cap(TR.gen(m, inp, hbl, sup=[x for x in img if x not in a], boo=toks[0], beta=3.0, max_new=MAX_NEW_ST)),
                         "steer_b": cap(TR.gen(m, inp, hbl, sup=[x for x in img if x not in b], boo=toks[1], beta=3.0, max_new=MAX_NEW_ST))})
        rec["steer"] = rows
    return rec


def groups():
    out = []
    for s in HI.SETTINGS:
        real, rnd = HI.load(MODEL, s, K, R_RAND); out.append((f"{HI.short(s)}__S", real))
        if s in RAND_SETTINGS: out += [(f"{HI.short(s)}__rand{i:02d}", r) for i, r in enumerate(rnd)]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=None); ap.add_argument("--max-groups", type=int, default=None); a = ap.parse_args()   # smoke: --n 2 --max-groups 3
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    items = json.loads(ITEMS.read_text())[:a.n]; m = G.GenericModel(MODEL, device="cuda:0")
    gf = ROOT / "gray_image.json"
    if not gf.exists() and claim("gray_image"): atomic(gf, gray_image_captions(m)); log("gray image captions")
    for it in items:                                                                           # phase 1
        f = ROOT / "screen" / f"photo_{it['id']:05d}.json"
        if f.exists() or not claim(f"screen_{it['id']}"): continue
        atomic(f, screen_photo(m, it)); log(f"screen {it['id']}")
    while True:                                                                                # phase 2
        miss = [it for it in items if not (ROOT / "screen" / f"photo_{it['id']:05d}.json").exists()]
        if not miss and gf.exists(): break
        for it in miss:
            f = ROOT / "screen" / f"photo_{it['id']:05d}.json"
            if not f.exists() and claim(f"screen_{it['id']}"): atomic(f, screen_photo(m, it)); log(f"screen (takeover) {it['id']}")
        if not gf.exists() and claim("gray_image"): atomic(gf, gray_image_captions(m))
        log(f"waiting for {len(miss)} photos to be screened"); time.sleep(60)
    gray = json.loads(gf.read_text()); scr = {it["id"]: json.loads((ROOT / "screen" / f"photo_{it['id']:05d}.json").read_text()) for it in items}
    keep = {i: kept(s, gray) for i, s in scr.items()}
    log(f"kept: knockout {sum(sum(k[0]) for k in keep.values())}/{2 * len(items)} targets, steering {sum(k[1] for k in keep.values())}/{len(items)} pairs")
    chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]; t0 = time.time()
    for name, heads in groups()[:a.max_groups]:                                                # phase 3
        hbl = None
        for ci, ch in enumerate(chunks):
            f = ROOT / "heads" / name / f"chunk_{ci:03d}.json"
            if f.exists() or not claim(f"heads_{name}_{ci}"): continue
            hbl = hbl or m.hbl(heads)
            atomic(f, {"group": name, "items": [heads_photo(m, it, scr[it["id"]], *keep[it["id"]], hbl) for it in ch]}); log(f"heads {name} chunk {ci} ({time.time() - t0:.0f}s)")
    log("E12_DONE")
