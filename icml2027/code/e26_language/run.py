"""E26 full run (SPEC.md sections 1-4 and 7; approved by the user 2026-12-01). Functions are those checked in testrun.py.
Workers share units through claims (stale after STALE s) and write atomically; nothing existing is overwritten.
Units: base (text + photo, no edit), A (text, edit with no image positions; 12 S groups, first 50+50 questions),
B (photo + 4 edits; 12 S + rand00-09 of 4 settings), C (text, whole-head ablation; 12 S + rand00-19 of 4 settings).
Layout under $E26_ROOT: <cond>/<group>/chunk_XXX.json, base/chunk_XXX.json."""
import argparse, json, os, shutil, time
from pathlib import Path
import importlib.util
_spec = importlib.util.spec_from_file_location("e26_testrun", Path(__file__).with_name("testrun.py"))   # E26 checked functions; loaded
T26 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(T26)                          # under its own name, since E12's
G, HI, MODEL, K, EDITS = T26.G, T26.HI, T26.MODEL, T26.K, T26.EDITS                                  # helper module is also "testrun"

ROOT = Path(os.environ.get("E26_ROOT", "/mnt/abka03/Projects/vis-head/logs/e26_language/full")); STALE, CHUNK = 3600, 100
RAND_SETTINGS = ["comics_referring_qspan", "coco_ordinal_out", "comics_ordinal_last", "coco_referring_last"]; R_C, R_B = 20, 10


def claim(name):
    c = ROOT / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try: c.mkdir(); return True
    except FileExistsError:
        if time.time() - c.stat().st_mtime > STALE:
            shutil.rmtree(c, ignore_errors=True)
            try: c.mkdir(); return True
            except FileExistsError: return False
        return False


def atomic(f, obj):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(f".tmp{os.getpid()}"); t.write_text(json.dumps(obj)); t.rename(f)


def groups():
    out = []
    for s in HI.SETTINGS:
        real, rnd = HI.load(MODEL, s, K, R_C); out.append((f"{HI.short(s)}__S", real, "ABC"))
        if s in RAND_SETTINGS: out += [(f"{HI.short(s)}__rand{i:02d}", r, "BC" if i < R_B else "C") for i, r in enumerate(rnd)]
    return out


def unit_base(m, qs):
    rows = []
    for it in qs:
        ti = T26.text_inputs(m, it["prompt"]); pi, _, _ = T26.photo_inputs(m, it, it["prompt"])
        t, p = T26.run(m, it, ti), T26.run(m, it, pi); rows.append({"id": it["id"], "text": {**t, **T26.score(it, t)}, "photo": {**p, **T26.score(it, p)}})
    return rows


def unit_A(m, qs, hbl, base):
    rows = []
    for it in qs:
        ti = T26.text_inputs(m, it["prompt"]); L = ti["input_ids"].shape[1]; r = {"id": it["id"]}
        for e, (_, beta) in EDITS.items():
            out = T26.run(m, it, ti, lambda: T26.mask_hooks(m, hbl, [], [], beta, L))
            r[e] = {"same_as_base": out == {k: v for k, v in base[it["id"]]["text"].items() if k in out}, **T26.score(it, out)}
        rows.append(r)
    return rows


def unit_B(m, qs, hbl):
    rows = []
    for it in qs:
        pi, region, image = T26.photo_inputs(m, it, it["prompt"]); L = pi["input_ids"].shape[1]; r = {"id": it["id"]}
        for e, (kind, beta) in EDITS.items():
            sup, boo = T26.edit_positions(kind, region, image); out = T26.run(m, it, pi, lambda: T26.mask_hooks(m, hbl, sup, boo, beta, L))
            r[e] = {**out, **T26.score(it, out)}
        rows.append(r)
    return rows


def unit_C(m, qs, hbl):
    rows = []
    for it in qs:
        out = T26.run(m, it, T26.text_inputs(m, it["prompt"]), lambda: T26.ablation_hooks(m, hbl)); rows.append({"id": it["id"], **out, **T26.score(it, out)})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=None, help="smoke: questions per benchmark")
    ap.add_argument("--max-groups", type=int, default=None); a = ap.parse_args(); log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    items = json.loads((T26.D26 / "items.json").read_text())
    if a.n: items = [x for x in items if x["bench"] == "mmlu"][:a.n] + [x for x in items if x["bench"] == "hotpotqa"][:a.n]
    chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
    first = [x for x in items if x["bench"] == "mmlu"][:50] + [x for x in items if x["bench"] == "hotpotqa"][:50]
    m = G.GenericModel(MODEL, device="cuda:0"); t0 = time.time()
    for ci, ch in enumerate(chunks):                                                  # bases (needed by A)
        f = ROOT / "base" / f"chunk_{ci:03d}.json"
        if not f.exists() and claim(f"base_{ci}"): atomic(f, unit_base(m, ch)); log(f"base {ci}")
    G_ = groups()[:a.max_groups]
    for cond in "CBA":
        for name, heads, conds in G_:
            if cond not in conds: continue
            hbl = None
            for ci, ch in enumerate([first] if cond == "A" else chunks):
                f = ROOT / cond / name / f"chunk_{ci:03d}.json"
                if f.exists() or not claim(f"{cond}_{name}_{ci}"): continue
                hbl = hbl or m.hbl(heads)
                if cond == "A":
                    while not all((ROOT / "base" / f"chunk_{k:03d}.json").exists() for k in range(len(chunks))):
                        for k, chk in enumerate(chunks):                                       # take over a base unit of a dead worker
                            fb = ROOT / "base" / f"chunk_{k:03d}.json"
                            if not fb.exists() and claim(f"base_{k}"): atomic(fb, unit_base(m, chk)); log(f"base {k} (takeover)")
                        time.sleep(30)
                    base = {r["id"]: r for k in range(len(chunks)) for r in json.loads((ROOT / "base" / f"chunk_{k:03d}.json").read_text())}
                    rows = unit_A(m, ch, hbl, base)
                else:
                    rows = (unit_B if cond == "B" else unit_C)(m, ch, hbl)
                atomic(f, {"group": name, "cond": cond, "rows": rows}); log(f"{cond} {name} chunk {ci} ({time.time() - t0:.0f}s)")
    log("E26_DONE")
