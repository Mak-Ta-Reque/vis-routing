"""P1 grid experiments, part b (icml2027 LIMITATIONS_PLAN, 2026-12-02), Qwen3-VL-8B, v3_lib items / prompts / edits.

  e19   Screen sensitivity: the 49 pool grids that FAIL the leak screen, scored with the 12 groups S (k=100) and 20 layer-matched
        random groups each (eval600 heads.json): knockout + steering beta=3, plus their ceilings (bounds). Bins: near pass
        (full >= 0.9, grayed and gray-image <= 0.55), leak (full >= 0.9, otherwise), weak (full < 0.9). Option set: the one
        (v2/v3) with the smaller max(grayed, gray image).
  e23   Other removals, 4 control settings, S + 20 random groups, first 100 items:
        (rows)  position-limited knockout: -1e4 on hidden cell j only at the question-word rows (all text rows after the image
                except the last) or only at the last row; NCS_loc / RKC as in the main table (all rows = stored eval600 hide).
        (mean)  mean ablation: the heads' outputs (attention output slice before o_proj) at all text positions after the image are
                replaced by their mean over 99 reference grids x 4 rotations (other screened items, NCS prompt, aligned from the end;
                all rotations so that the mean carries no answer letter).
        (resample) resample ablation: the heads' outputs at the text positions are taken from a donor grid that differs only in the
                target-cell photo (photo of another pool item, a class not in the grid or the options); positions align exactly.
        For mean/resample the score is the drop in P(correct) on the located question, averaged over the 4 rotations.
Usage: python p1b_grid.py e19|e23 [--n-items N]. Output: $P1_OUT/<mode>/...
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

V3 = Path(os.environ.get("V3_CODE", Path(__file__).resolve().parents[3] / "experiments" / "73_clean_v3"))
sys.path.insert(0, str(V3))
import v3_lib as V  # noqa: E402
from vis_head.steering import _lm_layers  # noqa: E402

K, CG = V.K, V.CG
OUT = Path(os.environ.get("P1_OUT", V.ROOT / "p1"))
STALE = 7200
CTRL4 = ["comics_referring_qspan", "coco_ordinal_out", "comics_ordinal_last", "coco_referring_last"]
SETTINGS12 = [f"{c}_{q}_{s}" for c in ("comics", "coco") for q in ("ordinal", "referring") for s in ("last", "out", "qspan")]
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


def heads_of(s, R=int(os.environ.get("P1B_R", "20"))):
    h = json.loads((V.EVAL600 / s / "k0100" / "heads.json").read_text())
    return {"S": [tuple(x) for x in h["real"]], **{f"rand{i:03d}": [tuple(x) for x in r] for i, r in enumerate(h["random"][:R])}}


# ------------------------------------------------------------------ E19 --------------------------------------------------------
def failed_items():
    pool = {g["id"]: g for g in json.loads((V.DATA / "pool_v3.json").read_text())}
    s = pd.read_csv(V.DATA / "screen_ncs_summary.csv", header=[0, 1], index_col=[0, 1]); out = []
    ok = lambda r, v: r[(v, "full")] >= 0.9 and r[(v, "target_grayed")] <= 0.4 and r[(v, "gray_image")] <= 0.4
    for (gid, target), row in s.iterrows():
        if ok(row, "v2") or ok(row, "v3"):
            continue
        ver = min(("v2", "v3"), key=lambda v: max(row[(v, "target_grayed")], row[(v, "gray_image")]))
        sc = {k: float(row[(ver, k)]) for k in ("full", "target_grayed", "gray_image")}
        b = "weak" if sc["full"] < 0.9 else ("near" if max(sc["target_grayed"], sc["gray_image"]) <= 0.55 else "leak")
        g = pool[int(gid)]; rd = g["cell_of_letter"][g["distractor_letter"]]
        out.append({"id": int(gid), "paths": g["paths"], "cell_names": g["cell_names"], "target_cell": g["target_cell"], "target": target,
                    "absent": g[f"absent_{ver}"], "option_set": ver, "distractor_cell": rd, "screen": sc, "bin": b})
    return out


def e19(M, n):
    items = failed_items()[: n or None]; base = OUT / "e19"
    dump([{k: it[k] for k in ("id", "option_set", "screen", "bin")} for it in items], base / "items.json")
    if claim(f"e19_bounds_{len(items)}"):
        for it in items:
            f = base / "bounds" / f"item_{it['id']:05d}.json"
            if not f.exists():
                V.ROOT, keep = base, V.ROOT; rec = V.bounds(M, it); V.ROOT = keep        # V.bounds caches under ROOT/bounds
        done(f"e19_bounds_{len(items)}"); log("e19 bounds")
    for s in SETTINGS12:
        for name, heads in heads_of(s).items():
            unit = f"e19_{s}_{name}_{len(items)}"
            if not claim(unit): continue
            for it in items:
                f = base / s / name / "hide" / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(V.eval_hide(M, it, heads), f)
                f = base / s / name / "steer_beta3" / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(V.eval_steer(M, it, heads, 3.0), f)
            done(unit); log(f"e19 {s} {name}")


# ------------------------------------------------------------------ E23 --------------------------------------------------------
def row_hook(M, heads, sup, rows, T):
    bias = torch.zeros((1, M.n_heads, T, T), dtype=torch.float32, device=M.device)
    hh = torch.tensor(heads, dtype=torch.long, device=M.device); rr = torch.tensor(rows, device=M.device); cc = torch.tensor(sup, device=M.device)
    bias[0, hh[:, None, None], rr[None, :, None], cc[None, None, :]] = -V.HIDE_BETA

    def hook(_m, cargs, kwargs):
        mask = kwargs.get("attention_mask")
        if mask is None: return
        nk = dict(kwargs); nk["attention_mask"] = mask + bias[..., : mask.shape[-2], : mask.shape[-1]].to(mask.dtype); return cargs, nk
    return hook


@torch.no_grad()
def p_of(M, inp, opts, target, hooks=None, pre=None):
    hs = CG.register_mask_hooks(M.model, hooks) if hooks else []
    hs += [_lm_layers(M.model)[l].self_attn.o_proj.register_forward_pre_hook(f) for l, f in (pre or {}).items()]
    try:
        out = M.model(**inp, use_cache=False, logits_to_keep=1)
    finally:
        CG.remove_handles(hs)
    lp = torch.softmax(out.logits[0, -1].float()[M.letter_ids], -1)
    return float(lp[opts.index(target)]), float(torch.softmax(out.logits[0, -1].float(), -1)[M.letter_ids].sum())


@torch.no_grad()
def capture(M, inp, layers, t0):
    """o_proj inputs (attention outputs of all heads) at positions >= t0 for the given layers."""
    store, hs = {}, []
    for l in layers:
        hs.append(_lm_layers(M.model)[l].self_attn.o_proj.register_forward_pre_hook(lambda m, a, l=l: store.__setitem__(l, a[0][0, t0:].detach().clone())))
    try:
        M.model(**inp, use_cache=False, logits_to_keep=1)
    finally:
        CG.remove_handles(hs)
    return store


def patch_hooks(M, heads, repl, t0):
    """repl[l]: (n_text, H*D) replacement aligned to the END of the text span; only the head slices of `heads` are replaced."""
    D = M.model.config.text_config.head_dim if hasattr(M.model.config, "text_config") else M.model.config.head_dim
    by = {}
    for l, h in heads: by.setdefault(l, []).append(h)
    hooks = {}
    for l, hs in by.items():
        def f(m, a, l=l, hs=hs):
            x = a[0].clone(); n = min(x.shape[1] - t0, repl[l].shape[0])
            for h in hs:
                x[0, x.shape[1] - n:, h * D:(h + 1) * D] = repl[l][repl[l].shape[0] - n:, h * D:(h + 1) * D].to(x.dtype)
            return (x,) + tuple(a[1:])
        hooks[l] = f
    return hooks


def mean_reference(M, items):
    f = OUT / "e23" / "mean_ref.pt"
    if f.exists(): return torch.load(f)
    refs = [it for it in V.load_items() if it["id"] not in {x["id"] for x in items}][:100]   # the 99 screened items after the first 100
    L = len(_lm_layers(M.model)); sums, cnts = {}, torch.zeros(120)
    for it, r in [(it, r) for it in refs for r in range(4)]:      # all 4 rotations: the correct letter is A..D equally often
        inp = M.inputs(V.grid(it), V.ncs_prompt(it, V.ncs_options(it, r))); _, s0, s1 = M.cell_positions(inp)
        st = capture(M, inp, range(L), s1)
        for l, x in st.items():
            x = x.float().cpu(); n = x.shape[0]; assert n <= 120, n
            if l not in sums: sums[l] = torch.zeros(120, x.shape[1])
            sums[l][120 - n:] += x
            if l == 0: cnts[120 - n:] += 1
    mean = {l: sums[l] / cnts.clamp(min=1)[:, None] for l in sums}
    trim = int((cnts > 0).sum()); mean = {l: v[120 - trim:] for l, v in mean.items()}
    f.parent.mkdir(parents=True, exist_ok=True); torch.save(mean, f); return mean


def donor_grid(it, pool_items):
    bad = set(it["cell_names"]) | set(it["absent"])
    d = next(x for x in pool_items if x["id"] != it["id"] and x["cell_names"][x["target_cell"]] not in bad)
    paths = list(it["paths"]); paths[it["target_cell"]] = d["paths"][d["target_cell"]]
    return CG.compose([V.IMROOT / p for p in paths]), d["id"]


def e23(M, n):
    items = V.load_items()[: n or 100]; base = OUT / "e23"; allp = V.load_items()
    if claim(f"e23_meanref_{len(items)}"):
        mean_reference(M, items); done(f"e23_meanref_{len(items)}")
    while not (base / "mean_ref.pt").exists(): time.sleep(30)
    mean = torch.load(base / "mean_ref.pt")
    for s in CTRL4:
        for name, heads in heads_of(s).items():
            unit = f"e23_{s}_{name}_{len(items)}"
            if not claim(unit): continue
            hbl = M.hbl(heads); t0 = time.time()
            for it in items:
                f = base / s / name / f"item_{it['id']:05d}.json"
                if f.exists(): continue
                img = V.grid(it); dimg, did = donor_grid(it, allp); rec = {"donor": did, "rotations": []}
                for r in range(4):
                    no = V.ncs_options(it, r); inp = M.inputs(img, V.ncs_prompt(it, no)); cells, s0, s1 = M.cell_positions(inp)
                    T = int(inp["input_ids"].shape[1]); qrows = list(range(s1, T - 1)); last = [T - 1]
                    row = {"rotation": r, "ncs_options": no, "hide_cell_qrows": [], "hide_cell_last": []}
                    for j in range(4):
                        for key, rows in (("hide_cell_qrows", qrows), ("hide_cell_last", last)):
                            p, mass = p_of(M, inp, no, it["target"], hooks={l: row_hook(M, h, cells[j], rows, T) for l, h in hbl.items()})
                            ps = [0.0] * 4; ps[no.index(it["target"])] = p
                            row[key].append({"p": ps, "letter_mass": mass})
                    row["clean"] = p_of(M, inp, no, it["target"])[0]
                    row["mean"] = p_of(M, inp, no, it["target"], pre=patch_hooks(M, heads, mean, s1))[0]
                    dinp = M.inputs(dimg, V.ncs_prompt(it, no)); assert dinp["input_ids"].shape == inp["input_ids"].shape
                    dst = capture(M, dinp, sorted({l for l, _ in heads}), s1)
                    row["resample"] = p_of(M, inp, no, it["target"], pre=patch_hooks(M, heads, dst, s1))[0]
                    rec["rotations"].append(row)
                dump(rec, f)
            done(unit); log(f"e23 {s} {name} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["e19", "e23"]); p.add_argument("--n-items", type=int, default=0)
    a = p.parse_args(); M = V.K.Model()
    {"e19": e19, "e23": e23}[a.mode](M, a.n_items); log("P1B_DONE")
