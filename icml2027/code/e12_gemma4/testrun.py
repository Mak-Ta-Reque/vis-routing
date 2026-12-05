"""E12 test run (SPEC.md section 4): checks T1-T7 on the first N photos before any full run. Writes $E12_OUT/testrun.json and
overlay PNGs. Numbers from this run are checks only and are not reported as results.
Usage: python testrun.py [--n 10]"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw

GRIDKIT = Path(os.environ.get("GRIDKIT_REPO", "/mnt/abka03/Projects/vis-head-grid")); sys.path.insert(0, str(GRIDKIT))
from gridkit.models import generic as G                       # noqa: E402
from gridkit import headsets_io as HI                          # noqa: E402
from synonyms import mentions                                  # noqa: E402

DATA = Path(os.environ.get("E12_DATA", "/mnt/abka03/Projects/vis-head/data/e12_coco_caption"))
IMG = Path(os.environ.get("E12_IMAGES", "/mnt/abka03/raw_data_download/coco_cc0/val2017"))
OUT = Path(os.environ.get("E12_OUT", "/mnt/abka03/Projects/vis-head/logs/e12_coco_caption/testrun")); OUT.mkdir(parents=True, exist_ok=True)
CANVAS, GRAY, MAX_NEW, MIN_TOK = 640, (128, 128, 128), 40, 4
P_KO = ["Describe this image in one sentence.", "Write a short caption for this photo.", "What is in this picture? Answer in one sentence."]
P_ST = ["What is the main object in this image? Answer with one to three words.", "Name the most important thing in this picture. Answer with one to three words.",
        "What does this photo mainly show? Answer with one to three words."]                          # v2: v1 prompts 2-3 gave long explanations
MAX_NEW_ST = 12
MODEL = os.environ.get("E12_MODEL", "qwen3_vl_instruct"); K = int(os.environ.get("E12_K", "100"))   # e12_gemma4 copy: model from env


# ------------------------------------------------------------------ canvas and regions (SPEC section 2)
def canvas(it):
    im = Image.open(IMG / Path(it["file"]).name).convert("RGB"); s = CANVAS / max(im.size)
    w, h = round(im.size[0] * s), round(im.size[1] * s); ox, oy = (CANVAS - w) // 2, (CANVAS - h) // 2
    c = Image.new("RGB", (CANVAS, CANVAS), GRAY); c.paste(im.resize((w, h), Image.BICUBIC), (ox, oy))
    tr = lambda b: [b[0] * s + ox, b[1] * s + oy, b[2] * s, b[3] * s]
    return c, [[tr(b) for b in t["boxes_xywh"]] for t in it["targets"]]


def box_mask(boxes):
    m = np.zeros((CANVAS, CANVAS), bool)
    for x, y, w, h in boxes: m[int(round(y)):int(round(y + h)), int(round(x)):int(round(x + w))] = True
    return m


def gray_region(c, boxes, keep=False):
    """keep=False: gray the boxes; keep=True: gray everything outside the boxes."""
    a = np.array(c); m = box_mask(boxes); a[(~m) if keep else m] = GRAY; return Image.fromarray(a)


def region_tokens(m, inputs, boxes):
    s0, s1 = m.mf.find_image_token_range(m.family, inputs, m.processor); n = s1 - s0; side = int(round(n ** 0.5)); assert side * side == n, n
    ids = m.mf.region_ids_for_square_grid(m.family, m.model, CANVAS, side, side, inputs=inputs, processor=m.processor)
    blk = CANVAS // side; mk = box_mask(boxes); cov = mk.reshape(side, blk, side, blk).mean((1, 3)).ravel()
    return [s0 + i for i in range(n) if cov[ids[i]] >= 0.5], (s0, s1, side), mk.mean()


# ------------------------------------------------------------------ generation with the attention edit, with a counter (T2)
class Counter: calls = 0; with_mask = 0


def make_hook(m, heads, sup, boo, length, beta):
    bias = torch.zeros((1, m.n_heads, 1, length), dtype=torch.float32, device=m.device); hh = torch.tensor(heads, dtype=torch.long, device=m.device)
    if sup: bias[0, hh[:, None], 0, torch.tensor(sup, device=m.device)[None, :]] = -beta
    if boo: bias[0, hh[:, None], 0, torch.tensor(boo, device=m.device)[None, :]] = beta

    def hook(_m, cargs, kwargs):
        Counter.calls += 1; mask = kwargs.get("attention_mask")
        if mask is None: return
        Counter.with_mask += 1; kv = int(mask.shape[-1]); b = bias.to(mask.dtype)
        b = b[..., :kv] if kv <= length else torch.cat([b, torch.zeros((1, m.n_heads, 1, kv - length), dtype=b.dtype, device=m.device)], -1)
        nk = dict(kwargs); nk["attention_mask"] = mask + b; return cargs, nk
    return hook


@torch.no_grad()
def gen(m, inputs, hbl=None, sup=(), boo=(), beta=3.0, max_new=MAX_NEW):
    from vis_head.steering import register_mask_hooks, remove_handles
    Counter.calls = Counter.with_mask = 0; handles = []
    if hbl:
        length = max(list(sup) + list(boo)) + 1
        handles = register_mask_hooks(m.model, {l: make_hook(m, h, list(sup), list(boo), length, float(beta)) for l, h in hbl.items()})
    try:
        out = m.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    finally:
        remove_handles(handles)
    new = out[0, inputs["input_ids"].shape[1]:]; text = m.processor.tokenizer.decode(new, skip_special_tokens=True).strip()
    return {"text": text, "n_new": int(len(new)), "hook_calls": Counter.calls, "hook_with_mask": Counter.with_mask, "n_layers_hooked": len(hbl or {})}


def degenerate(t):
    w = t.split(); return len(w) == 0 or (len(w) >= 6 and len(set(w)) <= 2)


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=10); ap.add_argument("--start", type=int, default=0); a = ap.parse_args()
    items = json.loads((DATA / os.environ.get("E12_ITEMS", "items.json")).read_text())[a.start:a.start + a.n]
    m = G.GenericModel(MODEL, device="cuda:0")
    groups = {}
    for s in ("comics_referring_qspan", "coco_ordinal_last"):
        real, rnd = HI.load(MODEL, s, K, 1); groups[HI.short(s) + "/S"] = m.hbl(real)
        if s == "comics_referring_qspan": groups[HI.short(s) + "/rand0"] = m.hbl(rnd[0])
    all_heads = m.hbl([(l, h) for l in range(m.n_layers) for h in range(m.n_heads)])
    rec = {"photos": [], "checks": {}}; t_all = time.time()
    for it in items:
        t0 = time.time(); c, boxes = canvas(it); ph = {"id": it["id"], "image_id": it["image_id"], "targets": [], "steer": {}}
        cats = [t["category"] for t in it["targets"]]
        inp0 = m.inputs(c, P_KO[0]); regs = [region_tokens(m, inp0, b) for b in boxes]
        # T1 overlay
        if it["id"] < 5:
            ov = c.copy(); d = ImageDraw.Draw(ov, "RGBA"); side = regs[0][1][2]; blk = CANVAS // side
            for col, (toks, (s0, _, _), _) in zip([(255, 0, 0, 90), (0, 0, 255, 90)], regs):
                for p in toks: i = p - s0; d.rectangle([(i % side) * blk, (i // side) * blk, (i % side + 1) * blk - 1, (i // side + 1) * blk - 1], fill=col)
            for col, bb in zip(["red", "blue"], boxes):
                for x, y, w, h in bb: d.rectangle([x, y, x + w, y + h], outline=col, width=2)
            ov.save(OUT / f"overlay_{it['id']:03d}.png")
        for ti in range(2):
            t, o = ti, 1 - ti; toks_t, span, frac = regs[t]; toks_o = regs[o][0]
            T = {"category": cats[t], "n_tokens": len(toks_t), "token_frac": len(toks_t) / span[2] ** 2, "area_frac_canvas": float(frac),
                 "n_image_tokens": span[1] - span[0], "prompts": []}
            for p in P_KO:
                inp = m.inputs(c, p); r = {"prompt": p}; assert m.mf.find_image_token_range(m.family, inp, m.processor)[0] == span[0], "image start differs between prompts"
                r["full"] = gen(m, inp); r["full_repeat"] = gen(m, inp)                                               # T3
                r["gray_t"] = gen(m, m.inputs(gray_region(c, boxes[t]), p))
                r["gray_image"] = gen(m, m.inputs(Image.new("RGB", (CANVAS, CANVAS), GRAY), p))                       # v2: text-prior screen as on the grid
                if ti == 0 and p == P_KO[0]: r["hide_all_image_all_heads"] = gen(m, inp, all_heads, sup=list(range(span[0], span[1])), beta=G.HIDE_BETA)  # T2 extra
                for g, hbl in groups.items():
                    r[f"hide_t|{g}"] = gen(m, inp, hbl, sup=toks_t, beta=G.HIDE_BETA); r[f"hide_o|{g}"] = gen(m, inp, hbl, sup=toks_o, beta=G.HIDE_BETA)
                for k, v in list(r.items()):
                    if isinstance(v, dict): v["mentions"] = sorted(mentions(v["text"])); v["m_t"] = int(cats[t] in v["mentions"])
                T["prompts"].append(r)
            ph["targets"].append(T)
        # steering (3b): a = target 0, b = target 1
        a_t, b_t = regs[0][0], regs[1][0]; s0, s1 = regs[0][1][0], regs[0][1][1]; img = list(range(s0, s1))
        for q in P_ST:
            inp = m.inputs(c, q); assert m.mf.find_image_token_range(m.family, inp, m.processor)[0] == s0, "image start differs between prompts"
            r = {"prompt": q, "only_a": gen(m, m.inputs(gray_region(c, boxes[0], keep=True), q), max_new=MAX_NEW_ST),
                                       "only_b": gen(m, m.inputs(gray_region(c, boxes[1], keep=True), q), max_new=MAX_NEW_ST), "full": gen(m, inp, max_new=MAX_NEW_ST)}
            for g, hbl in groups.items():
                r[f"steer_a|{g}"] = gen(m, inp, hbl, sup=[x for x in img if x not in set(a_t)], boo=a_t, beta=3.0, max_new=MAX_NEW_ST)
                r[f"steer_b|{g}"] = gen(m, inp, hbl, sup=[x for x in img if x not in set(b_t)], boo=b_t, beta=3.0, max_new=MAX_NEW_ST)
            for k, v in list(r.items()):
                if isinstance(v, dict): v["mentions"] = sorted(mentions(v["text"])); v["n_a"] = int(cats[0] in v["mentions"]); v["n_b"] = int(cats[1] in v["mentions"])
            ph["steer"].setdefault("prompts", []).append(r)
        ph["seconds"] = time.time() - t0; rec["photos"].append(ph); print(f"photo {it['id']} {cats} {ph['seconds']:.0f}s", flush=True)
        (OUT / "testrun.json").write_text(json.dumps(rec, indent=1))

    # ------------------------------------------------------------------ checks
    P = rec["photos"]; Ts = [T for ph in P for T in ph["targets"]]; chk = {}
    chk["T1_image_tokens"] = sorted({T["n_image_tokens"] for T in Ts})
    chk["T1_max_abs_tokenfrac_minus_area"] = max(abs(T["token_frac"] - T["area_frac_canvas"]) for T in Ts)
    chk["T1_targets_below_min_tokens"] = sum(T["n_tokens"] < MIN_TOK for T in Ts)
    gens = [v for T in Ts for r in T["prompts"] for k, v in r.items() if isinstance(v, dict) and v["n_layers_hooked"]]
    gens += [v for ph in P for r in ph["steer"]["prompts"] for k, v in r.items() if isinstance(v, dict) and v["n_layers_hooked"]]
    chk["T2_edited_generations"] = len(gens); chk["T2_calls_without_mask"] = sum(v["hook_calls"] - v["hook_with_mask"] for v in gens)
    chk["T2_calls_per_layer_vs_new_tokens"] = sorted({(v["hook_calls"] // v["n_layers_hooked"]) - v["n_new"] for v in gens})
    ha = [r["hide_all_image_all_heads"] for T in Ts for r in T["prompts"] if "hide_all_image_all_heads" in r]
    chk["T2_hide_all_image_distinct_captions"] = len({v["text"] for v in ha})                    # v2 rule: 1 = caption does not depend on the photo
    chk["T3_repeat_differs"] = sum(r["full"]["text"] != r["full_repeat"]["text"] for T in Ts for r in T["prompts"])
    mf = lambda T, k: np.mean([r[k]["m_t"] for r in T["prompts"]])
    keep = [T for T in Ts if mf(T, "full") >= 2 / 3 and mf(T, "gray_t") <= 1 / 3 and mf(T, "gray_image") <= 1 / 3]; chk["T4_knockout_screen_kept"] = f"{len(keep)}/{len(Ts)}"
    nk = 0
    for ph in P:
        R = ph["steer"]["prompts"]; na = lambda k, x: np.mean([r[k][x] for r in R])
        if na("only_a", "n_a") - na("only_b", "n_a") >= 1 / 3 and na("only_b", "n_b") - na("only_a", "n_b") >= 1 / 3: nk += 1
    chk["T4_steering_screen_kept_pairs"] = f"{nk}/{len(P)}"
    chk["T6_seconds_per_photo_mean"] = float(np.mean([ph["seconds"] for ph in P])); chk["T6_total_seconds"] = time.time() - t_all
    allg = [v for T in Ts for r in T["prompts"] for k, v in r.items() if isinstance(v, dict)] + [v for ph in P for r in ph["steer"]["prompts"] for k, v in r.items() if isinstance(v, dict)]
    chk["T7_degenerate_captions"] = sum(degenerate(v["text"]) for v in allg); chk["T7_n_captions"] = len(allg)
    for g in groups:
        if keep:
            chk[f"T7_RKC_cap|{g}"] = float(np.mean([(mf(T, f"hide_o|{g}") - mf(T, f"hide_t|{g}")) / (mf(T, "full") - mf(T, "gray_t")) for T in keep]))
    rec["checks"] = chk; (OUT / "testrun.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(chk, indent=1))
    with open(OUT / "captions.txt", "w") as f:                                                            # T5: every caption for reading
        for ph in P:
            for T in ph["targets"]:
                for r in T["prompts"]:
                    for k, v in r.items():
                        if isinstance(v, dict): f.write(f"[{ph['id']} {T['category']}] {k}: {' '.join(v['text'].split())}  ->  {v['mentions']}\n")
            for r in ph["steer"]["prompts"]:
                for k, v in r.items():
                    if isinstance(v, dict): f.write(f"[{ph['id']} steer] {k}: {' '.join(v['text'].split())}  ->  {v['mentions']}\n")
