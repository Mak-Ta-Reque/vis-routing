"""E26 test run (SPEC.md section 5): checks L1-L6 before any full run. Checks only; nothing here is a result.
Reuses the E12 functions checked in its test runs (canvas, region tokens, generation with an edit counter)."""
import json, os, re, string, sys, time
from collections import Counter
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, os.environ.get("E12_CODE", "/mnt/abka03/Projects/vis-head/icml2027/code/e12_coco_caption"))
import testrun as TR                                           # noqa: E402  (E12)
from testrun import G, HI, MODEL, K                            # noqa: E402

D26 = Path(os.environ.get("E26_DATA", "/mnt/abka03/Projects/vis-head/data/e26_language"))
PHOTOS = json.loads((TR.DATA / "items_v4.json").read_text())
OUT = Path(os.environ.get("E26_OUT", "/mnt/abka03/Projects/vis-head/logs/e26_language/testrun")); OUT.mkdir(parents=True, exist_ok=True)
MAX_NEW_QA = 24
EDITS = {"knockout": ("hide", G.HIDE_BETA), "steer_b3": ("steer", 3.0), "steer_b1e4": ("steer", 1e4), "turn_down_b1e4": ("down", 1e4)}


# ------------------------------------------------------------------ scoring (SQuAD / HotpotQA normalization)
def norm(s):
    s = s.lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())


def em(p, g): return float(norm(p) == norm(g))


def f1(p, g):
    pt, gt = norm(p).split(), norm(g).split()
    if norm(p) in ("yes", "no", "noanswer") or norm(g) in ("yes", "no", "noanswer"):
        if norm(p) != norm(g): return 0.0
    c = sum((Counter(pt) & Counter(gt)).values())
    if c == 0: return 0.0
    pr, rc = c / len(pt), c / len(gt); return 2 * pr * rc / (pr + rc)


# ------------------------------------------------------------------ inputs
def text_inputs(m, prompt):
    msg = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    return m.processor.apply_chat_template([msg], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(m.device)


def photo_inputs(m, it, prompt):
    ph = PHOTOS[it["photo_id"]]; c, boxes = TR.canvas(ph); inp = m.inputs(c, prompt)
    toks, (s0, s1, side), _ = TR.region_tokens(m, inp, boxes[0]); return inp, toks, list(range(s0, s1))


def edit_positions(kind, region, image):
    other = [x for x in image if x not in set(region)]
    if kind == "hide": return region, []
    if kind == "steer": return other, region
    return other, []                                   # "down": turn down the other image tokens only


# ------------------------------------------------------------------ hooks
class Ctr: mask_calls = 0; mask_with = 0; abl_calls = 0


def mask_hooks(m, hbl, sup, boo, beta, length):
    """Attention-bias hooks (as E12 TR.make_hook) with a counter; an empty sup/boo gives an all-zero bias (condition A)."""
    from vis_head.steering import register_mask_hooks

    def make(heads):
        bias = torch.zeros((1, m.n_heads, 1, length), dtype=torch.float32, device=m.device); hh = torch.tensor(heads, dtype=torch.long, device=m.device)
        if sup: bias[0, hh[:, None], 0, torch.tensor(sup, device=m.device)[None, :]] = -beta
        if boo: bias[0, hh[:, None], 0, torch.tensor(boo, device=m.device)[None, :]] = beta

        def hook(_m, cargs, kwargs):
            Ctr.mask_calls += 1; mask = kwargs.get("attention_mask")
            if mask is None: return
            Ctr.mask_with += 1; kv = int(mask.shape[-1]); b = bias.to(mask.dtype)
            b = b[..., :kv] if kv <= length else torch.cat([b, torch.zeros((1, m.n_heads, 1, kv - length), dtype=b.dtype, device=m.device)], -1)
            nk = dict(kwargs); nk["attention_mask"] = mask + b; return cargs, nk
        return hook
    return register_mask_hooks(m.model, {l: make(h) for l, h in hbl.items()})


def ablation_hooks(m, hbl):
    """Zero the heads' slices of the attention output before o_proj, at every position (SPEC 3C)."""
    from vis_head.modeling import language_model_layers
    layers = language_model_layers(m.model); handles = []
    for l, heads in hbl.items():
        o = layers[l].self_attn.o_proj; hd = o.in_features // m.n_heads; assert hd * m.n_heads == o.in_features
        idx = torch.cat([torch.arange(h * hd, (h + 1) * hd) for h in heads]).to(m.device) if heads else None

        def hook(_mod, args, kwargs, idx=idx):
            Ctr.abl_calls += 1
            if idx is None: return
            x = (args[0] if args else kwargs["input"]).clone(); x[..., idx] = 0
            return ((x,) + tuple(args[1:]), kwargs) if args else (args, {**kwargs, "input": x})
        handles.append(o.register_forward_pre_hook(hook, with_kwargs=True))
    return handles


@torch.no_grad()
def run(m, it, inp, handles_fn=None):
    """MMLU: letter probabilities from one forward pass; HotpotQA: greedy answer. handles_fn registers hooks and returns handles."""
    from vis_head.steering import remove_handles
    hs = handles_fn() if handles_fn else []
    try:
        if it["bench"] == "mmlu":
            out = m.model(**inp, use_cache=False, logits_to_keep=1); lg = out.logits[0, -1].float()
            p = torch.softmax(lg[m.letter_ids], -1).cpu().numpy(); return {"p": [float(v) for v in p], "pred": int(p.argmax()), "top_token": m.processor.tokenizer.decode([int(lg.argmax())])}
        o = m.model.generate(**inp, max_new_tokens=MAX_NEW_QA, do_sample=False); new = o[0, inp["input_ids"].shape[1]:]
        return {"text": m.processor.tokenizer.decode(new, skip_special_tokens=True).strip(), "n_new": int(len(new))}
    finally:
        remove_handles(hs)


def score(it, r):
    if it["bench"] == "mmlu": return {"acc": float(r["pred"] == it["gold"]), "p_gold": r["p"][it["gold"]]}
    return {"em": em(r["text"], it["gold"]), "f1": f1(r["text"], it["gold"])}


if __name__ == "__main__":
    t_all = time.time(); items = json.loads((D26 / "items.json").read_text())
    test = [x for x in items if x["bench"] == "mmlu"][:30] + [x for x in items if x["bench"] == "hotpotqa"][:20]
    m = G.GenericModel(MODEL, device="cuda:0"); grp = {}
    real, rnd = HI.load(MODEL, "comics_referring_qspan", K, 1); grp["cm-ref-qsp/S"] = m.hbl(real); grp["cm-ref-qsp/rand0"] = m.hbl(rnd[0])
    grp["cm-ord-last/S"] = m.hbl(HI.load(MODEL, "comics_ordinal_last", K, 0)[0])
    chk = {"L4_em_self": all(em(x["gold"], x["gold"]) == 1 for x in test if x["bench"] == "hotpotqa"),
           "L4_f1_self": all(f1(x["gold"], x["gold"]) == 1 for x in test if x["bench"] == "hotpotqa"),
           "L4_norm_tests": [norm("The Eiffel Tower!") == "eiffel tower", em("an apple", "Apple") == 1.0, round(f1("New York City", "New York"), 3) == 0.8]}
    rows = []; times = Counter()
    # L2b: head slicing per layer
    from vis_head.modeling import language_model_layers
    chk["L2b_o_proj_in_features_ok"] = all(l.self_attn.o_proj.in_features % m.n_heads == 0 for l in language_model_layers(m.model))
    all_heads = m.hbl([(l, h) for l in range(m.n_layers) for h in range(m.n_heads)])
    for it in test:
        r = {"id": it["id"], "bench": it["bench"]}; ti = text_inputs(m, it["prompt"]); L = ti["input_ids"].shape[1]
        t0 = time.time(); r["text_base"] = run(m, it, ti); times["text_base"] += time.time() - t0
        # A: text only, edit code with empty image positions
        r["A"] = {}
        for g, hbl in grp.items():
            for e in EDITS:
                Ctr.mask_calls = Ctr.mask_with = 0
                out = run(m, it, ti, lambda: mask_hooks(m, hbl, [], [], EDITS[e][1], L)); r["A"][f"{g}|{e}"] = {"same": out == r["text_base"], "calls": Ctr.mask_calls, "with_mask": Ctr.mask_with}
        # L2a/L2c: ablation of no heads (identical) and of all heads (must change)
        r["abl_none_same"] = run(m, it, ti, lambda: ablation_hooks(m, {l: [] for l in range(m.n_layers)})) == r["text_base"]
        if it["bench"] == "mmlu": r["abl_all"] = run(m, it, ti, lambda: ablation_hooks(m, all_heads))
        # C: whole-head ablation
        r["C"] = {}
        for g, hbl in grp.items():
            Ctr.abl_calls = 0; t0 = time.time(); out = run(m, it, ti, lambda: ablation_hooks(m, hbl)); times["C"] += time.time() - t0
            r["C"][g] = {**out, **score(it, out), "abl_calls": Ctr.abl_calls, "layers": len(hbl)}
        # B: unrelated photo + edits
        pi, region, image = photo_inputs(m, it, it["prompt"]); Lp = pi["input_ids"].shape[1]
        r["n_image_tokens"], r["n_region_tokens"] = len(image), len(region)
        t0 = time.time(); r["photo_base"] = run(m, it, pi); times["photo_base"] += time.time() - t0; r["B"] = {}
        for g, hbl in grp.items():
            for e, (kind, beta) in EDITS.items():
                sup, boo = edit_positions(kind, region, image); Ctr.mask_calls = Ctr.mask_with = 0; t0 = time.time()
                out = run(m, it, pi, lambda: mask_hooks(m, hbl, sup, boo, beta, Lp)); times["B"] += time.time() - t0
                r["B"][f"{g}|{e}"] = {**out, **score(it, out), "calls": Ctr.mask_calls, "with_mask": Ctr.mask_with}
        r["score_text_base"] = score(it, r["text_base"]); r["score_photo_base"] = score(it, r["photo_base"]); rows.append(r)
        print(it["id"], it["bench"], r["score_text_base"], f"{time.time() - t_all:.0f}s", flush=True)
        (OUT / "testrun.json").write_text(json.dumps({"rows": rows}, indent=1))
    mm = [r for r in rows if r["bench"] == "mmlu"]; hq = [r for r in rows if r["bench"] == "hotpotqa"]
    chk["L1_A_identical"] = f"{sum(v['same'] for r in rows for v in r['A'].values())}/{sum(len(r['A']) for r in rows)}"
    chk["L2a_ablate_none_identical"] = f"{sum(r['abl_none_same'] for r in rows)}/{len(rows)}"
    chk["L2c_ablate_all_changes_answer"] = f"{sum(r['abl_all']['p'] != r['text_base']['p'] for r in mm)}/{len(mm)}"
    chk["L2d_ablation_hook_calls_per_layer_minus_steps"] = sorted({v["abl_calls"] // v["layers"] - (v.get("n_new", 1)) for r in rows for v in r["C"].values()})
    chk["L3_image_tokens"] = sorted({r["n_image_tokens"] for r in rows}); chk["L3_min_region_tokens"] = min(r["n_region_tokens"] for r in rows)
    chk["L3_mask_calls_without_mask"] = sum(v["calls"] - v["with_mask"] for r in rows for v in r["B"].values())
    chk["L4_mmlu_acc_text_base"] = float(np.mean([r["score_text_base"]["acc"] for r in mm]))
    chk["L4_mmlu_acc_photo_base"] = float(np.mean([r["score_photo_base"]["acc"] for r in mm]))
    chk["L4_hotpot_em_f1_text_base"] = [float(np.mean([r["score_text_base"][k] for r in hq])) for k in ("em", "f1")]
    chk["L4_hotpot_em_f1_photo_base"] = [float(np.mean([r["score_photo_base"][k] for r in hq])) for k in ("em", "f1")]
    allans = [r["text_base"]["text"] for r in hq] + [r["photo_base"]["text"] for r in hq] + [v["text"] for r in hq for v in list(r["B"].values()) + list(r["C"].values())]
    chk["L5_answers_le_8_words"] = f"{sum(len(a.split()) <= 8 for a in allans)}/{len(allans)}"
    chk["L6_seconds"] = {k: round(v / len(rows), 2) for k, v in times.items()}; chk["L6_total_s"] = round(time.time() - t_all)
    print(json.dumps(chk, indent=1)); (OUT / "testrun.json").write_text(json.dumps({"rows": rows, "checks": chk}, indent=1))
    with open(OUT / "hotpot_answers.txt", "w") as f:
        for r, it in zip(hq, [x for x in test if x["bench"] == "hotpotqa"]):
            f.write(f"\n[{it['id']}] gold={it['gold']!r}\n  text_base: {r['text_base']['text']!r} {r['score_text_base']}\n  photo_base: {r['photo_base']['text']!r}\n")
            for k, v in list(r["B"].items()) + list(r["C"].items()): f.write(f"  {k}: {v['text']!r} em={v['em']} f1={v['f1']:.2f}\n")
