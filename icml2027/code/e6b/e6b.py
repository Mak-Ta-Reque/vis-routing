"""E6b (user 2026-12-03): head finding and causal tests over ALL 896 heads of Qwen3.5-9B (8 full-attention layers x 16 heads +
24 GatedDeltaNet layers x 32 heads), with a corrected DeltaNet implementation (the user's headfinder library is left unchanged).

Fixes over headfinder/hooks/delta_net.py + adapters/lvlm/qwen_vl.py:
 (1) hooks act on the INSTANCE (each layer's linear_attn.chunk_gated_delta_rule attribute / its in_proj_b module), not on the module
     function torch_chunk_gated_delta_rule, which transformers binds per layer at model init (so a module patch is never called);
 (2) the DeltaNet read share is EXACT: the head output at row t is decomposed into per-token value contributions of the delta rule,
         o_t = sum_s W(t,s) v_s,  W(t,s) = beta_s k_s . x_s,  x_t = q_t,  x_{s-1} = exp(g_s) (x_s - beta_s k_s (k_s . x_s))
     (q, k l2-normalised, q scaled by d^-1/2), checked on every call against the kernel output (relative error ~1e-7 in a CPU test);
     share of a panel = sum_{s in panel} |W| ||v_s|| / sum_s |W| ||v_s||, mean over the reading rows. headfinder's approximate score is computed alongside for comparison;
 (3) edits: full-attention heads = the attention-mask bias of the main study (+beta boost / -beta suppress, knockout -1e4);
     DeltaNet heads = the same number added to the write-gate logit b = in_proj_b(x) of the head at the edited tokens
     (knockout -1e4 -> beta = 0, the token never enters the head's memory; steering +-3 on the logit). Forward hook on in_proj_b,
     so it acts for every kernel (torch / fla, prefill / decode).
Known limit: a causal conv (kernel 4) runs before q/k/v, so a blocked token still reaches the next 3 positions (cell borders).

Modes:  test | disc [--n N] | screen | eval [--n-items N]
Output: $E6B_OUT/{test,disc,screen,bounds,eval}/...  (claims + atomic writes, resumable)
"""
import argparse, json, os, sys, time, zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.environ["V3_CODE"])
import v3_lib as V  # noqa: E402
from vis_head import multi_family as mf  # noqa: E402
from vis_head.steering import _lm_layers, register_mask_hooks, remove_handles  # noqa: E402
from vis_head.vrh import get_query_token_indices  # noqa: E402
from vis_head.vir import ordinal  # noqa: E402

CG = V.CG; K = V.K
OUT = Path(os.environ.get("E6B_OUT", "e6b_out")); STRIPS = Path(os.environ["E6B_STRIPS"]); STALE = 7200
KEY, FAM, N_PANELS = "qwen3_5_9b", "qwen3_5", 6
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def claim(name):
    c = OUT / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try: c.mkdir(); return True
    except FileExistsError:
        if (c / "done").exists() or time.time() - c.stat().st_mtime < STALE: return False
        os.utime(c); return True


def done(name): (OUT / "claims" / name / "done").touch()


def dump(obj, f):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp")
    if isinstance(obj, np.ndarray):
        with open(t, "wb") as fh: np.save(fh, obj)
    else: t.write_text(json.dumps(obj))
    os.replace(t, f)


# ================================================================== model wrapper (grid API of v3_lib) ==========================
class Q35:
    def __init__(self, device="cuda:0"):
        self.device = device
        self.model, self.processor, self.family, _, _ = mf.load_model(KEY, device=device)
        self.layers = _lm_layers(self.model); tc = self.model.config.text_config
        self.kind = ["linear" if t == "linear_attention" else "full" for t in tc.layer_types]
        self.n_heads_of = [tc.linear_num_value_heads if k == "linear" else tc.num_attention_heads for k in self.kind]
        self.n_layers, self.n_heads = len(self.layers), max(self.n_heads_of)
        self.letter_ids = [self.processor.tokenizer.encode(l, add_special_tokens=False)[0] for l in CG.LETTERS]
        self.calls = {"full": 0, "linear": 0}

    def inputs(self, image, prompt):
        return mf.prepare_inputs(self.family, self.processor, image, prompt, self.device, enable_thinking=False)

    def cell_positions(self, inputs):
        s0, s1 = mf.find_image_token_range(self.family, inputs, self.processor)
        region = mf.region_ids_for_square_grid(self.family, self.model, 2 * CG.CELL, 2, 2, inputs=inputs, processor=self.processor)
        return [[s0 + int(i) for i in np.where(region == k)[0]] for k in range(4)], s0, s1

    def hbl(self, heads):
        d = {}
        for l, h in heads: d.setdefault(int(l), []).append(int(h))
        return d

    def _full_hook(self, heads, sup, boo, length, strength):
        n = self.n_heads_of[[i for i, k in enumerate(self.kind) if k == "full"][0]]
        bias = torch.zeros((1, n, 1, length), dtype=torch.float32, device=self.device); hh = torch.tensor(heads, device=self.device)
        if sup: bias[0, hh[:, None], 0, torch.tensor(sup, device=self.device)[None, :]] = -strength
        if boo: bias[0, hh[:, None], 0, torch.tensor(boo, device=self.device)[None, :]] = strength

        def hook(_m, cargs, kwargs):
            mask = kwargs.get("attention_mask")
            if mask is None: return
            self.calls["full"] += 1; kv = int(mask.shape[-1]); b = bias.to(mask.dtype)
            b = b[..., :kv] if kv <= length else torch.cat([b, torch.zeros((1, n, 1, kv - length), dtype=b.dtype, device=self.device)], -1)
            nk = dict(kwargs); nk["attention_mask"] = mask + b; return cargs, nk
        return hook

    def _lin_hook(self, heads, sup, boo, strength):
        hh = torch.tensor(heads, device=self.device)

        def hook(_m, _a, out):
            self.calls["linear"] += 1; out = out.clone(); T = out.shape[1]
            s = [p for p in sup if p < T]; b = [p for p in boo if p < T]
            if s: out[0, torch.tensor(s, device=self.device)[:, None], hh[None, :]] -= strength
            if b: out[0, torch.tensor(b, device=self.device)[:, None], hh[None, :]] += strength
            return out
        return hook

    def edit_handles(self, hbl, sup, boo, strength):
        hs, full = [], {}
        length = max(list(sup) + list(boo)) + 1
        for l, heads in hbl.items():
            if self.kind[l] == "full": full[l] = self._full_hook(heads, list(sup), list(boo), length, strength)
            else: hs.append(self.layers[l].linear_attn.in_proj_b.register_forward_hook(self._lin_hook(heads, list(sup), list(boo), strength)))
        return hs + (register_mask_hooks(self.model, full) if full else [])

    @torch.no_grad()
    def readout(self, inputs, heads_by_layer=None, sup=(), boo=()):
        hs = self.edit_handles(heads_by_layer, sup, boo, float(CG.BETA)) if heads_by_layer else []
        try: out = self.model(**inputs, use_cache=False, logits_to_keep=1)
        finally: remove_handles(hs)
        lg = out.logits[0, -1].float(); full = torch.softmax(lg, -1); top = int(torch.argmax(lg))
        lp = torch.softmax(lg[self.letter_ids], -1).cpu().numpy()
        return {"p": [round(float(v), 6) for v in lp], "letter_mass": round(float(full[self.letter_ids].sum()), 6), "top_token": self.processor.tokenizer.decode([top])}


# ================================================================== exact DeltaNet decomposition ===============================
def deltanet_shares(query, key, value, g, beta, rows, panel_sets, check_out=None):
    """Exact decomposition of a GatedDeltaNet head's output at the reading rows into per-token value contributions.
    query/key (1,T,H,dk), value (1,T,H,dv), g/beta (1,T,H), exactly as passed to the kernel (q, k not yet l2-normalised).
    State recursion: S_s = A_s S_{s-1} + beta_s k_s v_s^T with A_s = exp(g_s) (I - beta_s k_s k_s^T), o_t = S_t^T q_t. Hence
        o_t = sum_s W(t,s) v_s,  W(t,s) = beta_s k_s . x_s,  x_t = q_t,  x_{s-1} = A_s x_s     (A_s symmetric),
    i.e. how much of token s's value survives the later decays and erasures and is read at row t. Contribution magnitude
    |W(t,s)| ||v_s||; panel share = its sum over the panel tokens / sum over all tokens. Returns exact shares (P,H,R), headfinder's
    approximate shares (P,H,R) and the relative error of sum_s W v_s against the kernel output (must be ~1e-6)."""
    q = F.normalize(query[0].float(), dim=-1) * (query.shape[-1] ** -0.5); k = F.normalize(key[0].float(), dim=-1)
    v = value[0].float(); gg = g[0].float(); bb = beta[0].float(); T, H, dk = k.shape
    R = len(rows); ridx = {t: i for i, t in enumerate(rows)}
    x = torch.zeros(R, H, dk, device=q.device); W = torch.zeros(R, H, T, device=q.device)
    for s in range(max(rows), -1, -1):
        if s in ridx: x[ridx[s]] = q[s]
        W[:, :, s] = bb[s][None] * (x * k[s][None]).sum(-1)
        x = gg[s].exp()[None, :, None] * (x - bb[s][None, :, None] * k[s][None] * (x * k[s][None]).sum(-1, keepdim=True))
    err = float("nan")
    if check_out is not None:
        rec = torch.einsum("rhs,shv->rhv", W, v); ko = check_out[0, rows].float()
        err = float((rec - ko).norm() / ko.norm().clamp(min=1e-12))
    C = W.abs() * v.norm(dim=-1).T[None]                              # (R,H,T)
    tot = C.sum(-1).clamp(min=1e-12)
    exact = torch.stack([C[:, :, list(p)].sum(-1) / tot for p in panel_sets])          # (P,R,H)
    qn, cum = F.normalize(query[0].float(), dim=-1), torch.cumsum(gg, 0)              # headfinder approximation, for comparison
    approx = []
    for p in panel_sets:
        vals = []
        for t in rows:
            a = torch.relu((qn[t][None] * k[: t + 1]).sum(-1)) * (cum[t][None] - cum[: t + 1]).clamp(-60, 0).exp() * bb[: t + 1]
            pp = [s_ for s_ in p if s_ <= t]; vals.append(a[pp].sum(0) / a.sum(0).clamp(min=1e-12))
        approx.append(torch.stack(vals))
    return exact.permute(0, 2, 1).cpu().numpy(), torch.stack(approx).permute(0, 2, 1).cpu().numpy(), err


class Capture:
    """Instance-level capture of DeltaNet kernel inputs + full-attention weights for chosen rows/panels during one forward."""
    def __init__(self, M):
        self.M = M; self.rows = []; self.panels = []; self.res = {}; self.errs = []; self.on = False
        for l, k in enumerate(M.kind):
            if k == "linear":
                att = M.layers[l].linear_attn; orig = att.chunk_gated_delta_rule
                att.chunk_gated_delta_rule = self._wrap(l, orig)
            else:
                M.layers[l].self_attn.register_forward_hook(self._full(l))

    def _wrap(self, l, orig):
        def f(query, key, value, g, beta, *a, **kw):
            out = orig(query, key, value, *a, g=g, beta=beta, **kw)
            if self.on:
                ex, ap, err = deltanet_shares(query, key, value, g, beta, self.rows, self.panels, check_out=out[0])
                self.res[l] = (ex, ap); self.errs.append(err)
            return out
        return f

    def _full(self, l):
        def hook(_m, _a, out):
            if self.on and isinstance(out, tuple) and len(out) > 1 and out[1] is not None:
                w = out[1][0, :, self.rows, :].float()                                   # (H,R,T)
                sh = torch.stack([w[:, :, list(p)].sum(-1) for p in self.panels]).cpu().numpy()   # (P,H,R)
                self.res[l] = (sh, sh)
        return hook

    @torch.no_grad()
    def run(self, inp, rows, panels):
        self.rows, self.panels, self.res, self.on = rows, panels, {}, True
        try: self.M.model(**inp, use_cache=False, output_attentions=True, logits_to_keep=1)
        finally: self.on = False
        L, Hm = self.M.n_layers, self.M.n_heads; ex = np.full((len(panels), L, Hm, len(rows)), np.nan); ap = ex.copy()
        for l, (e, a) in self.res.items():
            ex[:, l, : e.shape[1]] = e; ap[:, l, : a.shape[1]] = a
        assert len(self.res) == L, f"captured {len(self.res)} of {L} layers"
        return ex, ap


# ================================================================== discovery ==================================================
def ordinal_prompt(p1):
    return f"Look carefully at this six-panel strip. What is happening in the {ordinal(p1)} panel from the left? Answer briefly."


def panel_positions(M, inp, s):
    s0, s1 = mf.find_image_token_range(M.family, inp, M.processor)
    rid = mf.region_ids_for_comics_strip(M.family, M.model, s["image_height"], s["image_width"], s["panel_widths"], s.get("target_height", 256), inputs=inp, processor=M.processor)
    return [[s0 + i for i in np.where(np.asarray(rid[: s1 - s0]) == r)[0]] for r in range(N_PANELS)]


def strip_scores(M, C, s, img):
    """-> {cell: (exact (L,H), approx (L,H))} for cells ordinal_last, ordinal_qspan, referring_last, referring_qspan."""
    out = {}
    for qt in ("ordinal", "referring"):
        acc = {"last": [], "qspan": []}
        prompts = [(ordinal_prompt(p + 1), p) for p in range(N_PANELS)] if qt == "ordinal" else [(s["query"], s["target_panel"])]
        for prompt, panel in prompts:
            inp = M.inputs(img, prompt); T = int(inp["input_ids"].shape[1]); pos = panel_positions(M, inp, s)
            qs = get_query_token_indices(inp, M.processor, prompt, "input", family=M.family)
            rows = sorted(set(qs) | {T - 1})
            ex, ap = C.run(inp, rows, [pos[panel]])
            iq = [rows.index(t) for t in qs]; il = [rows.index(T - 1)]
            acc["last"].append((ex[0][..., il].mean(-1), ap[0][..., il].mean(-1))); acc["qspan"].append((ex[0][..., iq].mean(-1), ap[0][..., iq].mean(-1)))
        for src, v in acc.items():
            out[f"{qt}_{src}"] = (np.mean([a for a, _ in v], 0), np.mean([b for _, b in v], 0))
    return out


def disc(M, n):
    C = Capture(M)
    for corpus in ("comics", "coco"):
        strips = json.loads((STRIPS / corpus / "strips.json").read_text())[:n]
        for i, s in enumerate(strips):
            f = OUT / "disc" / corpus / f"strip_{i:05d}.npz"
            if f.exists() or not claim(f"disc_{corpus}_{i}"): continue
            img = Image.open(STRIPS / corpus / Path(s["image_path"]).name).convert("RGB"); C.errs = []
            sc = strip_scores(M, C, s, img)
            f.parent.mkdir(parents=True, exist_ok=True); t = f.with_name(f.stem + ".tmp.npz")
            np.savez(t, **{f"{k}_exact": v[0] for k, v in sc.items()}, **{f"{k}_approx": v[1] for k, v in sc.items()}, max_recon_err=max(C.errs))
            os.replace(t, f); done(f"disc_{corpus}_{i}")
            if i % 20 == 0: log(f"disc {corpus} strip {i} (max recon err {max(C.errs):.2e})")
    log("E6B_DISC_DONE")


# ================================================================== screen, groups, eval ========================================
def pool_items():
    pool = json.loads((V.DATA / "pool_v3.json").read_text()); out = []
    for g in pool:
        for ver in ("v2", "v3"):
            out.append({"id": g["id"], "paths": g["paths"], "cell_names": g["cell_names"], "target_cell": g["target_cell"], "target": g["cell_names"][g["target_cell"]],
                        "absent": g[f"absent_{ver}"], "option_set": ver, "distractor_cell": g["cell_of_letter"][g["distractor_letter"]]})
    return out


@torch.no_grad()
def screen(M, n=0):
    items = pool_items(); items = items[: 2 * n] if n else items
    for it in items:
        f = OUT / "screen" / f"grid_{it['id']:05d}_{it['option_set']}.json"
        if f.exists() or not claim(f"screen_{it['id']}_{it['option_set']}"): continue
        r = {"full": [], "target_grayed": [], "gray_image": []}
        for rot in range(4):
            no = V.ncs_options(it, rot); pr = V.ncs_prompt(it, no); c = no.index(it["target"])
            r["full"].append(M.readout(M.inputs(V.grid(it), pr))["p"][c]); r["target_grayed"].append(M.readout(M.inputs(V.grid(it, blank=it["target_cell"]), pr))["p"][c])
            r["gray_image"].append(M.readout(M.inputs(CG.gray_image(), pr))["p"][c])
        dump({k: float(np.mean(v)) for k, v in r.items()}, f); done(f"screen_{it['id']}_{it['option_set']}")
    log("E6B_SCREEN_DONE")


def clean_items():
    out, seen = [], set()
    for it in pool_items():
        if it["id"] in seen: continue
        f = OUT / "screen" / f"grid_{it['id']:05d}_{it['option_set']}.json"
        if not f.exists(): continue
        s = json.loads(f.read_text())
        if s["full"] >= 0.9 and s["target_grayed"] <= 0.4 and s["gray_image"] <= 0.4: out.append({**it, "screen": s}); seen.add(it["id"])
    return out


SETTINGS = [f"{c}_{q}_{s}" for c in ("comics", "coco") for q in ("ordinal", "referring") for s in ("last", "qspan")]
SUB = ["comics_referring_qspan", "coco_referring_qspan"]


def layer_matched(real, n_heads_of, R, seed):
    rng = np.random.RandomState(seed); S = set(real); cnt = {}
    for l, _ in real: cnt[l] = cnt.get(l, 0) + 1
    out = []
    for _ in range(R):
        g = []
        for l, c in cnt.items():
            pool = [h for h in range(n_heads_of[l]) if (l, h) not in S]; c = min(c, len(pool))
            g += [(l, int(h)) for h in rng.choice(pool, c, replace=False)]
        out.append(sorted(g))
    return out


def groups(M):
    f = OUT / "groups.json"
    if f.exists(): return json.loads(f.read_text())
    G = {}
    for st in SETTINGS:
        corpus, q, src = st.split("_"); fs = sorted((OUT / "disc" / corpus).glob("strip_*.npz"))
        sc = np.nanmean([np.load(x)[f"{q}_{src}_exact"] for x in fs], 0)                       # (L, H) NaN for missing heads
        ok = [(l, h) for l in range(M.n_layers) for h in range(M.n_heads_of[l])]
        rank = sorted(ok, key=lambda x: -sc[x])
        kinds = {"hybrid": (rank, 78)}
        if st in SUB:
            kinds["delta"] = ([x for x in rank if M.kind[x[0]] == "linear"], 78); kinds["full"] = ([x for x in rank if M.kind[x[0]] == "full"], 11)
        for kd, (r, k) in kinds.items():
            real = sorted(r[:k]); R = 20 if kd == "hybrid" else 10
            G[f"{st}|{kd}"] = {"S": real, **{f"rand{i:02d}": g for i, g in enumerate(layer_matched(real, M.n_heads_of, R, zlib.crc32(f"{st}|{kd}".encode()) % 100000))}}
    dump(G, f); return G


def evaluate(M, n_items):
    V.ROOT = OUT                                                    # bounds cache -> $E6B_OUT/bounds (never the main study's)
    items = clean_items()[:n_items]; log(f"{len(items)} clean items")
    for it in items:
        if claim(f"bounds_{it['id']}"): V.bounds(M, it); done(f"bounds_{it['id']}")
    G = groups(M)
    for key, gs in G.items():
        for name, heads in gs.items():
            unit = f"eval_{key.replace('|', '_')}_{name}_{len(items)}"
            if not claim(unit): continue
            heads = [tuple(x) for x in heads]; base = OUT / "eval" / key.replace("|", "__") / name; t0 = time.time()
            for it in items:
                f = base / "hide" / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(V.eval_hide(M, it, heads), f)
                f = base / "steer_beta3" / f"item_{it['id']:05d}.json"
                if not f.exists(): dump(V.eval_steer(M, it, heads, 3.0), f)
            done(unit); log(f"eval {key} {name} ({time.time() - t0:.0f}s)")
    log("E6B_EVAL_DONE")


# ================================================================== test =======================================================
@torch.no_grad()
def test(M):
    rep = {}
    s = json.loads((STRIPS / "coco" / "strips.json").read_text())[0]; img = Image.open(STRIPS / "coco" / Path(s["image_path"]).name).convert("RGB")
    C = Capture(M); C.errs = []; sc = strip_scores(M, C, s, img)
    rep["T1_max_recon_err"] = max(C.errs); rep["T1_n_checks"] = len(C.errs)
    for k, (ex, ap) in sc.items():
        e = ex[[i for i, kk in enumerate(M.kind) if kk == "linear"]]; a = ap[[i for i, kk in enumerate(M.kind) if kk == "linear"]]
        rep[f"T1_{k}_delta_exact_mean"] = float(np.nanmean(e)); rep[f"T1_{k}_delta_approx_mean"] = float(np.nanmean(a))
        rep[f"T1_{k}_full_mean"] = float(np.nanmean(ex[[i for i, kk in enumerate(M.kind) if kk == "full"]]))
    V.ROOT = OUT / "test"; items = clean_items()[:2] or [pool_items()[0]]
    it = items[0]; no = V.ncs_options(it, 0); inp = M.inputs(V.grid(it), V.ncs_prompt(it, no)); cells, _, _ = M.cell_positions(inp); c = no.index(it["target"])
    base = M.readout(inp)["p"][c]
    lin = [(l, h) for l in range(M.n_layers) if M.kind[l] == "linear" for h in range(32)]; full = [(l, h) for l in range(M.n_layers) if M.kind[l] == "full" for h in range(16)]
    CG.BETA = 0.0; M.calls = {"full": 0, "linear": 0}; noop = M.readout(inp, M.hbl(lin + full), sup=cells[it["target_cell"]])["p"][c]
    rep["T2_noop_abs_diff"] = abs(noop - base); rep["T2_hook_calls_noop"] = dict(M.calls)
    CG.BETA = 1e4
    for nm, hs in (("all_delta", lin), ("all_full", full), ("all", lin + full)):
        rep[f"T2_knockout_target_{nm}"] = M.readout(inp, M.hbl(hs), sup=cells[it["target_cell"]])["p"][c]
        rep[f"T2_knockout_other_{nm}"] = M.readout(inp, M.hbl(hs), sup=cells[(it["target_cell"] + 1) % 4])["p"][c]
    CG.BETA = float(CG.DEFAULT_SWAP_BIAS); rep["T2_base_p_correct"] = base; rep["T2_item"] = it["id"]; rep["n_tokens"] = int(inp["input_ids"].shape[1])
    dump(rep, OUT / "test" / "test.json"); print(json.dumps(rep, indent=1))


@torch.no_grad()
def sanity(M, n=4):
    """Can DeltaNet edits move the answer at all? On n clean items (rotation 0, located question): P(correct) with all DeltaNet
    / all full-attention heads blocked from ALL image tokens, from the target cell, from another cell; and steering (logit +-3 /
    attention +-3) of all heads of each kind to the target vs another cell on the unlocated question."""
    rows = []; items = clean_items()[:n]
    lin = [(l, h) for l in range(M.n_layers) if M.kind[l] == "linear" for h in range(M.n_heads_of[l])]
    full = [(l, h) for l in range(M.n_layers) if M.kind[l] == "full" for h in range(M.n_heads_of[l])]
    for it in items:
        no = V.ncs_options(it, 0); inp = M.inputs(V.grid(it), V.ncs_prompt(it, no)); cells, s0, s1 = M.cell_positions(inp); c = no.index(it["target"]); t = it["target_cell"]
        r = {"item": it["id"], "base": M.readout(inp)["p"][c]}; CG.BETA = 1e4
        for nm, hs in (("delta", lin), ("full", full)):
            r[f"{nm}_hide_image"] = M.readout(inp, M.hbl(hs), sup=list(range(s0, s1)))["p"][c]
            r[f"{nm}_hide_target"] = M.readout(inp, M.hbl(hs), sup=cells[t])["p"][c]
            r[f"{nm}_hide_other"] = M.readout(inp, M.hbl(hs), sup=cells[(t + 1) % 4])["p"][c]
        co = V.cers_options(it, 0); ci = M.inputs(V.grid(it), V.cers_prompt(co)); cc, _, _ = M.cell_positions(ci); CG.BETA = 3.0
        for nm, hs in (("delta", lin), ("full", full)):
            for j in range(4):
                oth = [x for i in range(4) if i != j for x in cc[i]]; p = M.readout(ci, M.hbl(hs), sup=oth, boo=cc[j])["p"]
                r[f"{nm}_steer{j}_p_class_j"] = p[co.index(it["cell_names"][j])]
        CG.BETA = float(CG.DEFAULT_SWAP_BIAS); rows.append(r)
    dump(rows, OUT / "sanity.json"); print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode"); p.add_argument("--n", type=int, default=200); p.add_argument("--n-items", type=int, default=100)
    a = p.parse_args(); M = Q35()
    if a.mode == "test": screen(M, 6); test(M)
    elif a.mode == "disc": disc(M, a.n)
    elif a.mode == "screen": screen(M)
    elif a.mode == "eval": evaluate(M, a.n_items)
    elif a.mode == "sanity": sanity(M)
