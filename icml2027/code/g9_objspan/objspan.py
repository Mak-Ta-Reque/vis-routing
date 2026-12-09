"""G9: object-name heads vs question heads (Qwen3-VL-8B). Separates heads that read the target panel while the model reads the NAME of
the object from heads that read it while the model reads the QUESTION FRAME.

Discovery on the 600-strip corpora (comics, COCO; the strip copy in $G9_STRIPS, same images and target panels as the 600-strip
discovery, seed-built; COCO names from the annotations, comic names written by a VLM). Two prefill passes per strip, region-sum
attention to the target panel (vis_head.vrh scoring, as for the published referring-qspan setting), five reading places:
  name_span   prompt = the object name only (no question), rows = the name tokens             ("obj-span")
  name_last   prompt = the object name only, row = the last prompt token
  refq_full   prompt = "Find the <name>.", rows = the whole question (re-finds the published referring-qspan setting)
  refq_name   prompt = "Find the <name>.", rows = the name tokens inside the question
  refq_frame  prompt = "Find the <name>.", rows = the other question tokens ("Find the", ".")
Evaluation: top-100 group (flat top-k, as in the main table) of each new setting + R layer-matched random groups; knockout (-1e4) and
steering (beta 3) on the 199 leak-screened grids (v3_lib.eval_hide / eval_steer).
  python objspan.py test                 (3 strips per corpus; checks spans, finite scores, row sums)
  python objspan.py disc [--n 600]       (per-strip scores, claimed in chunks of 25 strips)
  python objspan.py mean                 (means -> $G9_OUT/mean/<corpus>_<cell>.npy)
  python objspan.py eval [--r-main 20 --r-other 10]
Output: $G9_OUT/{disc,mean,eval}/..."""
import argparse, json, os, sys, time, zlib
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, os.environ["V3_CODE"])
import v3_lib as V  # noqa: E402
from vis_head import vrh as VR  # noqa: E402
from vis_head.vir import flat_topk_head_selection  # noqa: E402

OUT = Path(os.environ.get("G9_OUT", "g9_out")); STRIPS = Path(os.environ["G9_STRIPS"]); STALE = 3600
CELLS = ["name_span", "name_last", "refq_full", "refq_name", "refq_frame"]
CORPORA = ["comics", "coco"]
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def dump(obj, f):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_name(f.name + f".{os.getpid()}.tmp"); t.write_text(json.dumps(obj)); os.replace(t, f)


def claim(name):
    c = OUT / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try: c.mkdir(); return True
    except FileExistsError:
        if (c / "done").exists() or time.time() - c.stat().st_mtime < STALE: return False
        os.utime(c); return True


def find_sub(full, sub, lo=0, hi=None):
    hi = len(full) if hi is None else hi
    for s in range(lo, hi - len(sub) + 1):
        if full[s:s + len(sub)] == sub: return list(range(s, s + len(sub)))
    return None


def layer_scores(M, inputs, row_sets, target):
    out = VR.extract_prefill_attentions(M.model, inputs); res = {k: np.zeros((len(out.attentions), M.n_heads)) for k in row_sets}
    for l, a in enumerate(out.attentions):
        A = a[0].detach().float().cpu().numpy()
        for k, rows in row_sets.items():
            assert np.allclose(A[:, rows, :].sum(-1), 1.0, atol=1e-2), f"row sums layer {l} {k}"
            res[k][l] = VR._region_sum_score(A, rows, target)
    del out; return res


def score_strip(M, s):
    image = VR._open_rgb(Path(s["image_path"])); tok = M.processor.tokenizer; name = s["category"]; res, info = {}, {}
    for prompt, cells in ((name, ("name_span", "name_last")), (f"Find the {name}.", ("refq_full", "refq_name", "refq_frame"))):
        inp = VR.mf.prepare_inputs(M.family, M.processor, image, prompt, M.device, enable_thinking=False)
        i0, i1 = VR.mf.find_image_token_range(M.family, inp, M.processor)
        _, target = VR.get_target_visual_token_indices(M.family, M.model, inp, s["image_width"], s["image_height"], s["bbox_xywh"], i0, i1)
        assert target, "empty target"
        full_ids = inp["input_ids"][0].tolist(); q = VR.get_query_token_indices(inp, M.processor, prompt, "input", family=M.family)
        assert not set(q) & set(range(i0, i1))
        if cells[0] == "name_span":
            rows = {"name_span": q, "name_last": [len(full_ids) - 1]}
        else:
            nm = None
            for v in (" " + name, name):
                nm = find_sub(full_ids, tok.encode(v, add_special_tokens=False), q[0], q[-1] + 1)
                if nm: break
            assert nm, f"name {name!r} not found inside the question"
            rows = {"refq_full": q, "refq_name": nm, "refq_frame": [p for p in q if p not in nm]}
            assert rows["refq_frame"], "empty frame"
        res.update(layer_scores(M, inp, rows, target))
        info[prompt] = {k: tok.decode([full_ids[p] for p in v]) for k, v in rows.items()}
        torch.cuda.empty_cache()
    return res, info


def load_strips(corpus, n):
    return json.loads((STRIPS / corpus / "strips.json").read_text())[:n]


def disc(a, n=None, out=None, chunk=25):
    M = V.K.Model(); n = n or a.n; out = out or OUT / "disc"
    for corpus in CORPORA:
        strips = load_strips(corpus, n)
        for c0 in range(0, len(strips), chunk):
            unit = f"disc_{corpus}_{c0:04d}"
            if out == OUT / "disc" and not claim(unit): continue
            for i in range(c0, min(c0 + chunk, len(strips))):
                f = out / corpus / f"strip_{i:05d}.npz"
                if f.exists(): continue
                res, info = score_strip(M, strips[i]); f.parent.mkdir(parents=True, exist_ok=True)
                t = f.with_name(f.stem + f".{os.getpid()}.tmp.npz"); np.savez(t, **{k: v.astype(np.float32) for k, v in res.items()}); os.replace(t, f)
                dump(info, f.with_suffix(".json"))
            if out == OUT / "disc": (OUT / "claims" / unit / "done").touch()
            log(f"{corpus} strips {c0}-{c0 + chunk - 1}")
    log("G9_DISC_DONE")


def mean(a):
    for corpus in CORPORA:
        fs = sorted((OUT / "disc" / corpus).glob("strip_*.npz")); assert len(fs) == a.n, (corpus, len(fs))
        for c in CELLS:
            m = np.mean([np.load(f)[c] for f in fs], 0); (OUT / "mean").mkdir(parents=True, exist_ok=True)
            np.save(OUT / "mean" / f"{corpus}_{c}.npy", m.astype(np.float32))
        log(f"{corpus}: mean over {len(fs)} strips")


def test(a):
    out = OUT / "test"; disc(a, n=3, out=out, chunk=3)
    chk = {}
    for corpus in CORPORA:
        for f in sorted((out / corpus).glob("strip_*.npz")):
            z = np.load(f); chk[f"{corpus}/{f.stem}"] = {"finite": bool(all(np.isfinite(z[c]).all() for c in CELLS)),
                                                         "sum_top": {c: float(np.sort(z[c].ravel())[-5:].sum()) for c in CELLS},
                                                         "spans": json.loads(f.with_suffix(".json").read_text())}
    dump(chk, out / "check.json"); log(json.dumps(chk, indent=1)[:3000])


def evaluate(a):
    items = V.load_items(); M = V.K.Model(); G = {}
    for corpus in CORPORA:
        for c in ("name_span", "name_last", "refq_name", "refq_frame"):
            s = f"{corpus}_{c}"; real = [(int(l), int(h)) for l, h in flat_topk_head_selection(np.load(OUT / "mean" / f"{s}.npy"), 100)]
            G[f"{s}_S"] = real; R = a.r_main if c == "name_span" else a.r_other
            rng = np.random.RandomState(zlib.crc32(f"g9|{s}".encode()) % 100000)
            for i, r in enumerate(V.K.layer_matched_random_controls(real, M.n_layers, M.n_heads, R, rng, cap_to_available=True)[0]):
                G[f"{s}_rand{i:02d}"] = [tuple(map(int, x)) for x in r]
    dump({k: [list(x) for x in v] for k, v in G.items()}, OUT / "eval" / "groups.json")
    order = sorted(G, key=lambda k: (not k.endswith("_S"), "name_span" not in k, k))           # found groups first
    for name in order:
        unit = f"eval_{name}_{len(items)}"
        if not claim(unit): continue
        heads = G[name]
        for it in items:
            f = OUT / "eval" / name / "hide" / f"item_{it['id']:05d}.json"
            if not f.exists(): dump(V.eval_hide(M, it, heads), f)
            f = OUT / "eval" / name / "steer_beta3" / f"item_{it['id']:05d}.json"
            if not f.exists(): dump(V.eval_steer(M, it, heads, 3.0), f)
        (OUT / "claims" / unit / "done").touch(); log(f"eval {name}")
    log("G9_EVAL_DONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode"); p.add_argument("--n", type=int, default=600)
    p.add_argument("--r-main", type=int, default=20); p.add_argument("--r-other", type=int, default=10); a = p.parse_args()
    {"test": test, "disc": disc, "mean": mean, "eval": evaluate}[a.mode](a)
