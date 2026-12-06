"""G1: greedy causal head selection on Qwen3-VL-8B grids, as a comparison for the attention-based groups.

Dev items = the first 24 of the 199 leak-screened grids; test items = the other 175 (never used in the search).
Proxy scores on the dev items (2 letter rotations, 4 forward passes per item):
  knockout  rkc_dev(S) = mean_r [ P(c | hide cell o from S) - P(c | hide target cell t from S) ],  o = (t+1) mod 4, strength -1e4
  steering  rsc_dev(S) = mean_r [ P(class_t | steer S to t) - P(class_t | steer S to o) ],          beta = 3
Candidates: union of the top-60 heads of the 12 attention rankings (600-strip discovery) and of the 4 gradient rankings (E16).
Forward greedy up to K_MAX heads per objective: each step adds the candidate with the largest proxy score of S + {c}. Several workers
share a step through claim files (chunks of candidates); the first worker that sees all chunks writes the step's choice.
  python g1.py search [--k-max 24 --dev 24 --chunk 20]
  python g1.py eval   (greedy sets at k = 8 and 24 + 10 layer-matched random groups each, and the attention top-k groups of the 12
                       settings at the same k; full v3_lib knockout + steering on the 175 test items)
Output: $G1_OUT/{search,eval}/...
"""
import argparse, json, os, sys, time, zlib
from pathlib import Path
import numpy as np

sys.path.insert(0, os.environ["V3_CODE"])
import v3_lib as V  # noqa: E402
from vis_head.vir import flat_topk_head_selection  # noqa: E402

K, CG = V.K, V.CG
OUT = Path(os.environ.get("G1_OUT", "g1_out")); STALE = 3600; N_DEV = 24
E16 = Path(os.environ.get("E16_OUT", "e16_out"))
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def dump(obj, f):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_name(f.name + f".{os.getpid()}.tmp"); t.write_text(json.dumps(obj)); os.replace(t, f)


def claim(name):
    c = OUT / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try: c.mkdir(); return True
    except FileExistsError:
        if (c / "done").exists() or time.time() - c.stat().st_mtime < STALE: return False
        os.utime(c); return True


def candidates(M):
    f = OUT / "candidates.json"
    if f.exists(): return [tuple(x) for x in json.loads(f.read_text())]
    pool = set()
    for s in V.SETTINGS:
        corpus, q, src = s.split("_"); pool |= {(int(l), int(h)) for l, h in flat_topk_head_selection(np.load(V.DISC600 / f"{corpus}_{q}_{src}.npy"), 60)}
    for g in sorted(E16.glob("*_grad.npy")):
        pool |= {(int(l), int(h)) for l, h in flat_topk_head_selection(np.load(g), 60)}
    c = sorted(pool); dump(c, f); return c


class Proxy:
    def __init__(self, M, items):
        self.M = M; self.ctx = []
        for it in items:
            t = it["target_cell"]; o = (t + 1) % 4; img = V.grid(it); rows = []
            for r in (0, 1):
                no = V.ncs_options(it, r); ni = M.inputs(img, V.ncs_prompt(it, no)); nc, _, _ = M.cell_positions(ni)
                co = V.cers_options(it, r); ci = M.inputs(img, V.cers_prompt(co)); cc, _, _ = M.cell_positions(ci)
                rows.append((ni, nc, no.index(it["target"]), ci, cc, co.index(it["cell_names"][t]), t, o))
            self.ctx.append(rows)

    def score(self, heads, obj):
        hbl = self.M.hbl(heads); v = []
        for rows in self.ctx:
            for ni, nc, c, ci, cc, ct, t, o in rows:
                if obj == "rkc":
                    CG.BETA = V.HIDE_BETA
                    v.append(self.M.readout(ni, hbl, sup=nc[o])["p"][c] - self.M.readout(ni, hbl, sup=nc[t])["p"][c])
                else:
                    CG.BETA = 3.0
                    st = lambda j: self.M.readout(ci, hbl, sup=[x for i in range(4) if i != j for x in cc[i]], boo=cc[j])["p"][ct]
                    v.append(st(t) - st(o))
        CG.BETA = float(CG.DEFAULT_SWAP_BIAS); return float(np.mean(v))


def search(a):
    items = V.load_items()[: a.dev]; M = V.K.Model(); P = Proxy(M, items); cands = candidates(M)[: a.cands or None]
    log(f"{len(cands)} candidates, {len(items)} dev items")
    for obj in ("rkc", "rsc"):
        sel = []
        for step in range(a.k_max):
            d = OUT / "search" / obj / f"step_{step:02d}"; chf = d / "choice.json"
            if chf.exists(): sel = [tuple(x) for x in json.loads(chf.read_text())["selected"]]; continue
            pool = [c for c in cands if c not in sel]; chunks = [pool[i:i + a.chunk] for i in range(0, len(pool), a.chunk)]
            for ci, ch in enumerate(chunks):
                f = d / f"chunk_{ci:03d}.json"
                if f.exists() or not claim(f"{obj}_{step}_{ci}"): continue
                dump({"gains": [[list(c), P.score(sel + [c], obj)] for c in ch]}, f); (OUT / "claims" / f"{obj}_{step}_{ci}" / "done").touch()
            while not chf.exists():
                fs = [d / f"chunk_{ci:03d}.json" for ci in range(len(chunks))]
                if all(f.exists() for f in fs):
                    g = [x for f in fs for x in json.loads(f.read_text())["gains"]]; best = max(g, key=lambda x: x[1])
                    dump({"selected": [list(x) for x in sel] + [best[0]], "score": best[1], "n_candidates": len(g)}, chf)
                    break
                for ci, ch in enumerate(chunks):                                   # take over stale chunks of dead workers
                    f = d / f"chunk_{ci:03d}.json"
                    if not f.exists() and claim(f"{obj}_{step}_{ci}"):
                        dump({"gains": [[list(c), P.score(sel + [c], obj)] for c in ch]}, f); (OUT / "claims" / f"{obj}_{step}_{ci}" / "done").touch()
                time.sleep(10)
            res = json.loads(chf.read_text()); sel = [tuple(x) for x in res["selected"]]; log(f"{obj} step {step}: +{sel[-1]} proxy {res['score']:.3f}")
    log("G1_SEARCH_DONE")


def evaluate(a):
    items = V.load_items()[N_DEV:]; M = V.K.Model(); G = {}
    for obj in ("rkc", "rsc"):
        order = [tuple(x) for x in json.loads((OUT / "search" / obj / f"step_{a.k_max - 1:02d}" / "choice.json").read_text())["selected"]]
        for k in (8, 24):
            real = order[:k]; G[f"greedy_{obj}_k{k}"] = real
            rng = np.random.RandomState(zlib.crc32(f"g1|{obj}|{k}".encode()) % 100000)
            for i, r in enumerate(K.layer_matched_random_controls(real, M.n_layers, M.n_heads, 10, rng, cap_to_available=True)[0]):
                G[f"greedy_{obj}_k{k}_rand{i:02d}"] = [tuple(map(int, x)) for x in r]
    for s in V.SETTINGS:
        corpus, q, src = s.split("_"); r = [(int(l), int(h)) for l, h in flat_topk_head_selection(np.load(V.DISC600 / f"{corpus}_{q}_{src}.npy"), 24)]
        for k in (8, 24): G[f"attn_{s}_k{k}"] = r[:k]
    dump({k: [list(x) for x in v] for k, v in G.items()}, OUT / "eval" / "groups.json")
    for name, heads in G.items():
        unit = f"eval_{name}_{len(items)}"
        if not claim(unit): continue
        for it in items:
            f = OUT / "eval" / name / "hide" / f"item_{it['id']:05d}.json"
            if not f.exists(): dump(V.eval_hide(M, it, heads), f)
            f = OUT / "eval" / name / "steer_beta3" / f"item_{it['id']:05d}.json"
            if not f.exists(): dump(V.eval_steer(M, it, heads, 3.0), f)
        (OUT / "claims" / unit / "done").touch(); log(f"eval {name}")
    log("G1_EVAL_DONE")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode"); p.add_argument("--k-max", type=int, default=24); p.add_argument("--dev", type=int, default=N_DEV)
    p.add_argument("--chunk", type=int, default=20); p.add_argument("--cands", type=int, default=0); a = p.parse_args()
    {"search": search, "eval": evaluate}[a.mode](a)
