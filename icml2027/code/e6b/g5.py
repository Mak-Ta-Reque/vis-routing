"""G5: positive control for the GatedDeltaNet write-gate edit (Qwen3.5-9B; next to e6b.py, uses its Q35 wrapper and hooks).

(1) Text recall. A prompt states four facts "<Name>'s code is <NNN>." (optionally followed by ~150 tokens of neutral filler), then asks
    for one person's code as a 4-option letter question (4 option rotations). Knockout of a fact: its tokens are hidden from a group
    of heads (softmax: -1e4 attention bias; DeltaNet: write-gate logit -1e4, the tokens never enter the head's memory).
        RKC_text(G) = mean over the 3 other facts of P(c | hide other fact) - P(c | hide asked fact)
    for G = all 768 DeltaNet heads, all 128 softmax heads, all 896 heads; ceiling = the same contrast with the sentence replaced in the
    input by a neutral sentence of similar length. If hiding the asked fact from DeltaNet heads lowers recall, the edit is effective.
(2) Grids. RKC (knockout of the target cell, v3_lib.eval_hide) of the same three groups on the first 100 grids screened for Qwen3.5-9B.
Usage: python g5.py [--n 200] [--grids 100]. Output: $G5_OUT/{text,grid}/...
"""
import argparse, json, os, random, time
from pathlib import Path

import numpy as np
import torch

import e6b as E

V, CG = E.V, E.CG
OUT = Path(os.environ.get("G5_OUT", "g5_out"))
NAMES = ["Anna", "Ben", "Carla", "David", "Elena", "Farid", "Greta", "Hugo", "Ines", "Jonas", "Kira", "Lukas", "Mira", "Noah", "Olga",
         "Pavel", "Quinn", "Rosa", "Sami", "Tara", "Umar", "Vera", "Wim", "Yara"]
FILLER = ("The weather was mild that week and the market opened early. Several people walked along the river before work. "
          "A small shop sold bread, fruit and newspapers near the station. In the afternoon the library was quiet and most tables were "
          "free. Later a bus brought a group of visitors to the old bridge, where they took photographs and talked about the town. "
          "In the evening the streets were calm again and the lights of the houses came on one by one.")
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def dump(obj, f):
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp"); t.write_text(json.dumps(obj)); os.replace(t, f)


def make_items(n, seed=5):
    rng = random.Random(seed); out = []
    for i in range(n):
        names = rng.sample(NAMES, 4); codes = [str(c) for c in rng.sample(range(100, 1000), 4)]; ask = rng.randrange(4)
        out.append({"id": i, "names": names, "codes": codes, "ask": ask})
    return out


def text_inputs(M, facts, filler, ask_name, options):
    """Chat-templated text prompt; returns inputs and the token positions of each fact sentence."""
    body = " ".join(facts) + ((" " + filler) if filler else "")
    q = f"What is {ask_name}'s code? Options: " + " ".join(f"{L}. {o}" for L, o in zip(CG.LETTERS, options)) + ". Answer with only the letter."
    text = body + "\n\n" + q
    msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    s = M.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = M.processor.tokenizer(s, return_offsets_mapping=True, return_tensors="pt", add_special_tokens=False)
    offs = enc.pop("offset_mapping")[0].tolist(); base = s.index(body); spans = []; c = base
    for f in facts:
        a = s.index(f, c); b = a + len(f); c = b
        spans.append([t for t, (x, y) in enumerate(offs) if x < b and y > a and y > x])
    return {k: v.to(M.device) for k, v in enc.items()}, spans


def neutral_like(fact):
    return "Nothing else was said at that point." if len(fact) < 34 else "Nothing else was said at that point in time."


def text_item(M, it, groups, filler):
    facts = [f"{n}'s code is {c}." for n, c in zip(it["names"], it["codes"])]; a = it["ask"]; rec = {"id": it["id"], "rotations": []}
    for r in range(4):
        opts = it["codes"][r:] + it["codes"][:r]; c = opts.index(it["codes"][a]); inp, spans = text_inputs(M, facts, filler, it["names"][a], opts)
        row = {"rotation": r, "correct": c, "base": M.readout(inp)["p"][c]}
        ceil = []
        for j in range(4):                                             # input edit: replace fact j by a neutral sentence
            f2 = list(facts); f2[j] = neutral_like(facts[j]); i2, _ = text_inputs(M, f2, filler, it["names"][a], opts); ceil.append(M.readout(i2)["p"][c])
        row["ceiling_hide"] = ceil
        CG.BETA = 1e4
        for gname, heads in groups.items():
            hbl = M.hbl(heads); row[gname] = [M.readout(inp, hbl, sup=spans[j])["p"][c] for j in range(4)]
        CG.BETA = float(CG.DEFAULT_SWAP_BIAS); rec["rotations"].append(row)
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); ap.add_argument("--grids", type=int, default=100); a = ap.parse_args()
    M = E.Q35()
    lin = [(l, h) for l in range(M.n_layers) if M.kind[l] == "linear" for h in range(M.n_heads_of[l])]
    full = [(l, h) for l in range(M.n_layers) if M.kind[l] == "full" for h in range(M.n_heads_of[l])]
    groups = {"delta_all": lin, "softmax_all": full, "all": lin + full}
    # no-op check: strength 0 must leave the readout unchanged
    it0 = make_items(1)[0]; facts = [f"{n}'s code is {c}." for n, c in zip(it0["names"], it0["codes"])]
    inp, spans = text_inputs(M, facts, "", it0["names"][it0["ask"]], it0["codes"]); CG.BETA = 0.0
    p0 = M.readout(inp)["p"]; p1 = M.readout(inp, M.hbl(lin + full), sup=spans[0])["p"]; CG.BETA = float(CG.DEFAULT_SWAP_BIAS)
    dump({"noop_max_abs_diff": float(np.max(np.abs(np.array(p0) - np.array(p1)))), "span_lengths": [len(s) for s in spans],
          "hook_calls": dict(M.calls)}, OUT / "check.json"); log(f"no-op diff {np.max(np.abs(np.array(p0) - np.array(p1))):.2e}, spans {[len(s) for s in spans]}")
    for fname, filler in (("near", ""), ("far", FILLER)):
        for it in make_items(a.n):
            f = OUT / "text" / fname / f"item_{it['id']:04d}.json"
            if not f.exists(): dump(text_item(M, it, groups, filler), f)
        log(f"text {fname} done")
    E.OUT = Path(os.environ["E6B_OUT"]); V.ROOT = E.OUT                     # Qwen3.5 screen + bounds from E6b
    for it in E.clean_items()[: a.grids]:
        for gname, heads in groups.items():
            f = OUT / "grid" / gname / f"item_{it['id']:05d}.json"
            if not f.exists(): dump(V.eval_hide(M, it, heads), f)
    log("G5_DONE")


if __name__ == "__main__":
    main()
