"""E16 (icml2027 LIMITATIONS_PLAN L5, 2026-12-02): a head finder that does not read attention. Qwen3-VL-8B, gridkit model adapter.

For each discovery strip (gridkit disc4b strips: 6-panel comics / COCO strips with a target panel) and question type:
  ordinal   : "Look carefully at this six-panel strip. What is happening in the <n-th> panel from the left? Answer briefly."
  referring : the strip's referring query ("Find the <target>.")
the model first answers greedily (<= 16 new tokens). Then one forward + backward pass on prompt + answer (teacher forcing) gives,
for every head h, the gradient x activation of its attention output (the o_proj input slice) summed over all positions after the
image block (question and answer tokens):  A_h = sum_t sum_d  dlogP(answer)/dx[t, h, d] * x[t, h, d].
-A_h is the first-order change of log P(answer) when the head's output after the image is set to zero, so a large A_h means the
answer depends on the head. Score of a setting = mean of A_h over strips. Gradients reach every activation (the embedding output is
marked as requiring grad; model weights stay frozen). Output: $E16_OUT/<corpus>_<q>_grad.npy (L, H) and per-strip cache.
Usage: python e16_discover.py --n 200
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gridkit.models.generic import GenericModel
from gridkit.discovery import ordinal_prompt
from vis_head import multi_family as mf
from vis_head.steering import _lm_layers
from vis_head.modeling import run_generation

OUT = Path(os.environ.get("E16_OUT", "e16_out")); STRIPS = Path(os.environ["E16_STRIPS"])
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)


def claim(name):
    c = OUT / "claims" / name; c.parent.mkdir(parents=True, exist_ok=True)
    try: c.mkdir(); return True
    except FileExistsError: return False


class Grad:
    def __init__(self, m):
        self.m = m; self.acts = {}; L = _lm_layers(m.model)
        for l, layer in enumerate(L):
            layer.self_attn.o_proj.register_forward_pre_hook(self._mk(l))
        emb = m.model.get_input_embeddings()
        emb.register_forward_hook(lambda mod, a, out: out.requires_grad_(True) if self.on else None)
        self.on = False

    def _mk(self, l):
        def hook(mod, args):
            if self.on:
                x = args[0]; x.retain_grad(); self.acts[l] = x
        return hook

    def score(self, inp, answer_ids, lo):
        """inp: prompt inputs; answer_ids: (1, A) generated ids. Returns (L, H) gradient x activation over positions >= lo."""
        ids = torch.cat([inp["input_ids"], answer_ids], 1); am = torch.ones_like(ids)
        P0, A0 = inp["input_ids"].shape[1], answer_ids.shape[1]; kw = {}
        for k, v in inp.items():
            if k in ("input_ids", "attention_mask"): continue
            if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == P0 and not v.is_floating_point():   # e.g. mm_token_type_ids: answer = text (0)
                v = torch.cat([v, torch.zeros((v.shape[0], A0), dtype=v.dtype, device=v.device)], 1)
            kw[k] = v
        self.on, self.acts = True, {}
        try:
            with torch.enable_grad():
                out = self.m.model(input_ids=ids, attention_mask=am, use_cache=False, **kw)
                P = inp["input_ids"].shape[1]; A = answer_ids.shape[1]
                lp = torch.log_softmax(out.logits[0, P - 1:P - 1 + A].float(), -1).gather(1, answer_ids[0][:, None]).sum()
                lp.backward()
            H = self.m.n_heads; res = np.zeros((len(self.acts), H), np.float32)
            for l, x in self.acts.items():
                g = (x.grad[0, lo:].float() * x[0, lo:].detach().float())            # (T', H*D)
                res[l] = g.view(g.shape[0], H, -1).sum((0, 2)).cpu().numpy()
            return res, float(lp.detach())
        finally:
            self.on = False; self.acts = {}; self.m.model.zero_grad(set_to_none=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); a = ap.parse_args()
    m = GenericModel("qwen3_vl_instruct"); G = Grad(m)
    for corpus in ("comics", "coco"):
        strips = json.loads((STRIPS / corpus / "strips.json").read_text())[: a.n]
        for q in ("ordinal", "referring"):
            d = OUT / "per_strip" / f"{corpus}_{q}"; d.mkdir(parents=True, exist_ok=True)
            for i, s in enumerate(strips):
                f = d / f"strip_{i:05d}.npy"
                if f.exists() or not claim(f"{corpus}_{q}_{i}"): continue
                img = Image.open(STRIPS / corpus / Path(s["image_path"]).name).convert("RGB")
                prompt = ordinal_prompt(s["target_panel"] + 1) if q == "ordinal" else s["query"]
                inp = m.inputs(img, prompt); s0, s1 = mf.find_image_token_range(m.family, inp, m.processor)
                with torch.no_grad():
                    seq = run_generation(model=m.model, inputs=inp, max_new_tokens=16)
                ans = seq[:, inp["input_ids"].shape[1]:]
                if ans.shape[1] == 0: continue
                sc, lp = G.score(inp, ans, s1); np.save(f, sc)
                (d / f"strip_{i:05d}.json").write_text(json.dumps({"answer": m.processor.tokenizer.decode(ans[0]), "logp": lp, "prompt": prompt}))
                torch.cuda.empty_cache()
                if i % 25 == 0: log(f"{corpus}_{q} strip {i}")
    for corpus in ("comics", "coco"):
        for q in ("ordinal", "referring"):
            fs = sorted((OUT / "per_strip" / f"{corpus}_{q}").glob("strip_*.npy"))
            if len(fs) >= a.n * 0.95:
                np.save(OUT / f"{corpus}_{q}_grad.npy", np.mean([np.load(f) for f in fs], 0)); log(f"saved {corpus}_{q}_grad ({len(fs)} strips)")
    log("E16_DISC_DONE")


if __name__ == "__main__":
    main()
