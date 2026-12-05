"""Smoke test: one grid per benchmark through the screen, the bounds and one steer+hide pass with the cm-ref-qsp head group."""
import json, os, sys, time
sys.argv = sys.argv[:1]
import run as E
from gridkit import headsets_io as HI, metrics as MT
MK, K = os.environ.get("E11_MODEL", "qwen3_vl_instruct"), int(os.environ.get("E11_K", "100"))   # Gemma-4: gemma4_e4b_it, k=29
m = E.G.GenericModel(MK, device="cuda:0")
real, rnd = HI.load(MK, "comics_referring_qspan", K, 2)
inp = m.inputs(E.C.compose([E.C.gray_tile()] * 4), E.rsc_prompt(["a", "b", "c", "d"])); pos, s0, s1 = m.cell_positions(inp)
print("image tokens", s1 - s0, "per cell", [len(p) for p in pos], flush=True)
for b in E.BENCHES:
    pool = json.loads((E.DATA / b / "pool.json").read_text())
    for g in pool[:int(os.environ.get("E11_SMOKE_N", "2"))]:
        t = time.time(); tl = E.tiles_of(b, g); sc = E.screen_grid(m, g, tl)["summary"]; ts = time.time() - t
        t = time.time(); bd = E.bounds(m, g, tl); S = E.eval_item(m, g, tl, real, 3.0); Rr = E.eval_item(m, g, tl, rnd[0], 3.0); te = time.time() - t
        ce = MT.item_ceilings(g, bd); a = MT.item_scores(g, S, ce); r = MT.item_scores(g, Rr, ce)
        print(f"{b:12s} id={g['id']} screen={ {k: round(v, 2) if isinstance(v, float) else v for k, v in sc.items()} } ({ts:.0f}s) "
              f"ceil rsc={ce['cers_ceiling_p']:.2f} rkc={ce['ncs_ceiling_p']:.2f} | S rsc={a['cers_p']:.2f} rkc={a['ncs_p']:.2f} | rand rsc={r['cers_p']:.2f} rkc={r['ncs_p']:.2f} ({te:.0f}s)", flush=True)
