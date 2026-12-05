"""E2: why random heads steer, with the grid score RSC (v3 pipeline). For each setting, beta in {3, 1e4}, version V0-V3, head-sets S + rand000..rand009,
first N screened items. Output per (setting, beta, version, set, item): same JSON as v3_lib.eval_steer (so v3_lib.cers_scores reads it).
V0 = original edit (+beta on cell j, -beta on the other cells; additive mask hook). V2 = boost only. V3 = suppress only.
V1 = text-preserving redirect (textpreserve.py): inside the image block of each steered head the bias moves attention to cell j, but the head keeps its
unsteered total image mass and every non-image weight. Also: attention mass of steered heads on text (first 10 items, S and rand000)."""
import os, sys, time, json, argparse
from pathlib import Path
REPO = Path(os.environ.get("VIS_HEAD_REPO", "/mnt/abka03/Projects/vis-head")); sys.path.insert(0, str(REPO / "experiments" / "73_clean_v3")); sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch, v3_lib as V, textpreserve as TP
import vis_head.steering as ST
import transformers.models.qwen3_vl.modeling_qwen3_vl as QM
ap = argparse.ArgumentParser(); ap.add_argument("--settings", required=True); ap.add_argument("--n-items", type=int, default=100); ap.add_argument("--R", type=int, default=10)
ap.add_argument("--betas", default="3,10000"); ap.add_argument("--versions", default="V0,V1,V2,V3"); ap.add_argument("--mass-items", type=int, default=10); a = ap.parse_args()
OUT = Path(os.environ.get("E2_OUT", REPO / "icml2027" / "out" / "E2"))
items = V.load_items()[:a.n_items]; M = V.K.Model(); TP.install(QM); CG = V.CG; t0 = time.time()
def log(m): print(f"{time.strftime('%H:%M:%S')} {m} ({time.time()-t0:.0f}s)", flush=True)

def readout_v(inp, hbl, cells, s0, s1, j, beta, version):
    others = [t for i in range(4) if i != j for t in cells[i]]
    if version == "V1":
        b = torch.zeros(s1 - s0, dtype=torch.float32, device=M.device)
        b[torch.tensor(others, device=M.device) - s0] = -float(beta); b[torch.tensor(cells[j], device=M.device) - s0] = float(beta)
        for l, hh in hbl.items():
            TP.TEXT_PRESERVE[id(ST._lm_layers(M.model)[int(l)].self_attn)] = {"heads": torch.tensor(hh, dtype=torch.long, device=M.device), "img": (s0, s1), "b": b}
        try: return M.readout(inp, None)
        finally: TP.TEXT_PRESERVE.clear()
    sup, boo = {"V0": (others, cells[j]), "V2": ([], cells[j]), "V3": (others, [])}[version]
    CG.BETA = float(beta)
    try: return M.readout(inp, hbl, sup=sup, boo=boo)
    finally: CG.BETA = float(CG.DEFAULT_SWAP_BIAS)

def eval_item(it, heads, beta, version):
    hbl = M.hbl(heads); img = V.grid(it); rots = []
    for r in range(4):
        co = V.cers_options(it, r); inp = M.inputs(img, V.cers_prompt(co)); cells, s0, s1 = M.cell_positions(inp)
        rots.append({"rotation": r, "cers_options": co, "steer_to_cell": [readout_v(inp, hbl, cells, s0, s1, j, beta, version) for j in range(4)]})
    return {"beta": beta, "version": version, "n_heads": len(heads), "rotations": rots}

# self-test: V1 and V0 at beta=0 must equal the unsteered readout
it = items[0]; S0 = V.sweep_sets(a.settings.split(",")[0], 100, 1)[0][1]; h = M.hbl(S0); inp = M.inputs(V.grid(it), V.cers_prompt(V.cers_options(it, 0))); cells, s0, s1 = M.cell_positions(inp)
base = np.array(M.readout(inp, None)["p"]); d1 = np.abs(np.array(readout_v(inp, h, cells, s0, s1, 0, 0.0, "V1")["p"]) - base).max(); d0 = np.abs(np.array(readout_v(inp, h, cells, s0, s1, 0, 0.0, "V0")["p"]) - base).max()
log(f"SELFTEST max|p(V1,beta=0)-p(unsteered)|={d1:.2e}  max|p(V0,beta=0)-p(unsteered)|={d0:.2e}")
OUT.mkdir(parents=True, exist_ok=True); json.dump({"V1_beta0": float(d1), "V0_beta0": float(d0)}, open(OUT / f"selftest_{a.settings.split(',')[0]}.json", "w"))

for setting in a.settings.split(","):
    for name, heads in V.sweep_sets(setting, 100, a.R):
        for beta in [float(x) for x in a.betas.split(",")]:
            for version in a.versions.split(","):
                d = OUT / setting / f"beta{int(beta)}" / version / name
                for it in items:
                    f = d / f"item_{it['id']:05d}.json"
                    if not f.exists(): V.K.jdump(eval_item(it, heads, beta, version), f)
        log(f"{setting} {name} done")
    # attention mass on text of the steered heads (last row and all rows), first mass-items items, S and rand000, target = cell 0 of rotation 0
    mf = OUT / setting / "attn_mass.json"
    if not mf.exists():
        rows = []
        for name, heads in V.sweep_sets(setting, 100, 1):
            hbl = M.hbl(heads)
            for beta in [float(x) for x in a.betas.split(",")]:
                for version in ["none"] + a.versions.split(","):
                    acc = []
                    for it in items[:a.mass_items]:
                        inp = M.inputs(V.grid(it), V.cers_prompt(V.cers_options(it, 0))); cells, s0, s1 = M.cell_positions(inp); j = 0
                        others = [t for i in range(4) if i != j for t in cells[i]]; handles = []
                        if version == "V1":
                            b = torch.zeros(s1 - s0, dtype=torch.float32, device=M.device); b[torch.tensor(others, device=M.device) - s0] = -beta; b[torch.tensor(cells[j], device=M.device) - s0] = beta
                            for l, hh in hbl.items(): TP.TEXT_PRESERVE[id(ST._lm_layers(M.model)[int(l)].self_attn)] = {"heads": torch.tensor(hh, dtype=torch.long, device=M.device), "img": (s0, s1), "b": b}
                        elif version != "none":
                            sup, boo = {"V0": (others, cells[j]), "V2": ([], cells[j]), "V3": (others, [])}[version]; CG.BETA = beta
                            handles = CG.register_mask_hooks(M.model, {l: M._hook(hh, list(sup), list(boo), max(list(sup) + list(boo)) + 1) for l, hh in hbl.items()})
                        try:
                            with torch.no_grad(): out = M.model(**inp, use_cache=False, output_attentions=True, return_dict=True)
                        finally:
                            CG.remove_handles(handles); TP.TEXT_PRESERVE.clear(); CG.BETA = float(CG.DEFAULT_SWAP_BIAS)
                        L = out.attentions[0].shape[-1]; img = torch.zeros(L, dtype=torch.bool, device=M.device); img[s0:s1] = True
                        tl, ta = [], []
                        for l, hh in hbl.items():
                            w = out.attentions[int(l)][0][torch.tensor(hh, device=M.device)].float(); tl.append(w[:, -1, ~img].sum(-1).mean().item()); ta.append(w[..., ~img].sum(-1).mean().item())
                        acc.append((np.mean(tl), np.mean(ta))); del out
                    rows.append({"set": name, "beta": beta, "version": version, "text_mass_last_row": float(np.mean([x[0] for x in acc])), "text_mass_all_rows": float(np.mean([x[1] for x in acc])), "n_items": len(acc)})
        json.dump(rows, open(mf, "w"), indent=1); log(f"{setting} attention mass done")
print("ALL_DONE", flush=True)
