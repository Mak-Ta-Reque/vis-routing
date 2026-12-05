"""E8: does 'at beta=1e4 the edit, not the heads, decides the result' hold on another model family?
Gemma-4 (or any gridkit model), test split of a dataset, 4 settings, S + R random head-sets (gridkit head-set files, read only),
steering versions V0 (+beta cell j / -beta others; gridkit default), V2 (+beta only), V3 (-beta on the other cells only), betas 3 and 1e4.
Same record layout as gridkit.evaluate.eval_item['steer_to_cell'] so gridkit.metrics can score it. Writes only to --out."""
import os, sys, json, time, argparse
from pathlib import Path
from gridkit import config, screen as S, split as SP, headsets_io as HI
from gridkit.grids import cells
from gridkit.evaluate import item_tiles
from gridkit.models.generic import GenericModel
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--dataset", default="coco"); ap.add_argument("--n-dev", type=int, default=30); ap.add_argument("--n-test", type=int, default=80)
ap.add_argument("--settings", required=True); ap.add_argument("--k", type=int, required=True); ap.add_argument("--R", type=int, default=10)
ap.add_argument("--betas", default="3,10000"); ap.add_argument("--versions", default="V0,V3"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", required=True); a = ap.parse_args()
items = S.load_clean(a.model, a.dataset, config.DATA / a.dataset); dev, test = SP.split_items(items, a.n_dev, a.n_test); use = test[:a.limit] if a.limit else test
m = GenericModel(a.model, device="cuda:0"); t0 = time.time(); tiles = {it["id"]: item_tiles(it, config.DATA / a.dataset) for it in use}
print(f"{a.model} {a.dataset}: {len(use)} test items", flush=True)
for setting in a.settings.split(","):
    real, rnd = HI.load(a.model, setting, a.k, a.R); sets = [("S", real)] + [(f"rand{i:03d}", r) for i, r in enumerate(rnd[:a.R])]
    for name, heads in sets:
        hbl = m.hbl(heads)
        for b in [float(x) for x in a.betas.split(",")]:
            for v in a.versions.split(","):
                f = Path(a.out) / a.model / a.dataset / setting / f"beta{int(b)}" / v / f"{name}.json"
                if f.exists(): continue
                rec = {"beta": b, "version": v, "k": len(heads), "items": {}}
                for it in use:
                    img = cells.compose(tiles[it["id"]]); rots = []
                    for r in range(4):
                        co = cells.cers_options(it["labels"], r); inp = m.inputs(img, cells.cers_prompt(co)); pos, _, _ = m.cell_positions(inp); steer = []
                        for j in range(4):
                            others = [x for i in range(4) if i != j for x in pos[i]]
                            sup, boo = {"V0": (others, pos[j]), "V2": ([], pos[j]), "V3": (others, [])}[v]
                            steer.append(m.readout(inp, hbl, sup=sup, boo=boo, beta=b))
                        rots.append({"rotation": r, "cers_options": co, "steer_to_cell": steer})
                    rec["items"][str(it["id"])] = {"steer": {"beta": b, "rotations": rots}}
                f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); tmp.rename(f)
        print(f"{time.strftime('%H:%M:%S')} {HI.short(setting)} {name} done ({time.time()-t0:.0f}s)", flush=True)
print("ALL_DONE", flush=True)
