"""G2 collect for gridkit models (Gemma-4-E4B, LLaVA-1.5-7B).
halves: per setting the item-mean normalised RSC (beta 3) and RKC of S (top-k), A (odd ranks), B (even ranks) and 5 random 50/50 splits
P_r/Q_r of S. Redundancy index RI = score(S) - score(A) - score(B); RI_rand = mean_r [score(S) - score(P_r) - score(Q_r)]. RI > 0: each half
alone does less than its share of the full group (the halves back each other up); RI < 0: the halves add up to more than the group.
ksweep (LLaVA): S at k in {4, 16, 45, 89} against 5 layer-matched random groups.
Scores are in probability units (gridkit cers_p / ncs_p, no ceiling division): the G2 items are the first test items by id, and only
30 of them have stored ceilings. The unit-free share (A + B) / S is the headline.
Env: GRIDKIT_RESULTS=<results of the model> GRIDKIT_DATA=logs/e24/grid_data PYTHONPATH=<vis-head-grid>.
Usage: python collect_g2_gridkit.py <model> <logs/g2> <out dir>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from gridkit import config, screen as S, split as SP, metrics as M, headsets_io as HI

MODEL, L, O = sys.argv[1], Path(sys.argv[2]) / sys.argv[1], Path(sys.argv[3])
CFG = {"gemma4_e4b_it": (30, 100), "llava_1_5_7b": (0, 50)}
items = S.load_clean(MODEL, "imagenet", config.DATA / "imagenet"); _, test = SP.split_items(items, CFG[MODEL][0], 10 ** 6)
test = test[: CFG[MODEL][1]]; by = {it["id"]: it for it in test}
DUMMY = {"cers_ceiling_p": 1.0, "cers_ceiling_logit": 1.0, "ncs_ceiling_p": 1.0, "ncs_ceiling_logit": 1.0}   # raw p units


def group_score(d):
    r, k, n = [], [], 0
    for f in sorted(d.glob("item_*.json")):
        iid = int(f.stem[5:])
        if iid not in by: continue
        s = M.item_scores(by[iid], json.loads(f.read_text()), DUMMY); r.append(s["cers_p"]); k.append(s["ncs_p"]); n += 1
    return (float(np.nanmean(r)), float(np.nanmean(k)), n) if n else (np.nan, np.nan, 0)


rows, krows = [], []
for s in HI.SETTINGS:
    h = L / s / "halves"
    if h.exists():
        g = {d.name: group_score(d) for d in h.iterdir() if d.is_dir()}
        if all(x in g and g[x][2] == CFG[MODEL][1] for x in ("S", "A", "B")) and all(g.get(f"{p}{i}", (0, 0, 0))[2] == CFG[MODEL][1] for p in "PQ" for i in range(5)):
            row = {"model": MODEL, "setting": HI.short(s), "n_items": g["S"][2]}
            for j, nm in ((0, "rsc"), (1, "rkc")):
                ri_r = [g["S"][j] - g[f"P{i}"][j] - g[f"Q{i}"][j] for i in range(5)]
                row.update({f"{nm}_S": g["S"][j], f"{nm}_A": g["A"][j], f"{nm}_B": g["B"][j], f"{nm}_half_rand_mean": float(np.mean([g[f"{p}{i}"][j] for p in "PQ" for i in range(5)])),
                            f"{nm}_RI": g["S"][j] - g["A"][j] - g["B"][j], f"{nm}_share_AB": (g["A"][j] + g["B"][j]) / g["S"][j],
                            f"{nm}_share_rand": [round((g[f"P{i}"][j] + g[f"Q{i}"][j]) / g["S"][j], 3) for i in range(5)], f"{nm}_RI_rand_mean": float(np.mean(ri_r)), f"{nm}_RI_rand_min": float(np.min(ri_r)), f"{nm}_RI_rand_max": float(np.max(ri_r))})
            rows.append(row)
    k = L / s / "ksweep"
    if k.exists():
        g = {d.name: group_score(d) for d in k.iterdir() if d.is_dir()}
        for kk in (4, 16, 45, 89):
            if f"k{kk:03d}_S" not in g or g[f"k{kk:03d}_S"][2] < CFG[MODEL][1]: continue
            rnd = [g[f"k{kk:03d}_rand{i}"] for i in range(5) if g.get(f"k{kk:03d}_rand{i}", (0, 0, 0))[2] == CFG[MODEL][1]]
            row = {"model": MODEL, "setting": HI.short(s), "k": kk, "R": len(rnd)}
            for j, nm in ((0, "rsc"), (1, "rkc")):
                row[f"{nm}_S"] = g[f"k{kk:03d}_S"][j]
                if rnd: row[f"{nm}_rand_mean"] = float(np.mean([x[j] for x in rnd])); row[f"{nm}_rand_max"] = float(np.max([x[j] for x in rnd]))
            krows.append(row)
pd.set_option("display.width", 250)
if rows:
    d = pd.DataFrame(rows); d.to_csv(O / f"G2_halves_{MODEL}.csv", index=False); print(d.round(3).to_string(index=False))
if krows:
    d = pd.DataFrame(krows); d.to_csv(O / f"G2_ksweep_{MODEL}.csv", index=False); print(d.round(3).to_string(index=False))
