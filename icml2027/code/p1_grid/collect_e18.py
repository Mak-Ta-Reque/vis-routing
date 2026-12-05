"""E18 collect: (dip) RKC per group for the 4 question-word settings, all 199 items; leave-one-out effects; attention of ranks 41-50
on the cells. (cm-ord-last) RSC of top-5 / top-20 vs 10 random each, 100 items. Writes icml2027/out/E18_*.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
L = R / "logs/p1_grid"; O = R / "icml2027/out"
items = {it["id"]: it for it in V.load_items()}; ceil = {i: V.item_ceilings(it, json.loads((V.ROOT / "bounds" / f"item_{i:05d}.json").read_text())) for i, it in items.items()}
rows = []
for sd in sorted((L / "e18dip").iterdir()):
    if not sd.is_dir(): continue
    for g in sorted(x for x in sd.iterdir() if (x / "hide").exists()):
        v = [V.ncs_scores(items[int(f.stem[5:])], json.loads(f.read_text()), ceil[int(f.stem[5:])])["ncs_norm"] for f in sorted((g / "hide").glob("item_*.json"))]
        rows.append({"setting": sd.name, "group": g.name, "n": len(v), "RKC": float(np.nanmean(v))})
d = pd.DataFrame(rows); d.to_csv(O / "E18_dip.csv", index=False)
p = d.pivot(index="group", columns="setting", values="RKC"); print(p.round(3).to_string())
for s in p.columns:
    t50 = p.loc["top50", s]; loo = {g: t50 - p.loc[g, s] for g in p.index if g.startswith("loo")}
    print(s, "top40 %.3f top50 %.3f top63 %.3f r41_50 alone %.3f | biggest LOO gains:" % (p.loc["top40", s], t50, p.loc["top63", s], p.loc["r41_50", s]),
          sorted(loo.items(), key=lambda x: x[1])[:3])
att = []
for sd in sorted((L / "e18dip").iterdir()):
    for f in sorted((sd / "attn_r41_50").glob("*.json")) if (sd / "attn_r41_50").exists() else []:
        for h in json.loads(f.read_text()):
            t = h["target_cell"]; att.append({"setting": sd.name, "head": tuple(h["head"]), "target": h["cells"][t], "others": sum(h["cells"]) - h["cells"][t], "image": h["image"]})
a = pd.DataFrame(att); a.groupby(["setting", "head"])[["target", "others", "image"]].mean().reset_index().to_csv(O / "E18_dip_attention.csv", index=False)
print(a.groupby("setting")[["target", "others", "image"]].mean().round(3))
rows = []
sd = L / "e18col" / "comics_ordinal_last"
for g in sorted(x for x in sd.iterdir() if (x / "steer_beta3").exists()):
    v = [V.cers_scores(items[int(f.stem[5:])], json.loads(f.read_text()), ceil[int(f.stem[5:])])["cers_norm"] for f in sorted((g / "steer_beta3").glob("item_*.json"))]
    rows.append({"group": g.name, "n": len(v), "RSC": float(np.nanmean(v))})
c = pd.DataFrame(rows); c.to_csv(O / "E18_cm_ord_last.csv", index=False)
for k in (5, 20):
    S = c[c.group == f"top{k}"].RSC.iloc[0]; r = c[c.group.str.startswith(f"top{k}_rand")].RSC
    print(f"cm-ord-last top{k}: RSC {S:.3f}; random mean {r.mean():.3f} max {r.max():.3f}; p = {((r >= S).sum() + 1) / (len(r) + 1):.3f}")
