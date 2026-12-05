"""E16 collect: gradient x activation head groups (top-100 of 4 settings) vs 20 layer-matched random groups, 199 items, RKC + RSC;
overlap with the paper's attention-based groups of the same corpus/question. Writes icml2027/out/E16_summary.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
L = R / "logs/p1_grid/e16"; O = R / "icml2027/out"
items = V.load_items(); ceil = {it["id"]: V.item_ceilings(it, json.loads((V.ROOT / "bounds" / f"item_{it['id']:05d}.json").read_text())) for it in items}
def sc(g):
    k = [V.ncs_scores(it, json.loads((g / "hide" / f"item_{it['id']:05d}.json").read_text()), ceil[it["id"]])["ncs_norm"] for it in items if (g / "hide" / f"item_{it['id']:05d}.json").exists()]
    c = [V.cers_scores(it, json.loads((g / "steer_beta3" / f"item_{it['id']:05d}.json").read_text()), ceil[it["id"]])["cers_norm"] for it in items if (g / "steer_beta3" / f"item_{it['id']:05d}.json").exists()]
    return np.nanmean(k), np.nanmean(c), len(k)
out = []
for sd in sorted(x for x in L.iterdir() if x.is_dir()):
    _, corpus, q = sd.name.split("_"); grp = json.loads((sd / "groups.json").read_text()); S = sc(sd / "S"); rr = [sc(sd / f"rand{i:03d}") for i in range(20)]
    o = {"setting": sd.name, "n_items": S[2], "RKC_S": S[0], "RKC_rand_mean": np.mean([x[0] for x in rr]), "RKC_rand_max": np.max([x[0] for x in rr]), "RKC_p": (sum(x[0] >= S[0] for x in rr) + 1) / 21,
         "RSC_S": S[1], "RSC_rand_mean": np.mean([x[1] for x in rr]), "RSC_rand_max": np.max([x[1] for x in rr]), "RSC_p": (sum(x[1] >= S[1] for x in rr) + 1) / 21}
    Sg = set(map(tuple, grp["S"]))
    for src in ("last", "out", "qspan"):
        main = set(map(tuple, json.loads((V.EVAL600 / f"{corpus}_{q}_{src}" / "k0100" / "heads.json").read_text())["real"])); o[f"overlap_{src}"] = len(Sg & main)
    out.append(o)
d = pd.DataFrame(out); d.to_csv(O / "E16_summary.csv", index=False); print(d.round(3).T.to_string())
