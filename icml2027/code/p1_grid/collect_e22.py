"""E22 collect: 20 any-layer random groups (100 heads from all layers) vs the 20 layer-matched random groups of the main table (eval600
rand000-019) and S, first 100 items; RKC (knockout) and RSC (beta=3). Writes icml2027/out/E22_summary.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
L = R / "logs/p1_grid/e22"; O = R / "icml2027/out"
items = V.load_items()[:100]; ceil = {it["id"]: V.item_ceilings(it, json.loads((V.ROOT / "bounds" / f"item_{it['id']:05d}.json").read_text())) for it in items}
def score(hdir, sdir):
    k, c = [], []
    for it in items:
        fh, fs = hdir / f"item_{it['id']:05d}.json", sdir / f"item_{it['id']:05d}.json"
        if fh.exists(): k.append(V.ncs_scores(it, json.loads(fh.read_text()), ceil[it["id"]])["ncs_norm"])
        if fs.exists(): c.append(V.cers_scores(it, json.loads(fs.read_text()), ceil[it["id"]])["cers_norm"])
    return np.nanmean(k), np.nanmean(c), len(k), len(c)
rows = []
for sd in sorted(L.iterdir()):
    if not sd.is_dir(): continue
    base = V.EVAL600 / sd.name / "k0100"
    for kind, names, root in (("S", ["S"], base), ("layer-matched", [f"rand{i:03d}" for i in range(20)], base), ("any-layer", [f"anyrand{i:02d}" for i in range(20)], sd)):
        for n in names:
            k, c, nk, nc = score(root / ("hide" if root == base else n + "/hide") if root == base else root / n / "hide", root / "steer_beta3" / n if root == base else root / n / "steer_beta3") if root != base else score(base / "hide" / n, base / "steer_beta3" / n)
            rows.append({"setting": V.short(sd.name), "kind": kind, "set": n, "RKC": k, "RSC": c, "n_k": nk, "n_c": nc})
d = pd.DataFrame(rows); d.to_csv(O / "E22_per_set.csv", index=False)
g = d.groupby(["setting", "kind"]).agg(RKC_mean=("RKC", "mean"), RKC_sd=("RKC", "std"), RKC_max=("RKC", "max"), RSC_mean=("RSC", "mean"), RSC_sd=("RSC", "std"),
                                         RSC_min=("RSC", "min"), RSC_max=("RSC", "max"), n_items=("n_k", "min")).reset_index()
g.to_csv(O / "E22_summary.csv", index=False); pd.set_option("display.width", 200); print(g.round(3).to_string(index=False))
