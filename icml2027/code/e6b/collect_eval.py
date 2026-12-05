"""E6b eval collect: RKC / RSC (100 Qwen3.5-screened grids) for hybrid top-78 groups (8 settings, 20 random) and, for cm/co-ref-qsp,
DeltaNet-only top-78 and full-attention-only top-11 (10 random each); composition of each group. Writes icml2027/out/E6b_eval.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
L = R / "logs/e6b"; O = R / "icml2027/out"; FULL = {3, 7, 11, 15, 19, 23, 27, 31}
pool = json.loads((V.DATA / "pool_v3.json").read_text()); items = []
for g in pool:
    for ver in ("v2", "v3"):
        f = L / "screen" / f"grid_{g['id']:05d}_{ver}.json"
        if not f.exists(): continue
        s = json.loads(f.read_text())
        if s["full"] >= 0.9 and s["target_grayed"] <= 0.4 and s["gray_image"] <= 0.4:
            items.append({"id": g["id"], "paths": g["paths"], "cell_names": g["cell_names"], "target_cell": g["target_cell"], "target": g["cell_names"][g["target_cell"]],
                          "absent": g[f"absent_{ver}"], "option_set": ver, "distractor_cell": g["cell_of_letter"][g["distractor_letter"]]}); break
print(len(items), "clean grids"); items = items[:100]
ceil = {it["id"]: V.item_ceilings(it, json.loads((L / "bounds" / f"item_{it['id']:05d}.json").read_text())) for it in items}
G = json.loads((L / "groups.json").read_text())
def sc(base, name):
    k = [V.ncs_scores(it, json.loads((base / name / "hide" / f"item_{it['id']:05d}.json").read_text()), ceil[it["id"]])["ncs_norm"] for it in items if (base / name / "hide" / f"item_{it['id']:05d}.json").exists()]
    c = [V.cers_scores(it, json.loads((base / name / "steer_beta3" / f"item_{it['id']:05d}.json").read_text()), ceil[it["id"]])["cers_norm"] for it in items if (base / name / "steer_beta3" / f"item_{it['id']:05d}.json").exists()]
    return (np.nanmean(k) if k else np.nan), (np.nanmean(c) if c else np.nan), len(k)
rows = []
for key, gs in G.items():
    base = L / "eval" / key.replace("|", "__"); st, kd = key.split("|")
    S = sc(base, "S"); rr = [sc(base, n) for n in gs if n != "S"]; rr = [x for x in rr if x[2] == len(items)]
    rk = [x[0] for x in rr]; rs = [x[1] for x in rr]
    rows.append({"setting": V.short(st), "kind": kd, "k": len(gs["S"]), "n_delta": sum(l not in FULL for l, _ in gs["S"]), "n_items": S[2], "R_done": len(rr),
                 "RKC_S": S[0], "RKC_rand_mean": np.mean(rk) if rk else np.nan, "RKC_rand_max": np.max(rk) if rk else np.nan, "RKC_p": (sum(v >= S[0] for v in rk) + 1) / (len(rk) + 1),
                 "RSC_S": S[1], "RSC_rand_mean": np.mean(rs) if rs else np.nan, "RSC_rand_max": np.max(rs) if rs else np.nan, "RSC_p": (sum(v >= S[1] for v in rs) + 1) / (len(rs) + 1)})
d = pd.DataFrame(rows); d.to_csv(O / "E6b_eval.csv", index=False); pd.set_option("display.width", 230); print(d.round(3).to_string(index=False))
