"""G5 collect: positive control for the GatedDeltaNet write-gate edit (Qwen3.5-9B).
Text recall: RKC_text(G) = mean_r [ mean_{j != asked} P(c | hide fact j) - P(c | hide asked fact) ], per item; the same contrast with the
fact replaced in the input gives the ceiling; fraction = mean RKC / mean ceiling. Grids: RKC of the target cell (v3_lib scores, item
ceilings from the E6b bounds). Writes icml2027/out/G5_summary.csv. Usage: python collect_g5.py <logs/g5> <logs/e6b> <out dir>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
L = Path(sys.argv[1]); E6 = Path(sys.argv[2]); O = Path(sys.argv[3])
GROUPS = ["delta_all", "softmax_all", "all"]
rows = []
for cond in ("near", "far"):
    per = {g: [] for g in GROUPS + ["ceiling"]}; base = []
    for f in sorted((L / "text" / cond).glob("item_*.json")):
        d = json.loads(f.read_text()); asked = None
        for r in d["rotations"]:
            base.append(r["base"])
        # the asked fact is the one whose input deletion lowers P(c) most (by construction: index it["ask"]); recover from ceiling
        ask = int(np.argmin(np.mean([r["ceiling_hide"] for r in d["rotations"]], 0)))
        for g, key in [(g, g) for g in GROUPS] + [("ceiling", "ceiling_hide")]:
            v = [np.mean([r[key][j] for j in range(4) if j != ask]) - r[key][ask] for r in d["rotations"]]
            per[g].append(float(np.mean(v)))
    ce = np.mean(per["ceiling"])
    for g in GROUPS:
        x = np.array(per[g]); rows.append({"task": f"text_{cond}", "group": g, "n": len(x), "RKC": x.mean(), "ceiling": ce, "fraction_of_ceiling": x.mean() / ce,
                                           "ci_lo": np.percentile([np.random.default_rng(i).choice(x, len(x)).mean() for i in range(1000)], 2.5),
                                           "ci_hi": np.percentile([np.random.default_rng(i).choice(x, len(x)).mean() for i in range(1000)], 97.5), "base_p": float(np.mean(base))})
# grids
pool = {g["id"]: g for g in json.loads((V.DATA / "pool_v3.json").read_text())}
for g in GROUPS:
    v = []
    for f in sorted((L / "grid" / g).glob("item_*.json")):
        iid = int(f.stem[5:]); P = pool[iid]
        for ver in ("v2", "v3"):
            sf = E6 / "screen" / f"grid_{iid:05d}_{ver}.json"
            if not sf.exists(): continue
            s = json.loads(sf.read_text())
            if s["full"] >= 0.9 and s["target_grayed"] <= 0.4 and s["gray_image"] <= 0.4:
                it = {"id": iid, "paths": P["paths"], "cell_names": P["cell_names"], "target_cell": P["target_cell"], "target": P["cell_names"][P["target_cell"]],
                      "absent": P[f"absent_{ver}"], "option_set": ver, "distractor_cell": P["cell_of_letter"][P["distractor_letter"]]}; break
        ce = V.item_ceilings(it, json.loads((E6 / "bounds" / f"item_{iid:05d}.json").read_text()))
        v.append(V.ncs_scores(it, json.loads(f.read_text()), ce)["ncs_norm"])
    x = np.array(v); rows.append({"task": "grid", "group": g, "n": len(x), "RKC": float(np.nanmean(x)), "ceiling": 1.0, "fraction_of_ceiling": float(np.nanmean(x)),
                                  "ci_lo": np.nan, "ci_hi": np.nan, "base_p": np.nan})
d = pd.DataFrame(rows); d.to_csv(O / "G5_summary.csv", index=False); pd.set_option("display.width", 200); print(d.round(3).to_string(index=False))
