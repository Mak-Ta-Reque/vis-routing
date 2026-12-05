"""E20 collect: region-free image-attention groups (top-100 by total image attention at the question words) vs 20 layer-matched random
groups, 199 items, RKC + RSC (beta 3); compared with the paper's referring question-word groups. Writes icml2027/out/E20_summary.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
L = R / "logs/p0_grid/e20"; O = R / "icml2027/out"
items = V.load_items(); ceil = {it["id"]: V.item_ceilings(it, json.loads((V.ROOT / "bounds" / f"item_{it['id']:05d}.json").read_text())) for it in items}
def sc(hd, sd):
    k = [V.ncs_scores(it, json.loads((hd / f"item_{it['id']:05d}.json").read_text()), ceil[it["id"]])["ncs_norm"] for it in items if (hd / f"item_{it['id']:05d}.json").exists()]
    c = [V.cers_scores(it, json.loads((sd / f"item_{it['id']:05d}.json").read_text()), ceil[it["id"]])["cers_norm"] for it in items if (sd / f"item_{it['id']:05d}.json").exists()]
    return np.nanmean(k), np.nanmean(c), len(k)
out = []
for corpus, ref in (("comics", "comics_referring_qspan"), ("coco", "coco_referring_qspan")):
    s = L / f"e20_{corpus}"; h = json.loads((s / "heads.json").read_text())
    S = sc(s / "hide" / "S", s / "steer_beta3" / "S"); rr = [sc(s / "hide" / f"rand{i:03d}", s / "steer_beta3" / f"rand{i:03d}") for i in range(20)]
    P = sc(V.EVAL600 / ref / "k0100" / "hide" / "S", V.EVAL600 / ref / "k0100" / "steer_beta3" / "S")
    main = set(map(tuple, json.loads((V.EVAL600 / ref / "k0100" / "heads.json").read_text())["real"]))
    out.append({"corpus": corpus, "n_items": S[2], "RKC_S": S[0], "RKC_rand_mean": np.mean([x[0] for x in rr]), "RKC_rand_max": np.max([x[0] for x in rr]),
                "RKC_p": (sum(x[0] >= S[0] for x in rr) + 1) / 21, "RSC_S": S[1], "RSC_rand_mean": np.mean([x[1] for x in rr]), "RSC_rand_max": np.max([x[1] for x in rr]),
                "RSC_p": (sum(x[1] >= S[1] for x in rr) + 1) / 21, "paper_ref_qsp_RKC": P[0], "paper_ref_qsp_RSC": P[1],
                "overlap_with_ref_qsp": len(set(map(tuple, h["real"])) & main)})
o = pd.DataFrame(out); o.to_csv(O / "E20_summary.csv", index=False); print(o.round(3).T.to_string())
