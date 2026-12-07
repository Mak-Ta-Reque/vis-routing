"""G2 collect (Qwen3-VL-8B, CPU): redundancy between the heads of a top-100 group, 12 settings, first 100 main items.
Per group the item-mean normalised RKC (knockout) and RSC (steering, beta 3), as in the main table. For S (top-100), A (odd ranks),
B (even ranks) and 5 random 50/50 splits P_r/Q_r of S:
  share(A,B) = (score(A) + score(B)) / score(S)   ~1: the halves add up (independent heads); < 1: each half alone does less than its
  share, the full group is needed (heads back each other up); > 1: either half alone already does most of it (overlap).
  RI = score(S) - score(A) - score(B); the same for the random splits. 95% CIs: bootstrap over items (2000 draws).
Writes icml2027/out/G2_halves_qwen.csv. Usage: python collect_g2_qwen.py <logs/g2> <out dir>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
L = Path(sys.argv[1]) / "qwen"; O = Path(sys.argv[2])
items = V.load_items()[:100]
ceil = {it["id"]: V.item_ceilings(it, json.loads((V.ROOT / "bounds" / f"item_{it['id']:05d}.json").read_text())) for it in items}
GROUPS = ["S", "A", "B"] + [f"{p}{i}" for i in range(5) for p in "PQ"]
rows = []
for s in V.SETTINGS:
    X = {}                                                     # (group, score) -> per-item vector
    for g in GROUPS:
        k, r = [], []
        for it in items:
            iid = it["id"]
            k.append(V.ncs_scores(it, json.loads((L / s / g / "hide" / f"item_{iid:05d}.json").read_text()), ceil[iid])["ncs_norm"])
            r.append(V.cers_scores(it, json.loads((L / s / g / "steer_beta3" / f"item_{iid:05d}.json").read_text()), ceil[iid])["cers_norm"])
        X[g, "rkc"], X[g, "rsc"] = np.array(k), np.array(r)
    row = {"setting": V.short(s), "n_items": len(items)}
    rng = np.random.default_rng(0); boot = [rng.integers(0, len(items), len(items)) for _ in range(2000)]
    for sc in ("rkc", "rsc"):
        m = {g: np.nanmean(X[g, sc]) for g in GROUPS}
        sh = lambda a, b, idx=slice(None): (np.nanmean(X[a, sc][idx]) + np.nanmean(X[b, sc][idx])) / np.nanmean(X["S", sc][idx])
        shr = [sh(f"P{i}", f"Q{i}") for i in range(5)]
        bab = [sh("A", "B", b) for b in boot]; brd = [np.mean([sh(f"P{i}", f"Q{i}", b) for i in range(5)]) for b in boot[:500]]
        row.update({f"{sc}_S": m["S"], f"{sc}_A": m["A"], f"{sc}_B": m["B"], f"{sc}_half_rand_mean": np.mean([m[f"{p}{i}"] for p in "PQ" for i in range(5)]),
                    f"{sc}_share_AB": sh("A", "B"), f"{sc}_share_AB_lo": np.percentile(bab, 2.5), f"{sc}_share_AB_hi": np.percentile(bab, 97.5),
                    f"{sc}_share_rand_mean": np.mean(shr), f"{sc}_share_rand_min": np.min(shr), f"{sc}_share_rand_max": np.max(shr),
                    f"{sc}_share_rand_lo": np.percentile(brd, 2.5), f"{sc}_share_rand_hi": np.percentile(brd, 97.5),
                    f"{sc}_RI": m["S"] - m["A"] - m["B"], f"{sc}_RI_rand_mean": np.mean([m["S"] - m[f"P{i}"] - m[f"Q{i}"] for i in range(5)])})
    rows.append(row)
d = pd.DataFrame(rows); d["source"] = d.setting.str.split("-").str[-1]; d.to_csv(O / "G2_halves_qwen.csv", index=False)
pd.set_option("display.width", 250)
for sc in ("rkc", "rsc"):
    print(d[["setting"] + [c for c in d.columns if c.startswith(sc + "_") and "RI" not in c]].round(3).to_string(index=False))
print(d.groupby("source")[[c for c in d.columns if "share" in c and ("_AB" in c or "rand_mean" in c) and "lo" not in c and "hi" not in c]].mean().round(3))
