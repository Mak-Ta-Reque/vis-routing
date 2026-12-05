"""E1 analysis: RSC (fraction of ceiling, v3_lib.cers_scores 'cers_norm') of S and 10 random sets, first 100 items, beta 1,3,10,100,1e4 (3 and 1e4 from the main run).
Rank p over R=10: one-sided (b+1)/(R+1); two-sided = min(1, 2*min tail). No Holm claim (R=10, decided in PLAN.md)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
REPO = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(REPO / "experiments" / "73_clean_v3")); sys.path.insert(0, str(REPO))
import v3_lib as V
items = V.load_items()[:100]; BETAS = [1, 3, 10, 100, 10000]
C, _ = V.collect_sweep(items, V.SETTINGS, 100, BETAS, [], 10)
C.to_csv(REPO / "icml2027/out/E1_per_item.csv.gz", index=False, compression="gzip")
rows = []
for (s, b), g in C.groupby(["setting", "strength"]):
    m = g.groupby("set").cers_norm.mean(); n_items = g.groupby("set").item.nunique()
    if "S" not in m: continue
    S = m["S"]; r = m.drop("S"); R = len(r)
    up = (1 + (r >= S).sum()) / (R + 1); lo = (1 + (r <= S).sum()) / (R + 1)
    rows.append(dict(setting=V.short(s) if hasattr(V, "short") else s, beta=int(b), n_items=int(n_items.min()), R=R, S=S, rand_mean=r.mean(), rand_sd=r.std(ddof=1), rand_min=r.min(), rand_max=r.max(),
                     n_random_ge_S=int((r >= S).sum()), p_one_sided=up, p_two_sided=min(1, 2 * min(up, lo)), collapse_rate=g.collapse_rate.mean()))
T = pd.DataFrame(rows).sort_values(["beta", "setting"]); T.to_csv(REPO / "icml2027/out/E1_summary.csv", index=False)
pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
print("\nsets above all random sets, by beta:", T.groupby("beta").apply(lambda g: f"{int((g.n_random_ge_S==0).sum())}/{len(g)}").to_dict())
print("mean random SD by beta:", T.groupby("beta").rand_sd.mean().round(3).to_dict())
