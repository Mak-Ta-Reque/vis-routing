"""E2 analysis: RSC (fraction of ceiling) per version V0-V3, beta 3 and 1e4, 4 settings, S vs 10 random sets, first 100 items; text attention kept (attn_mass.json)."""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
REPO = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(REPO / "experiments" / "73_clean_v3")); sys.path.insert(0, str(REPO))
import v3_lib as V
OUT = REPO / "icml2027/out/E2"; items = V.load_items()[:100]
ceil = {it["id"]: V.item_ceilings(it, V.K.jload(V.ROOT / "bounds" / f"item_{it['id']:05d}.json")) for it in items}
rows = []
for s in ["comics_referring_qspan", "coco_referring_qspan", "comics_ordinal_last", "coco_ordinal_last"]:
    mass = pd.DataFrame(json.load(open(OUT / s / "attn_mass.json")))
    for b in (3, 10000):
        for v in ("V0", "V1", "V2", "V3"):
            per = {}
            for name in ["S"] + [f"rand{i:03d}" for i in range(10)]:
                vals = [V.cers_scores(it, V.K.jload(OUT / s / f"beta{b}" / v / name / f"item_{it['id']:05d}.json"), ceil[it["id"]])["cers_norm"] for it in items]
                per[name] = np.nanmean(vals)
            S = per.pop("S"); r = np.array(list(per.values())); R = len(r)
            up = (1 + (r >= S).sum()) / (R + 1); lo = (1 + (r <= S).sum()) / (R + 1)
            mS = mass[(mass.set == "S") & (mass.beta == float(b)) & (mass.version == v)]; m0 = mass[(mass.set == "S") & (mass.beta == float(b)) & (mass.version == "none")]
            rows.append(dict(setting=V.short(s), beta=b, version=v, S=S, rand_mean=r.mean(), rand_sd=r.std(ddof=1), rand_max=r.max(), n_random_ge_S=int((r >= S).sum()),
                             p_one_sided=up, p_two_sided=min(1, 2 * min(up, lo)), text_last_S=float(mS.text_mass_last_row.iloc[0]), text_last_unsteered=float(m0.text_mass_last_row.iloc[0])))
T = pd.DataFrame(rows); T.to_csv(REPO / "icml2027/out/E2_summary.csv", index=False)
pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
print("\nsets above all 10 random sets (of 4):"); print(T.groupby(["beta", "version"]).apply(lambda g: int((g.n_random_ge_S == 0).sum())).unstack())
print("\nmean random SD:"); print(T.groupby(["beta", "version"]).rand_sd.mean().unstack().round(3))
