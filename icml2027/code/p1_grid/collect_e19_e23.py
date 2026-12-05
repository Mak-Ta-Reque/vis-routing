"""E19 + E23 collect (CPU). E19: RKC/RSC of S and 20 random groups on the 49 failed-screen grids, per bin (near / leak / weak), with the
items' own ceilings. E23: drop of P(correct) under mean / resample ablation; position-limited knockout (question-word rows only, last
row only) vs the stored all-rows knockout on the same 100 items; S vs 20 random groups. Writes icml2027/out/E19_*.csv, E23_*.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
L = R / "logs/p1_grid"; O = R / "icml2027/out"
sys.path.insert(0, str(R / "icml2027/code/p1_grid")); sys.argv = sys.argv[:1]
short = V.short
rank = lambda S, r: ((np.asarray(r) >= S).sum() + 1) / (len(r) + 1)

# ---------------- E19
import p1b_grid as PB                                  # failed_items() (needs V3_DATA default = repo data)
items = {it["id"]: it for it in PB.failed_items()}
ceil = {i: V.item_ceilings(it, json.loads((L / "e19/bounds" / f"item_{i:05d}.json").read_text())) for i, it in items.items()}
rows = []
for sd in sorted((L / "e19").iterdir()):
    if not sd.is_dir() or sd.name == "bounds": continue
    for g in sorted(sd.iterdir()):
        for iid, it in items.items():
            fh, fs = g / "hide" / f"item_{iid:05d}.json", g / "steer_beta3" / f"item_{iid:05d}.json"
            if not (fh.exists() and fs.exists()): continue
            n = V.ncs_scores(it, json.loads(fh.read_text()), ceil[iid]); c = V.cers_scores(it, json.loads(fs.read_text()), ceil[iid])
            rows.append({"setting": sd.name, "set": g.name, "item": iid, "bin": it["bin"], "RKC": n["ncs_norm"], "RKC_p": n["ncs_p"], "RSC": c["cers_norm"], "RSC_p": c["cers_p"]})
d = pd.DataFrame(rows); d.to_csv(O / "E19_per_item.csv.gz", index=False)
print("E19 bins:", pd.Series({i: it["bin"] for i, it in items.items()}).value_counts().to_dict())
out = []
for (s, b), x in d.groupby(["setting", "bin"]):
    m = x.groupby("set")[["RKC", "RSC"]].mean(); S = m.loc["S"]; Rr = m.drop("S")
    out.append({"setting": short(s), "bin": b, "n": x.item.nunique(), "RKC_S": S.RKC, "RKC_rand": Rr.RKC.mean(), "RKC_p": rank(S.RKC, Rr.RKC),
                "RSC_S": S.RSC, "RSC_rand": Rr.RSC.mean(), "RSC_p": rank(S.RSC, Rr.RSC)})
e19 = pd.DataFrame(out); e19.to_csv(O / "E19_summary.csv", index=False)
pd.set_option("display.width", 220); print(e19.round(3).to_string(index=False))
main = pd.read_csv(R / "logs/clean_v3/scores_n199_R20.csv") if (R / "logs/clean_v3/scores_n199_R20.csv").exists() else None

# ---------------- E23
it100 = {it["id"]: it for it in V.load_items()[:100]}
ceil = {i: V.item_ceilings(it, json.loads((V.ROOT / "bounds" / f"item_{i:05d}.json").read_text())) for i, it in it100.items()}
rows = []
for sd in sorted((L / "e23").iterdir()):
    if not sd.is_dir(): continue
    for g in sorted(sd.iterdir()):
        for f in sorted(g.glob("item_*.json")):
            iid = int(f.stem[5:]); it = it100[iid]; rec = json.loads(f.read_text()); rr = rec["rotations"]; cp = ceil[iid]["ncs_ceiling_p"]
            row = {"setting": sd.name, "set": g.name, "item": iid,
                   "drop_mean": float(np.mean([r["clean"] - r["mean"] for r in rr])), "drop_resample": float(np.mean([r["clean"] - r["resample"] for r in rr]))}
            for key in ("hide_cell_qrows", "hide_cell_last"):
                v = V._ncs_from(V.ncs_vecs(it, [{"ncs_options": r["ncs_options"], key: r[key]} for r in rr], key), it["target_cell"], lambda x: x)
                row["RKC_" + key[10:]] = v / cp if cp > 0.05 else np.nan
            hf = V.EVAL600 / sd.name / "k0100" / "hide" / g.name / f"item_{iid:05d}.json"
            row["RKC_allrows"] = V.ncs_scores(it, json.loads(hf.read_text()), ceil[iid])["ncs_norm"] if hf.exists() else np.nan
            rows.append(row)
d = pd.DataFrame(rows); d.to_csv(O / "E23_per_item.csv.gz", index=False)
out = []
for s, x in d.groupby("setting"):
    m = x.groupby("set").mean(numeric_only=True); S = m.loc["S"]; Rr = m.drop("S"); o = {"setting": short(s), "n_items": x[x.set == "S"].item.nunique(), "R": len(Rr)}
    for c in ("drop_mean", "drop_resample", "RKC_qrows", "RKC_last", "RKC_allrows"):
        o[c + "_S"] = S[c]; o[c + "_rand"] = Rr[c].mean(); o[c + "_p"] = rank(S[c], Rr[c])
    out.append(o)
e23 = pd.DataFrame(out); e23.to_csv(O / "E23_summary.csv", index=False); print(e23.round(3).T.to_string())
