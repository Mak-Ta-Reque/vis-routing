"""E17 collect (Gemma-4-E4B): (swap) NCS under output swap / pattern / value / both, fraction of the item ceiling, 12 settings S +
10 random for the 4 control settings, first 100 test items; (ksweep) RSC/RKC by head count k in {1,2,4,8,16,29} with 10 random groups,
50 items. Writes icml2027/out/E17_swap.csv, E17_ksweep.csv. Env: GRIDKIT_RESULTS=logs/e17/results GRIDKIT_DATA=logs/e24/grid_data."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from gridkit import config, screen as S, split as SP, metrics as M, headsets_io as HI
MODEL = "gemma4_e4b_it"; L = Path("/mnt/abka03/Projects/vis-head/logs/e17/out"); O = Path("/mnt/abka03/Projects/vis-head/icml2027/out")
items = S.load_clean(MODEL, "imagenet", config.DATA / "imagenet"); _, test = SP.split_items(items, 30, 10 ** 6); by = {it["id"]: it for it in test}
bd = lambda i: json.loads((config.RESULTS / MODEL / "bounds" / "imagenet" / f"item_{i:05d}.json").read_text())
ceil = {}
for it in test[:100]:
    try: ceil[it["id"]] = M.item_ceilings(it, bd(it["id"]))
    except FileNotFoundError: pass
per = {}
for f in sorted((L / "swap").glob("item_*.json")):
    rec = json.loads(f.read_text()); it = by[rec["item"]]; t = it["target_cell"]
    if it["id"] not in ceil: continue
    cp = ceil[it["id"]]["ncs_ceiling_p"]
    for md, sets in rec["rotations"][0]["sets"].items():
        for key in sets:
            P_ = np.mean([[x[0][r["correct"]] for x in r["sets"][md][key]] for r in rec["rotations"]], 0)
            v = float(np.mean([P_[i] for i in range(4) if i != t]) - P_[t]); per.setdefault((md, key), []).append(v / cp if cp > 0.05 else np.nan)
rows = [{"mode": md, "setting": HI.short(k.split("|")[0]), "set": k.split("|")[1], "n": int(np.isfinite(v).sum()), "ncs_norm": float(np.nanmean(v))} for (md, k), v in per.items()]
d = pd.DataFrame(rows); out = []
for (md, s), x in d.groupby(["mode", "setting"]):
    Sv = x[x.set == "S"].ncs_norm.iloc[0]; r = x[x.set != "S"].ncs_norm
    out.append({"mode": md, "setting": s, "n_items": int(x[x.set == "S"].n.iloc[0]), "S": Sv, "rand_mean": r.mean() if len(r) else np.nan, "rand_max": r.max() if len(r) else np.nan,
                "p": ((r >= Sv).sum() + 1) / (len(r) + 1) if len(r) else np.nan})
sw = pd.DataFrame(out); sw.to_csv(O / "E17_swap.csv", index=False); pd.set_option("display.width", 220)
print(sw.pivot(index="setting", columns="mode", values="S").round(3).to_string()); print(sw.dropna(subset=["p"])[["mode", "setting", "S", "rand_mean", "rand_max", "p"]].round(3).to_string(index=False))
rows = []
for sd in sorted((L / "ksweep").iterdir()):
    for kd in sorted(sd.iterdir()):
        for g in sorted(kd.iterdir()):
            c, n = [], []
            for f in g.glob("item_*.json"):
                i = int(f.stem[5:]); it = by.get(i)
                if it is None: continue
                try: ce = ceil.get(i) or M.item_ceilings(it, bd(i))
                except FileNotFoundError: continue
                sc = M.item_scores(it, json.loads(f.read_text()), ce); c.append(sc["cers_norm"]); n.append(sc["ncs_norm"])
            rows.append({"setting": HI.short(sd.name), "k": int(kd.name[1:]), "set": g.name, "n": len(c), "RSC": np.nanmean(c), "RKC": np.nanmean(n)})
k = pd.DataFrame(rows); k.to_csv(O / "E17_ksweep_per_set.csv", index=False); out = []
for (s, kk), x in k.groupby(["setting", "k"]):
    Sx = x[x.set == "S"]; r = x[x.set != "S"]
    if Sx.empty: continue
    o = {"setting": s, "k": kk, "n": int(Sx.n.iloc[0])}
    for m in ("RSC", "RKC"): v = Sx[m].iloc[0]; o.update({f"{m}_S": v, f"{m}_rand_mean": r[m].mean(), f"{m}_p": ((r[m] >= v).sum() + 1) / (len(r) + 1)})
    out.append(o)
ks = pd.DataFrame(out); ks.to_csv(O / "E17_ksweep.csv", index=False)
src = ks.setting.str.split("-").str[-1]; print(ks.assign(src=src).groupby(["src", "k"])[["RSC_S", "RKC_S", "RSC_rand_mean", "RKC_rand_mean"]].mean().round(3).to_string())
