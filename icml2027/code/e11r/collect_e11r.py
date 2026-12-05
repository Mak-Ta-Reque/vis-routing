"""E11-R collect: RSC (beta=3) and RKC (knockout) of 10 layer-matched random groups (k=100, both tests) vs the found group (S: steering
S.json, knockout S_hide100.json) for 4 settings on the 7 E11 benchmarks (50 test items each; same items, bounds and metrics as E11).
One-sided rank p (floor 1/11). Run from icml2027/code/e11_bench (imports run.py). Writes icml2027/out/E11R_summary.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "/mnt/abka03/Projects/vis-head/icml2027/code/e11_bench")
import run as E
from gridkit import metrics as MT, headsets_io as HI
OUT = Path("/mnt/abka03/Projects/vis-head/icml2027/out")
SETS = ["comics_referring_qspan", "coco_ordinal_out", "coco_referring_last", "comics_referring_last"]
BENCH = ["imagenet", "vaw", "countbench", "cvbench", "mathvista", "mmstar", "spatial457"]
rows = []
for b in BENCH:
    _, test = E.clean_items(b, 50)
    for s in SETS:
        d = E.ROOT / "eval" / b / s
        if not (d / "S.json").exists(): continue
        recS, h100 = json.loads((d / "S.json").read_text()), json.loads((d / "S_hide100.json").read_text())
        for name in ["S"] + [f"rand{i:03d}" for i in range(10)]:
            f = d / f"{name}.json"
            if name != "S" and not f.exists(): continue
            rec = recS if name == "S" else json.loads(f.read_text()); cs, ns = [], []
            for it in test:
                bd = json.loads((E.ROOT / "bounds" / b / f"item_{it['id']:05d}.json").read_text()); r = rec["items"][str(it["id"])]
                if name == "S":
                    r = {**r, "rotations": [{**a, "hide_cell": c["hide_cell"]} for a, c in zip(r["rotations"], h100["items"][str(it["id"])]["rotations"])]}
                ce = MT.item_ceilings(it, bd); sc = MT.item_scores(it, r, ce); cs.append(sc["cers_norm"]); ns.append(sc["ncs_norm"])
            rows.append({"benchmark": b, "setting": HI.short(s), "set": name, "RSC": np.nanmean(cs), "RKC": np.nanmean(ns), "n": len(test)})
d = pd.DataFrame(rows); d.to_csv(OUT / "E11R_per_set.csv", index=False); out = []
for (b, s), x in d.groupby(["benchmark", "setting"]):
    S = x[x.set == "S"].iloc[0]; Rr = x[x.set != "S"]
    o = {"benchmark": b, "setting": s, "n": int(S.n), "R": len(Rr)}
    for m in ("RSC", "RKC"):
        o.update({f"{m}_S": S[m], f"{m}_rand_mean": Rr[m].mean(), f"{m}_rand_max": Rr[m].max(), f"{m}_p": ((Rr[m] >= S[m]).sum() + 1) / (len(Rr) + 1)})
    out.append(o)
o = pd.DataFrame(out); o.to_csv(OUT / "E11R_summary.csv", index=False); pd.set_option("display.width", 220)
print(o.round(3).to_string(index=False))
print("\nshare of (benchmark, setting) where S beats all 10 random groups:"); print(o.groupby("setting")[["RSC_p", "RKC_p"]].apply(lambda x: (x <= 1/11 + 1e-9).mean()).round(2))
