"""E11 results: per benchmark and head-finding setting, RSC (k=100, beta=3) and RKC (k=100, -1e4) as fractions of the item ceiling,
plus the leak-screen counts. Reads $E11_ROOT (copied from Pegasus), writes icml2027/out/E11_{screen,summary,per_item}.csv."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
import run as E
from gridkit import metrics as MT, headsets_io as HI

OUT = Path("/mnt/abka03/Projects/vis-head/icml2027/out")
PFX = os.environ.get("E11_OUT_PREFIX", "E11")                 # Gemma-4: E11_gemma4
HIDE = os.environ.get("E11_HIDE_FILE", "S_hide100.json")      # Qwen: k=100 knockout re-run; Gemma-4: S.json (k=29 for both tests)


def rates(it, rec, bd):
    """Steering rate: share of the 16 steer trials (4 rotations x 4 cells) whose top option is the steered cell's option (chance 25%);
    image reference: the same with only that cell visible. Knockout rate: of the rotations answered correctly on the full grid, the share
    that turn wrong when the target cell is hidden from the heads; control: the same when another cell is hidden (mean of 3)."""
    st, ref, ko, ctl, base = [], [], [], [], []
    t = it["target_cell"]
    for rr, br in zip(rec["rotations"], bd["rotations"]):
        co, no = rr["cers_options"], rr["ncs_options"]; c = no.index(it["target"])
        for j in range(4):
            want = co.index(it["labels"][j])
            st.append(int(np.argmax(rr["steer_to_cell"][j]["p"]) == want)); ref.append(int(np.argmax(br["cers_only_cell"][j]["p"]) == want))
        ok = int(np.argmax(br["ncs_grid"]["p"]) == c); base.append(ok)
        if ok:
            ko.append(int(np.argmax(rr["hide_cell"][t]["p"]) != c))
            ctl.append(np.mean([int(np.argmax(rr["hide_cell"][i]["p"]) != c) for i in range(4) if i != t]))
    return {"steer_rate": np.mean(st), "steer_rate_image": np.mean(ref), "base_correct": np.mean(base),
            "ko_rate": np.mean(ko) if ko else np.nan, "ko_rate_other_cell": np.mean(ctl) if ctl else np.nan}
scr, rows = [], []
for b in E.BENCHES:
    pool = json.loads((E.DATA / b / "pool.json").read_text()); items, test = E.clean_items(b, 50)
    scr.append({"benchmark": b, "grids": len(pool), "screened": len(list((E.ROOT / "screen" / b).glob("grid_*.json"))), "clean": len(items), "test": len(test)})
    for s in HI.SETTINGS:
        f = E.ROOT / "eval" / b / s / "S.json"
        if not f.exists(): continue
        rec = json.loads(f.read_text()); fh = f.with_name(HIDE)
        if not fh.exists(): print("missing", fh); continue
        h100 = json.loads(fh.read_text())                                # knockout at k=100 (E10 range); steering from S.json (k=100)
        for it in test:
            bf = E.ROOT / "bounds" / b / f"item_{it['id']:05d}.json"
            bd = json.loads(bf.read_text()); r = rec["items"][str(it["id"])]
            r = {**r, "rotations": [{**a, "hide_cell": b["hide_cell"]} for a, b in zip(r["rotations"], h100["items"][str(it["id"])]["rotations"])]}
            ce = MT.item_ceilings(it, bd); sc = MT.item_scores(it, r, ce)
            rows.append({"benchmark": b, "setting": HI.short(s), "source": s.split("_")[-1], "item": it["id"], **ce, **sc, **rates(it, r, bd)})
S = pd.DataFrame(scr); P = pd.DataFrame(rows)
S.to_csv(OUT / f"{PFX}_screen.csv", index=False); P.to_csv(OUT / f"{PFX}_per_item.csv.gz", index=False)
A = P.groupby(["benchmark", "setting", "source"]).agg(RSC=("cers_norm", "mean"), RKC=("ncs_norm", "mean"), n_rsc=("cers_norm", "count"),
                                                      n_rkc=("ncs_norm", "count"), broken=("steer_collapse_rate", "mean"),
                                                      steer_rate=("steer_rate", "mean"), steer_rate_image=("steer_rate_image", "mean"),
                                                      ko_rate=("ko_rate", "mean"), ko_rate_other_cell=("ko_rate_other_cell", "mean")).reset_index()
for c in ("steer_rate", "steer_rate_image", "ko_rate", "ko_rate_other_cell"): A[c] = 100 * A[c]
A.to_csv(OUT / f"{PFX}_summary.csv", index=False)
pd.set_option("display.width", 250)
print(S.to_string(index=False))
for sc in ("RSC", "RKC", "steer_rate", "ko_rate"):
    print(f"\n{sc} (fraction of the image-edit effect)"); print(A.pivot(index="setting", columns="benchmark", values=sc).round(2).to_string())
print("\nmean per reading place"); print(A.groupby(["source", "benchmark"])[["RSC", "RKC", "steer_rate", "ko_rate", "ko_rate_other_cell"]].mean().unstack(0).round(2).to_string())
print("\nimage references (%):"); print(A.groupby("benchmark")[["steer_rate_image"]].mean().round(1).to_string())
