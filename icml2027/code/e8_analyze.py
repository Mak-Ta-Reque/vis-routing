"""E8 analysis (runs where gridkit and the bounds are): RSC (fraction of ceiling) per setting x beta x version for S and random sets."""
import sys, json, argparse, numpy as np, pandas as pd
from pathlib import Path
from gridkit import config, screen as S, split as SP, metrics as M, collect as C, headsets_io as HI
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="gemma4_e4b_it"); ap.add_argument("--dataset", default="coco"); ap.add_argument("--n-dev", type=int, default=30); ap.add_argument("--n-test", type=int, default=80)
ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
items = S.load_clean(a.model, a.dataset, config.DATA / a.dataset); _, test = SP.split_items(items, a.n_dev, a.n_test); by = {it["id"]: it for it in test}
ceil = C.load_bounds(a.model, a.dataset, test); rows = []
base = Path(a.root) / a.model / a.dataset
for sd in sorted(p for p in base.iterdir() if p.is_dir()):
    for bd in sorted(sd.iterdir()):
        for vd in sorted(bd.iterdir()):
            sc = {}
            for f in sorted(vd.glob("*.json")):
                rec = json.loads(f.read_text()); vals, col = [], []
                for iid, r in rec["items"].items():
                    iid = int(iid); it = by[iid]; c = ceil.get(iid)
                    if c is None: continue
                    rr = r["steer"]["rotations"]; cp = M.cers_from(M.cers_mats(it["labels"], rr, "steer_to_cell"))
                    vals.append(cp / c["cers_ceiling_p"] if c["cers_ceiling_p"] > M.MIN_CEILING else np.nan)
                    col += [ro["letter_mass"] < 0.9 for x in rr for ro in x["steer_to_cell"]]
                sc[f.stem] = (np.nanmean(vals), np.mean(col), len(vals))
            if "S" not in sc: continue
            Sv = sc["S"][0]; r = np.array([v[0] for k, v in sc.items() if k != "S"])
            rows.append(dict(setting=HI.short(sd.name), beta=int(bd.name[4:]), version=vd.name, n_items=sc["S"][2], R=len(r), S=Sv,
                             rand_mean=r.mean() if len(r) else np.nan, rand_sd=r.std(ddof=1) if len(r) > 1 else np.nan, rand_max=r.max() if len(r) else np.nan,
                             n_random_ge_S=int((r >= Sv).sum()), p_one_sided=(1 + (r >= Sv).sum()) / (len(r) + 1), collapse_S=sc["S"][1]))
T = pd.DataFrame(rows); T.to_csv(a.out, index=False); pd.set_option("display.width", 200); print(T.round(3).to_string(index=False))
