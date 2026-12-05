"""E21 collect: knockout RKC (ncs_norm, 199 items) for S and 500 layer-matched random groups per setting: groups 0-249 from the main
table (logs/clean_v3/scores_r250_all12.csv), 250-499 from the E21 run (logs/e21/<setting>/hide/randNNN). One-sided rank p (floor 1/501),
two-sided p = min(1, 2 min(p_upper, p_lower)), Holm over the 12 settings for both. Writes icml2027/out/E21_summary.csv."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
L = R / "logs/e21"; O = R / "icml2027/out"
items = V.load_items(); ceil = {it["id"]: V.item_ceilings(it, json.loads((V.ROOT / "bounds" / f"item_{it['id']:05d}.json").read_text())) for it in items}


def one(args):
    s, i = args; d = L / s / "hide" / f"rand{i:03d}"; v = []
    for it in items:
        f = d / f"item_{it['id']:05d}.json"
        if f.exists(): v.append(V.ncs_scores(it, json.loads(f.read_text()), ceil[it["id"]])["ncs_norm"])
    return s, f"rand{i:03d}", len(v), float(np.nanmean(v)) if v else np.nan


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


if __name__ == "__main__":
    old = pd.read_csv(R / "logs/clean_v3/scores_r250_all12.csv")
    with Pool(16) as pool: new = pool.map(one, [(s, i) for s in V.SETTINGS for i in range(250, 500)])
    new = pd.DataFrame(new, columns=["setting", "set", "n_items", "ncs_norm"]); new.to_csv(O / "E21_new_groups.csv", index=False)
    print("new groups with 199 items:", int((new.n_items == 199).sum()), "of", len(new))
    rows = []
    for s in V.SETTINGS:
        S = float(old[(old.setting == s) & (old.set == "S")].ncs_norm.iloc[0])
        r = np.concatenate([old[(old.setting == s) & (old.set != "S")].ncs_norm.values, new[new.setting == s].ncs_norm.dropna().values])
        up = ((r >= S).sum() + 1) / (len(r) + 1); lo = ((r <= S).sum() + 1) / (len(r) + 1)
        rows.append({"setting": V.short(s), "R": len(r), "RKC_S": S, "rand_mean": r.mean(), "rand_sd": r.std(), "rand_max": r.max(), "z": (S - r.mean()) / r.std(),
                     "p_one_sided": up, "p_two_sided": min(1.0, 2 * min(up, lo))})
    d = pd.DataFrame(rows); d["p_one_holm"] = holm(d.p_one_sided); d["p_two_holm"] = holm(d.p_two_sided)
    d.to_csv(O / "E21_summary.csv", index=False); pd.set_option("display.width", 220); print(d.round(4).to_string(index=False))
