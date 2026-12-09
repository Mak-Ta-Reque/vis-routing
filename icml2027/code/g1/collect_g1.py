"""G1 collect (CPU): greedy causal head selection vs attention top-k on the 175 test items (Qwen3-VL-8B; items 25-199 of the leak-
screened grids, never used in the search). Per group: item-mean normalised RKC (knockout) and RSC (steering, beta 3), as in the main
table. Greedy groups (k = 8, 24; chosen on 24 dev items by the knockout or the steering proxy) against their 10 layer-matched random
groups (rank p) and against the attention top-k groups of the 12 settings at the same k. Overlaps: greedy-rkc vs greedy-rsc, greedy vs
the attention top-k and top-100 groups. Writes icml2027/out/G1_scores.csv, G1_summary.csv.
Usage: python collect_g1.py <logs/g1> <out dir>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
from vis_head.vir import flat_topk_head_selection
L = Path(sys.argv[1]); O = Path(sys.argv[2])
items = V.load_items()[24:]; assert len(items) == 175
ceil = {it["id"]: V.item_ceilings(it, json.loads((V.ROOT / "bounds" / f"item_{it['id']:05d}.json").read_text())) for it in items}
G = {k: [tuple(x) for x in v] for k, v in json.loads((L / "eval" / "groups.json").read_text()).items()}

rows, per = [], {}
for name in G:
    k, r = [], []
    for it in items:
        iid = it["id"]
        k.append(V.ncs_scores(it, json.loads((L / "eval" / name / "hide" / f"item_{iid:05d}.json").read_text()), ceil[iid])["ncs_norm"])
        r.append(V.cers_scores(it, json.loads((L / "eval" / name / "steer_beta3" / f"item_{iid:05d}.json").read_text()), ceil[iid])["cers_norm"])
    per[name] = (np.array(k), np.array(r)); rows.append({"group": name, "k": len(G[name]), "RKC": np.nanmean(k), "RSC": np.nanmean(r)})
sc = pd.DataFrame(rows); sc.to_csv(O / "G1_scores.csv", index=False)
S = sc.set_index("group")

rng = np.random.default_rng(0); boot = [rng.integers(0, 175, 175) for _ in range(2000)]
ci = lambda x: (np.percentile([np.nanmean(x[b]) for b in boot], 2.5), np.percentile([np.nanmean(x[b]) for b in boot], 97.5))
summ = []
for obj in ("rkc", "rsc"):
    for k in (8, 24):
        g = f"greedy_{obj}_k{k}"; rnd = S.loc[[f"{g}_rand{i:02d}" for i in range(10)]]
        att = S.loc[[f"attn_{s}_k{k}" for s in V.SETTINGS]]
        row = {"group": g, "k": k}
        for j, m in enumerate(("RKC", "RSC")):
            lo, hi = ci(per[g][j]); best = att[m].idxmax()
            row.update({m: S.loc[g, m], f"{m}_lo": lo, f"{m}_hi": hi, f"{m}_rand_mean": rnd[m].mean(), f"{m}_rand_max": rnd[m].max(),
                        f"{m}_rank_p": ((rnd[m] >= S.loc[g, m]).sum() + 1) / 11, f"{m}_attn_best": att[m].max(), f"{m}_attn_best_setting": V.short(best[5:-len(f'_k{k}')]),
                        f"{m}_attn_qsp_out_mean": att[[not s.endswith("last") for s in V.SETTINGS]][m].mean(), f"{m}_attn_n_beaten": int((att[m] < S.loc[g, m]).sum())})
        sel = set(G[g]); row["layers"] = sorted({l for l, _ in sel})
        row["overlap_other_obj"] = len(sel & set(G[f"greedy_{'rsc' if obj == 'rkc' else 'rkc'}_k{k}"]))
        top100 = {s: {(int(a), int(b)) for a, b in flat_topk_head_selection(np.load(V.DISC600 / f"{s}.npy"), 100)} for s in V.SETTINGS}
        row["max_overlap_attn_topk"] = max(len(sel & set(G[f"attn_{s}_k{k}"])) for s in V.SETTINGS)
        row["max_overlap_attn_top100"] = max(len(sel & t) for t in top100.values()); row["in_any_top100"] = len(sel & set().union(*top100.values()))
        summ.append(row)
d = pd.DataFrame(summ); d.to_csv(O / "G1_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(d.round(3).T.to_string())
print(S.loc[[f"attn_{s}_k{k}" for k in (8, 24) for s in V.SETTINGS]].round(3).to_string())
