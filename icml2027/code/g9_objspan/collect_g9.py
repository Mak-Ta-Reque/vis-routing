"""G9 collect (CPU). Part 1 (overlaps, needs only logs/g9/disc): mean scores per new reading place, top-100 groups (flat top-k), and
their overlaps with each other and with the 12 published settings (600-strip discovery). Part 2 (if logs/g9/eval exists): RKC and
RSC (beta 3) of each new top-100 group on the 199 grids against its layer-matched random groups, as in the main table.
Writes icml2027/out/G9_overlap.csv, G9_scores.csv. Usage: python collect_g9.py <logs/g9> <out dir>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
from vis_head.vir import flat_topk_head_selection
L = Path(sys.argv[1]); O = Path(sys.argv[2])
CELLS = ["name_span", "name_last", "refq_full", "refq_name", "refq_frame"]; CORPORA = ["comics", "coco"]
top = lambda m, k=100: {(int(a), int(b)) for a, b in flat_topk_head_selection(m, k)}

new = {}
for c in CORPORA:
    fs = sorted((L / "disc" / c).glob("strip_*.npz")); assert len(fs) == 600, (c, len(fs))
    for cell in CELLS:
        new[f"{c}_{cell}"] = np.mean([np.load(f)[cell] for f in fs], 0)
pub = {s: np.load(V.DISC600 / f"{s}.npy") for s in V.SETTINGS}
T = {k: top(v) for k, v in {**new, **pub}.items()}

rows = []
for c in CORPORA:
    for cell in CELLS:
        k = f"{c}_{cell}"; row = {"setting": f"{c}_{cell}"}
        for other in [f"{c}_{x}" for x in CELLS if x != cell] + [s for s in V.SETTINGS if s.startswith(c)]:
            row[other.replace(f"{c}_", "")] = len(T[k] & T[other])
        row["max_other_corpus_same_cell"] = len(T[k] & T[f"{'coco' if c == 'comics' else 'comics'}_{cell}"])
        rows.append(row)
ov = pd.DataFrame(rows); ov.to_csv(O / "G9_overlap.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("top-100 overlaps (same corpus):"); print(ov.to_string(index=False))
# rank correlation of the full score maps
from scipy.stats import spearmanr
print("\nSpearman of full (L,H) maps:")
for c in CORPORA:
    for a, b in [("name_span", "refq_full"), ("name_span", "refq_name"), ("name_span", "refq_frame"), ("refq_full", "referring_qspan"),
                 ("name_span", "referring_qspan"), ("name_span", "ordinal_qspan"), ("refq_frame", "ordinal_qspan"), ("name_last", "referring_last")]:
        x = new.get(f"{c}_{a}", pub.get(f"{c}_{a}")); y = new.get(f"{c}_{b}", pub.get(f"{c}_{b}"))
        print(f"  {c}: {a} vs {b}: {spearmanr(x.ravel(), y.ravel())[0]:.3f}")
print("\nlayer histogram of top-100 (mean layer):", {k: round(np.mean([l for l, _ in T[k]]), 1) for k in new})

ev = L / "eval"
if (ev / "groups.json").exists():
    items = V.load_items(); ceil = {it["id"]: V.item_ceilings(it, json.loads((V.ROOT / "bounds" / f"item_{it['id']:05d}.json").read_text())) for it in items}
    G = json.loads((ev / "groups.json").read_text()); sc = {}
    for name in G:
        fh = [ev / name / "hide" / f"item_{it['id']:05d}.json" for it in items]
        if not all(f.exists() for f in fh): continue
        k = [V.ncs_scores(it, json.loads(f.read_text()), ceil[it["id"]])["ncs_norm"] for it, f in zip(items, fh)]
        r = [V.cers_scores(it, json.loads((ev / name / "steer_beta3" / f"item_{it['id']:05d}.json").read_text()), ceil[it["id"]])["cers_norm"] for it in items]
        sc[name] = (np.nanmean(k), np.nanmean(r))
    out = []
    for s in sorted({n.rsplit("_", 1)[0] for n in G if n.endswith("_S")}):
        if f"{s}_S" not in sc: continue
        rnd = [v for n, v in sc.items() if n.startswith(f"{s}_rand")]
        row = {"setting": s, "R": len(rnd), "RKC_S": sc[f"{s}_S"][0], "RSC_S": sc[f"{s}_S"][1]}
        for j, m in enumerate(("RKC", "RSC")):
            r = [v[j] for v in rnd]
            if r: row.update({f"{m}_rand_mean": np.mean(r), f"{m}_rand_max": np.max(r), f"{m}_rank_p": (sum(x >= sc[f"{s}_S"][j] for x in r) + 1) / (len(r) + 1)})
        out.append(row)
    d = pd.DataFrame(out); d.to_csv(O / "G9_scores.csv", index=False); print("\n", d.round(3).to_string(index=False))
