"""E26 collect (SPEC.md sections 4 and 7): do the head edits harm language tasks?
Per benchmark (MMLU acc / P(gold); HotpotQA EM / F1, also per type bridge/comparison), group and condition: score change against
its baseline with a 95% paired bootstrap interval over questions (2,000 draws); for S, rank among its layer-matched random groups
(one-sided: share of random groups with a drop at least as large, floor 1/(n+1)) and mean random change. Plus condition A
(bit-identity share) and the effect of attaching the photo (photo base - text base).
Usage: python e26_collect.py [results_dir] [items.json] [out_dir]. Read-only on the raw results.
"""
import csv, glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/abka03/Projects/vis-head/logs/e26_language/full")
ITEMS = Path(sys.argv[2] if len(sys.argv) > 2 else "/mnt/abka03/Projects/vis-head/data/e26_language/items.json")
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT
NB, RNG = 2000, np.random.default_rng(26)
EDITS = ["knockout", "steer_b3", "steer_b1e4", "turn_down_b1e4"]
items = {x["id"]: x for x in json.load(open(ITEMS))}
SUBSETS = {"mmlu": lambda x: x["bench"] == "mmlu", "hotpotqa": lambda x: x["bench"] == "hotpotqa",
           "hotpotqa_bridge": lambda x: x["bench"] == "hotpotqa" and x.get("type") == "bridge",
           "hotpotqa_comparison": lambda x: x["bench"] == "hotpotqa" and x.get("type") == "comparison"}
METRICS = {"mmlu": ("acc", "p_gold")}
mets = lambda sub: METRICS.get(sub, ("em", "f1"))


def rows(path):
    out = {}
    for f in sorted(glob.glob(str(path / "chunk_*.json"))):
        d = json.load(open(f)); d = d["rows"] if isinstance(d, dict) else d
        for r in d:
            out[r["id"]] = r
    return out


base = rows(ROOT / "base")
assert len(base) == len(items), (len(base), len(items))


def diff(new, ref, sub, met):  # paired per-question differences on a subset
    ids = [i for i in new if SUBSETS[sub](items[i]) and i in ref]
    return np.array([new[i][met] - ref[i][met] for i in ids])


def ci(d):
    if len(d) == 0:
        return (np.nan, np.nan)
    return tuple(np.percentile([RNG.choice(d, len(d)).mean() for _ in range(NB)], [2.5, 97.5]))


btext = {i: r["text"] for i, r in base.items()}; bphoto = {i: r["photo"] for i, r in base.items()}
out_rows = []

# photo-attach effect
for sub in SUBSETS:
    for met in mets(sub):
        d = diff(bphoto, btext, sub, met); lo, hi = ci(d)
        out_rows.append(dict(cond="photo_attach", edit="", group="none", bench=sub, metric=met, n=len(d), base=np.mean([btext[i][met] for i in btext if SUBSETS[sub](items[i])]),
                             delta=d.mean(), lo=lo, hi=hi))

# condition A: identity check
A = {}
for g in sorted(p.name for p in (ROOT / "A").iterdir()):
    R = rows(ROOT / "A" / g)
    A[g] = {e: float(np.mean([r[e]["same_as_base"] for r in R.values()])) for e in EDITS}; A[g]["n"] = len(R)


def cond_group_results(cond):
    res = {}
    for gdir in sorted((ROOT / cond).iterdir()):
        R = rows(gdir)
        if cond == "C":
            res[(gdir.name, "")] = ({i: r for i, r in R.items()}, btext)
        else:
            for e in EDITS:
                res[(gdir.name, e)] = ({i: r[e] for i, r in R.items()}, bphoto)
    return res


for cond in ("B", "C"):
    res = cond_group_results(cond)
    for (g, e), (new, ref) in res.items():
        if not g.endswith("__S"):
            continue
        s = g[:-3]
        rnd = [(x, y) for (x, y) in res if x.startswith(s + "__rand") and y == e]
        for sub in SUBSETS:
            for met in mets(sub):
                d = diff(new, ref, sub, met); lo, hi = ci(d)
                row = dict(cond=cond, edit=e, group=s, bench=sub, metric=met, n=len(d), base=np.mean([ref[i][met] for i in new if SUBSETS[sub](items[i])]),
                           delta=d.mean(), lo=lo, hi=hi, n_rand="", rand_mean="", rand_min="", rand_max="", rank_p="")
                if rnd:
                    rv = [diff(res[k][0], res[k][1], sub, met).mean() for k in rnd]
                    row.update(n_rand=len(rv), rand_mean=float(np.mean(rv)), rand_min=float(np.min(rv)), rand_max=float(np.max(rv)),
                               rank_p=(1 + sum(v <= row["delta"] for v in rv)) / (1 + len(rv)))  # S drop at least as large as random?
                out_rows.append(row)

fmt = lambda v: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
out_rows = [{k: fmt(v) for k, v in r.items()} for r in out_rows]
keys = ["cond", "edit", "group", "bench", "metric", "n", "base", "delta", "lo", "hi", "n_rand", "rand_mean", "rand_min", "rand_max", "rank_p"]
with open(OUT / "E26_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys, restval=""); w.writeheader(); w.writerows(out_rows)
(OUT / "E26_summary.json").write_text(json.dumps(dict(rows=out_rows, condition_A_identity=A), indent=1))

print("Condition A (share bit-identical to no edit):", {g: v for g, v in A.items()})
for r in out_rows:
    if r["bench"] in ("mmlu", "hotpotqa") and r["metric"] in ("acc", "em"):
        print(r["cond"], r["edit"] or "-", r["group"], r["bench"], r["metric"], "base", r["base"], "delta", r["delta"], f"[{r['lo']},{r['hi']}]",
              "rand", r.get("rand_mean", ""), "p", r.get("rank_p", ""))
