"""Split-half noise ceiling for top-100 head overlap (Qwen3-VL-8B).
Within a setting: top-100 of one random half vs the other half (ceiling).
Across settings: top-100 of a half of X vs a disjoint half of Y (same N=200),
so within/cross overlaps are compared at identical sample size.
"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd

D = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/abka03/Projects/vis-head/logs/persample/qwen3_vl_instruct")
ORIG = Path("/mnt/abka03/Projects/vis-head/logs")
import os
K, B = int(os.environ.get("NC_K", "100")), 200
rng = np.random.RandomState(0)


def topk(m):
    flat = np.argsort(-np.nan_to_num(m, nan=-np.inf).ravel())[:K]
    return set(flat.tolist())


data = {}
for f in sorted(D.glob("*_persample.npy")):
    corpus, rest = f.name.split("_", 1)
    data[(corpus, rest.replace("_persample.npy", ""))] = np.load(f)
print("loaded:", sorted(data))

rows = []
for (c, cell), a in data.items():
    o = ORIG / f"n400_{c}_{cell}_raw_scores.npy"
    if o.exists():
        rows.append(dict(corpus=c, cell=cell, recomputed_vs_published_top100=len(topk(np.nanmean(a, 0)) & topk(np.load(o)))))
print(pd.DataFrame(rows).to_string(index=False))

n = min(a.shape[0] for a in data.values())
splits = [rng.permutation(n) for _ in range(B)]
h = n // 2


def overlap_dist(x, y):
    same = x is y
    vals = []
    for p in splits:
        i, j = p[:h], p[h:2 * h]
        vals.append(len(topk(np.nanmean(x[i], 0)) & topk(np.nanmean(y[j], 0))))
    return np.array(vals)


within = {k: overlap_dist(a, a) for k, a in data.items()}
res = [dict(kind="within (ceiling)", A=f"{c}-{cell}", B="(other half)", mean=v.mean(),
            lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)) for (c, cell), v in within.items()]

pairs = []
cells = sorted({cell for _, cell in data})
for cell in cells:
    if ("comics", cell) in data and ("coco", cell) in data:
        pairs.append(("corpus", ("comics", cell), ("coco", cell)))
for c in ["comics", "coco"]:
    for q in ["ordinal", "referring"]:
        srcs = [s for s in ["last", "qspan", "out"] if (c, f"{q}_{s}") in data]
        for s1, s2 in itertools.combinations(srcs, 2):
            pairs.append(("attention source", (c, f"{q}_{s1}"), (c, f"{q}_{s2}")))
    for s in ["last", "qspan", "out"]:
        if (c, f"ordinal_{s}") in data and (c, f"referring_{s}") in data:
            pairs.append(("query type", (c, f"ordinal_{s}"), (c, f"referring_{s}")))

for kind, x, y in pairs:
    v = overlap_dist(data[x], data[y])
    ceil = np.sqrt(within[x].mean() * within[y].mean())
    res.append(dict(kind=kind, A="-".join(x), B="-".join(y), mean=v.mean(),
                    lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), ceiling=ceil, frac_of_ceiling=v.mean() / ceil))
R = pd.DataFrame(res)
R.to_csv(D / f"noise_ceiling_summary_k{K}.csv", index=False)
pd.set_option("display.width", 200)
print(f"\nN per half = {h}, {B} random splits, top-{K} overlap")
print(R.round(3).to_string(index=False))
print("\nby kind (frac of ceiling):")
print(R.dropna(subset=["frac_of_ceiling"]).groupby("kind")[["mean", "ceiling", "frac_of_ceiling"]].agg(["min", "median", "max"]).round(2))
