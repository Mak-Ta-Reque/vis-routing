"""E12 collect (SPEC.md section 3): RKC_cap, RSC_cap, knockout / steering rates, hallucination share per head group;
rank of each S among its 10 layer-matched random groups (one-sided, floor 1/11); bootstrap 95% CI over targets.
Usage: python e12_collect.py [results_dir] [out_dir]. Read-only on the raw results.
"""
import csv, glob, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/abka03/Projects/vis-head/logs/e12_coco_caption/full")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT
B, RNG = 2000, np.random.default_rng(0)
screen = {}
for f in sorted(glob.glob(str(ROOT / "screen/photo_*.json"))):
    d = json.load(open(f)); screen[d["id"]] = d


ITEMS = Path(os.environ.get("E12_ITEMS", "/mnt/abka03/Projects/vis-head/data/e12_coco_caption/items_v4.json"))
PRESENT = {x["id"]: set(x["categories_present"]) for x in json.load(open(ITEMS))}
AMBIG = {"orange"}   # colour word ("orange cat"); synonyms.NOT_TARGET already treats it as ambiguous -> not counted here


def m(gen, cat):
    return float(cat in gen["mentions"])


def halluc(gens, pid):
    """CHAIR-i style (SPEC 3c): share of mentioned categories that are not among ALL the photo's COCO categories."""
    ment = [c for g in gens for c in g["mentions"] if c not in AMBIG]
    return sum(c not in PRESENT[pid] for c in ment), len(ment)


def load_group(g):
    items = {}
    for f in sorted(glob.glob(str(ROOT / "heads" / g / "chunk_*.json"))):
        for it in json.load(open(f))["items"]:
            items[it["id"]] = it
    return items


def score_group(items):
    ko, ft, fo, st, sr = [], [], [], [], []
    hal = defaultdict(lambda: [0, 0])
    for pid, it in items.items():
        S = screen[pid]; cats = S["categories"]
        for ti, rows in enumerate(it.get("ko") or []):
            if rows is None:
                continue
            t = cats[ti]; scr = S["ko"][ti]
            full = np.mean([m(r["full"], t) for r in scr]); gray = np.mean([m(r["gray_t"], t) for r in scr])
            ht = np.mean([m(r["hide_t"], t) for r in rows]); ho = np.mean([m(r["hide_o"], t) for r in rows])
            ko.append((ho - ht) / (full - gray))
            for rs, r in zip(scr, rows):
                if m(rs["full"], t) == 1:
                    ft.append(float(m(r["hide_t"], t) == 0)); fo.append(float(m(r["hide_o"], t) == 0))
            for k in ("hide_t", "hide_o"):
                a, b = halluc([r[k] for r in rows], pid); hal[k][0] += a; hal[k][1] += b
        rows = it.get("steer")
        if rows:
            a, b = cats[0], cats[1]; scr = S["steer"]
            for x, y, kx, ky, ox, oy in ((a, b, "steer_a", "steer_b", "only_a", "only_b"), (b, a, "steer_b", "steer_a", "only_b", "only_a")):
                num = np.mean([m(r[kx], x) for r in rows]) - np.mean([m(r[ky], x) for r in rows])
                den = np.mean([m(r[ox], x) for r in scr]) - np.mean([m(r[oy], x) for r in scr])
                st.append(num / den)
                sr += [float(m(r[kx], x) == 1 and m(r[kx], y) == 0) for r in rows]
            for k in ("steer_a", "steer_b"):
                h1, h2 = halluc([r[k] for r in rows], pid); hal[k][0] += h1; hal[k][1] += h2
    return dict(ko=np.array(ko), st=np.array(st), ft=np.mean(ft), fo=np.mean(fo), sr=np.mean(sr),
                hal={k: v[0] / max(v[1], 1) for k, v in hal.items()})


def ci(x):
    return np.percentile([RNG.choice(x, len(x)).mean() for _ in range(B)], [2.5, 97.5])


base = defaultdict(lambda: [0, 0])
for S in screen.values():
    for scr in S["ko"]:
        for k in ("full", "gray_t"):
            a, b = halluc([r[k] for r in scr], S["id"]); base["ko_" + k][0] += a; base["ko_" + k][1] += b
    for k in ("only_a", "only_b"):
        a, b = halluc([r[k] for r in S["steer"]], S["id"]); base["st_" + k][0] += a; base["st_" + k][1] += b

groups = sorted(p.name for p in (ROOT / "heads").iterdir() if p.is_dir())
res = {g: score_group(load_group(g)) for g in groups}
rows = []
for g in [g for g in groups if g.endswith("__S")]:
    r, s = res[g], g[:-3]
    klo, khi = ci(r["ko"]); slo, shi = ci(r["st"])
    row = dict(setting=s, n_ko=len(r["ko"]), RKC_cap=r["ko"].mean(), RKC_lo=klo, RKC_hi=khi, ko_rate=r["ft"], ko_rate_ctrl=r["fo"],
               n_st=len(r["st"]), RSC_cap=r["st"].mean(), RSC_lo=slo, RSC_hi=shi, st_rate=r["sr"],
               hal_hide_t=r["hal"].get("hide_t"), hal_steer=(r["hal"].get("steer_a", 0) + r["hal"].get("steer_b", 0)) / 2)
    rnd = [res[x] for x in groups if x.startswith(s + "__rand")]
    for key, name in (("ko", "RKC"), ("st", "RSC")):
        if rnd:
            v = [x[key].mean() for x in rnd]
            row[f"{name}_rand_mean"], row[f"{name}_rand_max"] = float(np.mean(v)), float(np.max(v))
            row[f"{name}_rank_p"] = (1 + sum(x >= row[f"{name}_cap"] for x in v)) / (1 + len(v))
        else:
            row[f"{name}_rand_mean"] = row[f"{name}_rand_max"] = row[f"{name}_rank_p"] = ""
    rows.append({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})

with open(OUT / "E12_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
out = dict(rows=rows, baseline_hallucination={k: v[0] / v[1] for k, v in base.items()}, n_photos=len(screen))
(OUT / "E12_summary.json").write_text(json.dumps(out, indent=1))
for r in rows:
    print(r)
print("baseline hallucination:", out["baseline_hallucination"])
