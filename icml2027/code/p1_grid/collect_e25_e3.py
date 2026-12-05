"""E25 + E3 collect (CPU). E25: RKC/RSC of the full-400 top-100 and 10 bootstrap re-discoveries for cm/co-ref-qsp and cm/co-ref-last
(199 items); two-level bootstrap (groups x items, 2000 draws) of question-words minus last-token per corpus. E3: bf16 vs fp32 on 20
items x 4 settings: RSC beta 3 / 1e4, RKC, broken readouts (letter mass < 0.9), attention shares. Writes icml2027/out/E25_*.csv, E3_*.csv."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path("/mnt/abka03/Projects/vis-head"); sys.path.insert(0, str(R / "experiments/73_clean_v3")); import v3_lib as V
O = R / "icml2027/out"; rng = np.random.default_rng(25)
items = V.load_items(); byid = {it["id"]: it for it in items}
ceil = {i: V.item_ceilings(it, json.loads((V.ROOT / "bounds" / f"item_{i:05d}.json").read_text())) for i, it in byid.items()}
# ---------------- E25
L = R / "logs/p1_grid/e25"; rows = []
for sd in sorted(x for x in L.iterdir() if x.is_dir()):
    for g in sorted(x for x in sd.iterdir() if x.is_dir()):
        for it in items:
            fh, fs = g / "hide" / f"item_{it['id']:05d}.json", g / "steer_beta3" / f"item_{it['id']:05d}.json"
            if fh.exists() and fs.exists():
                rows.append({"setting": sd.name, "group": g.name, "item": it["id"],
                             "RKC": V.ncs_scores(it, json.loads(fh.read_text()), ceil[it["id"]])["ncs_norm"], "RSC": V.cers_scores(it, json.loads(fs.read_text()), ceil[it["id"]])["cers_norm"]})
d = pd.DataFrame(rows); d.to_csv(O / "E25_per_item.csv.gz", index=False)
per = d.groupby(["setting", "group"])[["RKC", "RSC"]].mean().reset_index(); per.to_csv(O / "E25_per_group.csv", index=False)
print(per.groupby("setting")[["RKC", "RSC"]].agg(["mean", "std", "min", "max"]).round(3))
for s in sorted(d.setting.unique()):
    st = json.loads((L / s / "groups.json").read_text()); main = json.loads((V.EVAL600 / s / "k0100" / "heads.json").read_text())["real"]
    ov = [len(set(map(tuple, st[f"boot{b:02d}"])) & set(map(tuple, main))) for b in range(10)]
    print(s, "overlap of bootstrap top-100 with the paper's group: mean %.1f [%d, %d]" % (np.mean(ov), min(ov), max(ov)))
out = []
for corpus in ("comics", "coco"):
    q = d[(d.setting == f"{corpus}_referring_qspan") & d.group.str.startswith("boot")]; l = d[(d.setting == f"{corpus}_referring_last") & d.group.str.startswith("boot")]
    for m in ("RKC", "RSC"):
        Q = q.pivot(index="item", columns="group", values=m); Lm = l.pivot(index="item", columns="group", values=m)
        it_ = Q.index.intersection(Lm.index); Q, Lm = Q.loc[it_].values, Lm.loc[it_].values; draws = []
        for _ in range(2000):
            gi = rng.integers(0, Q.shape[1], Q.shape[1]); ii = rng.integers(0, Q.shape[0], Q.shape[0])
            draws.append(np.nanmean(Q[np.ix_(ii, gi)]) - np.nanmean(Lm[np.ix_(ii, gi)]))
        out.append({"corpus": corpus, "metric": m, "diff_qsp_minus_last": float(np.nanmean(Q) - np.nanmean(Lm)), "lo": float(np.percentile(draws, 2.5)),
                    "hi": float(np.percentile(draws, 97.5)), "n_items": len(it_), "n_groups": Q.shape[1]})
e25 = pd.DataFrame(out); e25.to_csv(O / "E25_two_level_ci.csv", index=False); print(e25.round(3).to_string(index=False))
# ---------------- E3
L = R / "logs/p0_grid/e3"; rows = []
for dt in ("bfloat16", "float32"):
    for sd in sorted((L / dt).iterdir()):
        for f in sorted((sd / "hide").glob("item_*.json")):
            it = byid[int(f.stem[5:])]; r = {"dtype": dt, "setting": V.short(sd.name), "item": it["id"], "RKC": V.ncs_scores(it, json.loads(f.read_text()), ceil[it["id"]])["ncs_norm"]}
            for b in (3, 10000):
                sc = V.cers_scores(it, json.loads((sd / f"steer_beta{b}" / f.name).read_text()), ceil[it["id"]]); r[f"RSC_b{b}"] = sc["cers_norm"]; r[f"broken_b{b}"] = sc["collapse_rate"]
                a = json.loads((sd / f"attn_beta{b}" / f.name).read_text()); r[f"attn_target_b{b}"] = np.mean([x["target"] for x in a]); r[f"attn_text_b{b}"] = np.mean([x["text"] for x in a])
            rows.append(r)
e3 = pd.DataFrame(rows); e3.to_csv(O / "E3_per_item.csv", index=False)
s3 = e3.groupby(["setting", "dtype"]).mean(numeric_only=True).drop(columns="item").reset_index(); s3.to_csv(O / "E3_summary.csv", index=False)
pd.set_option("display.width", 220); print(s3.round(3).to_string(index=False))
