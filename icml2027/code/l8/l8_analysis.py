"""L8 (icml2027 LIMITATIONS_PLAN, 2026-12-02): which E11 questions do the last-token head groups block? CPU only, from
out/E11_per_item.csv.gz (Qwen3-VL-8B, 7 benchmarks, 12 settings) and data/e11_bench/<bench>/pool.json.
Knockout rate per item = share of rotations whose answer flips from correct to wrong when the target cell is hidden from the heads.
Writes out/L8_last_token_blocking.csv (per benchmark x setting), out/L8_question_features.csv (blocked vs not blocked, last-token
groups), and prints the most-blocked questions."""
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/abka03/Projects/vis-head")
d = pd.read_csv(R / "icml2027/out/E11_per_item.csv.gz")
q = {}
for b in d.benchmark.unique():
    for g in json.loads((R / "data/e11_bench" / b / "pool.json").read_text()):
        q[(b, g["id"])] = g["question"]
d["question"] = [q.get((b, i), "") for b, i in zip(d.benchmark, d["item"])]
d["blocked"] = d.ko_rate >= 0.5
d["n_words"] = d.question.str.split().str.len()
d["counting"] = d.question.str.lower().str.contains(r"\bhow many\b")
d["spatial_word"] = d.question.str.lower().str.contains(r"\b(left|right|behind|front|above|below|under|next to|near|closer|farther)\b")
d["is_last"] = d.source == "last"

per = d.groupby(["benchmark", "setting", "source"]).agg(n=("item", "size"), ko_rate=("ko_rate", "mean"), share_blocked=("blocked", "mean"),
                                                        ncs_norm=("ncs_norm", "mean")).reset_index()
per.to_csv(R / "icml2027/out/L8_last_token_blocking.csv", index=False)

L = d[d.is_last]
feat = L.groupby(["benchmark", "blocked"]).agg(n=("item", "size"), n_words=("n_words", "mean"), counting=("counting", "mean"),
                                              spatial_word=("spatial_word", "mean"), ncs_ceiling=("ncs_ceiling_p", "mean")).reset_index()
feat.to_csv(R / "icml2027/out/L8_question_features.csv", index=False)

# items blocked by last-token groups: are they also blocked by the question-word / answer groups (same hard items)?
piv = d.pivot_table(index=["benchmark", "item"], columns="source", values="ko_rate", aggfunc="mean")
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print("== knockout rate by benchmark and reading place (mean over the 4 settings of each place)")
print(d.groupby(["benchmark", "source"]).ko_rate.mean().unstack().round(3))
print("\n== last-token settings: share of items blocked (ko_rate >= 0.5)")
print(L.groupby(["benchmark", "setting"]).blocked.mean().unstack().round(3))
print("\n== last-token groups, blocked vs not: question features")
print(feat.round(3).to_string(index=False))
print("\n== correlation of item knockout rate: last vs out / qspan groups (same items)")
print(piv.groupby(level=0).apply(lambda x: pd.Series({"r_last_out": x["last"].corr(x["out"]), "r_last_qspan": x["last"].corr(x["qspan"])})).round(3))
top = L.groupby(["benchmark", "item", "question"]).ko_rate.mean().sort_values(ascending=False).head(20)
print("\n== 20 questions most blocked by last-token groups (mean over the 4 last-token settings)")
print(top.round(3).to_string())
