"""E24 collect: LLaVA-1.5-7B, 12 settings (k=89) vs 20 layer-matched random groups, 50 screened ImageNet test grids; RSC (beta 3) and
RKC via gridkit.collect.summary (same scoring as the Gemma-4 tables). Writes icml2027/out/E24_summary.csv.
Run with GRIDKIT_RESULTS=logs/e24/results GRIDKIT_DATA=logs/e24/grid_data PYTHONPATH=<vis-head-grid>."""
import pandas as pd
from gridkit import config, screen as S, split as SP, collect as C
items = S.load_clean("llava_1_5_7b", "imagenet", config.DATA / "imagenet"); _, test = SP.split_items(items, 0, 50)
d = C.summary("llava_1_5_7b", "imagenet", "test", test); d["source"] = d.setting.str.split("-").str[-1]
d.to_csv("/mnt/abka03/Projects/vis-head/icml2027/out/E24_summary.csv", index=False); pd.set_option("display.width", 220)
print(len(items), "clean,", len(test), "test"); print(d[["setting", "n_items", "R", "cers_S", "cers_rand_mean", "cers_rand_max", "cers_rank_p", "ncs_S", "ncs_rand_mean", "ncs_rand_max", "ncs_rank_p", "collapse_S"]].round(3).to_string(index=False))
print(d.groupby("source")[["cers_S", "ncs_S"]].mean().round(3))
