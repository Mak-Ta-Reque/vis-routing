"""E9 scoring: gridkit.collect.summary for the ImageNet test50 split of one model (CPU)."""
import sys, pandas as pd
from gridkit import config, screen as S, split as SP, collect as C
m = sys.argv[1]; out = sys.argv[2]
items = S.load_clean(m, "imagenet", config.DATA / "imagenet"); dev, test = SP.split_items(items, 30, 50)
T = C.summary(m, "imagenet", "test50", test); T.to_csv(out, index=False)
pd.set_option("display.width", 220); print(T[["setting", "n_items", "R", "cers_S", "cers_rand_max", "cers_rank_p", "ncs_S", "ncs_rand_max", "ncs_rank_p", "collapse_S"]].round(3).to_string(index=False))
