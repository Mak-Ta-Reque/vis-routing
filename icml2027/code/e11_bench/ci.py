"""E11 95% bootstrap intervals (items resampled within each benchmark, 2000 draws, seed 0) for RSC, RKC, steering rate and knockout rate.
Per (benchmark, setting) and for the mean over benchmarks per setting and per reading place. CPU only.
Usage: E11_OUT_PREFIX=E11 python ci.py   (reads out/<prefix>_per_item.csv.gz, writes out/<prefix>_ci.csv)"""
import os
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path("/mnt/abka03/Projects/vis-head/icml2027/out"); PFX = os.environ.get("E11_OUT_PREFIX", "E11")
MET = {"RSC": "cers_norm", "RKC": "ncs_norm", "steer_rate": "steer_rate", "ko_rate": "ko_rate"}
PCT = {"steer_rate", "ko_rate"}; B = 2000
P = pd.read_csv(OUT / f"{PFX}_per_item.csv.gz"); rng = np.random.default_rng(0)
benches = sorted(P.benchmark.unique())
# one shared set of item draws per benchmark, so all settings and metrics use the same resamples
items = {b: np.sort(P[P.benchmark == b].item.unique()) for b in benches}
draws = {b: rng.integers(0, len(items[b]), size=(B, len(items[b]))) for b in benches}


def boot(b, vals):
    """vals: array aligned with items[b] (NaN = item dropped); returns B bootstrap means."""
    x = vals[draws[b]]; return np.nanmean(x, axis=1)


rows = []
for s, gs in P.groupby("setting"):
    src = gs.source.iloc[0]; per_b = {}
    for b in benches:
        g = gs[gs.benchmark == b].set_index("item").reindex(items[b])
        for name, col in MET.items():
            v = g[col].to_numpy(float) * (100 if name in PCT else 1); bt = boot(b, v); per_b[(b, name)] = bt
            rows.append({"setting": s, "source": src, "benchmark": b, "metric": name, "mean": np.nanmean(v),
                         "lo": np.percentile(bt, 2.5), "hi": np.percentile(bt, 97.5), "n": int(np.isfinite(v).sum())})
    for name in MET:
        bt = np.mean([per_b[(b, name)] for b in benches], axis=0); m = np.mean([r["mean"] for r in rows if r["setting"] == s and r["metric"] == name and r["benchmark"] in benches])
        rows.append({"setting": s, "source": src, "benchmark": "mean", "metric": name, "mean": m,
                     "lo": np.percentile(bt, 2.5), "hi": np.percentile(bt, 97.5), "n": len(benches)})
C = pd.DataFrame(rows); C.to_csv(OUT / f"{PFX}_ci.csv", index=False)
M = C[C.benchmark == "mean"].copy(); M["txt"] = M.apply(lambda r: f"{r['mean']:.2f} [{r.lo:.2f}, {r.hi:.2f}]" if r.metric in ("RSC", "RKC") else f"{r['mean']:.0f} [{r.lo:.0f}, {r.hi:.0f}]", axis=1)
pd.set_option("display.width", 250)
print("mean over benchmarks, 95% bootstrap interval"); print(M.pivot(index="setting", columns="metric", values="txt")[list(MET)].to_string())
