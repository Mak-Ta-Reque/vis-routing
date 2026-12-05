"""E14 collect: per-layer hook check (A) and steered-head attention at beta 3 vs 1e4 (B). Writes out/E14_layers.csv, out/E14_attention.csv."""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
D = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/abka03/Projects/vis-head/logs/e14_gemma4"); O = Path(sys.argv[2] if len(sys.argv) > 2 else "/mnt/abka03/Projects/vis-head/icml2027/out")
rows = []
for f in sorted(glob.glob(str(D / "A" / "*.json"))):
    d = json.load(open(f)); L = d["layers"]
    for r in d["rows"]: rows.append({**r, "type": L[r["layer"]]["type"], "kv_shared": L[r["layer"]]["kv_shared"], "item": Path(f).stem})
a = pd.DataFrame(rows)
la = a.groupby(["beta", "type", "kv_shared"]).agg(n_layers=("layer", "nunique"), share_before=("share_cell0_before", "mean"), share_after=("share_cell0_after", "mean"),
                                               min_max_change=("max_abs_change", "min"), nonfinite=("nonfinite", "sum"), letter_mass=("letter_mass", "mean")).reset_index()
la.to_csv(O / "E14_layers.csv", index=False); print(la.round(3).to_string(index=False))
print("layers with max change < 1e-3:", a[a.max_abs_change < 1e-3][["beta", "layer"]].drop_duplicates().values.tolist())
rows = []
for f in sorted(glob.glob(str(D / "B" / "*" / "*.json"))):
    d = json.load(open(f))
    for r in d["rows"]: rows.append({"setting": d["setting"], **r})
b = pd.DataFrame(rows); bb = b.groupby(["setting", "beta"])[["target", "other_cells", "image", "text", "letter_mass", "nonfinite_heads"]].mean().reset_index()
bb["broken_rate"] = b.assign(br=b.letter_mass < 0.9).groupby(["setting", "beta"]).br.mean().values
bb.to_csv(O / "E14_attention.csv", index=False); print(bb.round(3).to_string(index=False))
