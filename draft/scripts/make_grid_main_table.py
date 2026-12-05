"""Writes sections/tab_grid_main.tex: CERS_grid (beta=3) and NCS_grid (knockout) of the 12 discovered head-sets on the main grid (199
items, R=250), the pre-registered held-out grid (187 items, R=250) and Qwen3-VL-4B (211 items, R=100). Cell = S as a fraction of the item
ceiling; bold = Holm-adjusted rank p < 0.05 over the 12 settings; * = S beats every random set (rank p at its floor).
Inputs: ../logs/clean_v3/{scores_r250_all12.csv, heldout_scores_R250.csv, m4b_scores_R100.csv}. Also prints a summary for the text."""
from pathlib import Path
import numpy as np, pandas as pd
L = Path(__file__).resolve().parents[2] / "logs" / "clean_v3"; OUT = Path(__file__).resolve().parents[1] / "sections" / "tab_grid_main.tex"
SRC = [("main", "scores_r250_all12.csv"), ("held-out", "heldout_scores_R250.csv"), ("4B", "m4b_scores_R100.csv")]
ORDER = [f"{c}_{q}_{s}" for c in ("comics", "coco") for q in ("ordinal", "referring") for s in ("last", "out", "qspan")]
short = lambda s: s.replace("comics", "cm").replace("coco", "co").replace("ordinal", "ord").replace("referring", "ref").replace("qspan", "qsp").replace("_", "-")
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for i, j in enumerate(o): run = max(run, (len(p) - i) * p[j]); adj[j] = min(run, 1)
    return adj
res = {}
for tag, f in SRC:
    d = pd.read_csv(L / f)
    for m in ("cers_norm", "ncs_norm"):
        S, ps, rmean, beatall = [], [], [], []
        for s in ORDER:
            g = d[d.setting == s]; v = g[g.set == "S"][m].iloc[0]; r = g[g.set != "S"][m]
            S.append(v); ps.append(((r >= v).sum() + 1) / (len(r) + 1)); rmean.append(r.mean()); beatall.append((r >= v).sum() == 0)
        res[(tag, m)] = dict(S=S, p=ps, adj=holm(ps), rmean=rmean, beat=beatall, R=len(r))
fmt = lambda v: (f"{v:.2f}".replace("0.", ".") if v >= 0 else f"$-${abs(v):.2f}".replace("0.", "."))
rows = []
for i, s in enumerate(ORDER):
    cells = []
    for m in ("cers_norm", "ncs_norm"):
        for tag, _ in SRC:
            r = res[(tag, m)]; c = fmt(r["S"][i]) + (r"$^{\ast}$" if r["beat"][i] else r"\phantom{$^{\ast}$}")
            cells.append(rf"\textbf{{{c}}}" if r["adj"][i] < 0.05 else c)
    rows.append(f"{short(s)} & " + " & ".join(cells) + r" \\")
OUT.write_text("\n".join([r"\begin{tabular}{lcccccc}", r"\toprule",
    r"& \multicolumn{3}{c}{$\mathrm{CERS}_{\mathrm{grid}}$ (steering, $\beta{=}3$)} & \multicolumn{3}{c}{$\mathrm{NCS}_{\mathrm{grid}}$ (necessity, knockout)} \\",
    r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
    r"Setting & main & held-out & 4B & main & held-out & 4B \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n")
print("wrote", OUT)
for k, r in res.items():
    print(k, "R", r["R"], "| Holm-sig:", [short(ORDER[i]) for i in range(12) if r["adj"][i] < .05], "| beat all:", sum(r["beat"]),
          "| random mean range %.3f..%.3f" % (min(r["rmean"]), max(r["rmean"])))
