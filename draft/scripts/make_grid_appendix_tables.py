"""Writes appendix/tab_heldout.tex and appendix/tab_4b.tex: per setting, S / random mean / rank p for CERS_grid (beta=3) and NCS_grid
(knockout), fraction of ceiling. Inputs: ../logs/clean_v3/{heldout_scores_R250.csv, m4b_scores_R100.csv}."""
from pathlib import Path
import pandas as pd
L = Path(__file__).resolve().parents[2] / "logs" / "clean_v3"; A = Path(__file__).resolve().parents[1] / "appendix"
ORDER = [f"{c}_{q}_{s}" for c in ("comics", "coco") for q in ("ordinal", "referring") for s in ("last", "out", "qspan")]
short = lambda s: s.replace("comics", "cm").replace("coco", "co").replace("ordinal", "ord").replace("referring", "ref").replace("qspan", "qsp").replace("_", "-")
f2 = lambda v: (f"{v:.2f}".replace("0.", ".") if v >= -0.005 else f"$-${abs(v):.2f}".replace("0.", "."))
f3 = lambda v: f"{v:.3f}".replace("0.", ".")
for src, out in (("heldout_scores_R250.csv", "tab_heldout.tex"), ("m4b_scores_R100.csv", "tab_4b.tex")):
    d = pd.read_csv(L / src); rows = []
    for s in ORDER:
        g = d[d.setting == s]; cells = []
        for m in ("cers_norm", "ncs_norm"):
            v = g[g.set == "S"][m].iloc[0]; r = g[g.set != "S"][m]
            cells += [f2(v), f2(r.mean()), f3(((r >= v).sum() + 1) / (len(r) + 1))]
        rows.append(f"{short(s)} & " + " & ".join(cells) + r" \\")
    (A / out).write_text("\n".join([r"\begin{tabular}{lcccccc}", r"\toprule",
        r"& \multicolumn{3}{c}{$\mathrm{CERS}_{\mathrm{grid}}$, $\beta{=}3$} & \multicolumn{3}{c}{$\mathrm{NCS}_{\mathrm{grid}}$} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Setting & $S$ & random & $p$ & $S$ & random & $p$ \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n")
    print("wrote", out, len(d[d.set != 'S']) // 12, "random sets per setting")

# 400-item NCS on all items vs the 307 items without a text/elimination leak (experiments/73_clean_v3/restrict400.py)
d = pd.read_csv(L / "restrict400_summary.csv"); rows = []
for s in ORDER:
    r = d[d.setting == s].iloc[0]
    rows.append(f"{short(s)} & {f3(r.ncs_all) if r.ncs_all >= 0 else '$-$' + f3(-r.ncs_all)} & {f3(r.ncs_p_all)} & {f3(r.ncs_clean)} [{f3(r.ncs_lo_clean) if r.ncs_lo_clean >= 0 else '$-$' + f3(-r.ncs_lo_clean)}, {f3(r.ncs_hi_clean)}] & {f3(r.ncs_rand_clean)} & {f3(r.ncs_p_clean)} & {int(r.nR)} \\\\")
(A / "tab_legacy_clean.tex").write_text("\n".join([r"\begin{tabular}{lcccccc}", r"\toprule",
    r"& \multicolumn{2}{c}{all 400 items} & \multicolumn{3}{c}{307 leak-free items} & \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
    r"Setting & $S$ & $p$ & $S$ [95\% CI] & random & $p$ & $R$ \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]) + "\n")
print("wrote tab_legacy_clean.tex")
