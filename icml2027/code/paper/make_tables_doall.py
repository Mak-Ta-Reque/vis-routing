"""LaTeX tables for the "do all" appendix (2026-12-02): E11 (7 benchmarks), E12 (COCO captioning), E26 (language side effects).
Reads icml2027/out/*.csv; writes draft/appendix/tab_e11.tex, tab_e12.tex, tab_e26.tex. Usage: python make_tables_doall.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

R = Path("/mnt/abka03/Projects/vis-head"); O = R / "icml2027/out"; A = R / "draft/appendix"
NAMES = {"imagenet": "ImageNet", "vaw": "VAW", "countbench": "CountBenchQA", "cvbench": "CV-Bench", "mathvista": "MathVista",
         "mmstar": "MMStar", "spatial457": "Spatial457"}
f2 = lambda v: f"{v:.2f}".replace("-0.00", "0.00")


def e11():
    q = pd.read_csv(O / "E11_summary.csv"); g = pd.read_csv(O / "E11_gemma4_summary.csv")
    lines = [r"\begin{table}[h]", r"\centering\small", r"\setlength{\tabcolsep}{3.5pt}",
             r"\caption{Seven benchmarks as grids (E11): steering \rsc{} ($\beta{=}3$) and knockout \rkc{}, mean over the four groups of each "
             r"reading place (q = question words, a = answer, l = last token). $n$ = screened test items (Qwen3-VL-8B / Gemma-4-E4B).}",
             r"\label{tab:e11}", r"\begin{tabular}{lr ccc ccc r ccc ccc}", r"\toprule",
             r" & \multicolumn{7}{c}{Qwen3-VL-8B (100 heads)} & \multicolumn{7}{c}{Gemma-4-E4B (29 heads)}\\",
             r"\cmidrule(lr){2-8}\cmidrule(lr){9-15}",
             r"Benchmark & $n$ & \multicolumn{3}{c}{\rsc{} q / a / l} & \multicolumn{3}{c}{\rkc{} q / a / l} & $n$ & \multicolumn{3}{c}{\rsc{} q / a / l} & \multicolumn{3}{c}{\rkc{} q / a / l}\\",
             r"\midrule"]
    for b in NAMES:
        row = [NAMES[b]]
        for d in (q, g):
            x = d[d.benchmark == b]
            if x.empty: row += ["--"] * 7; continue
            m = x.groupby("source")[["RSC", "RKC"]].mean()
            row += [str(int(x.n_rkc.max()))] + [f2(m.loc[s, "RSC"]) for s in ("qspan", "out", "last")] + [f2(m.loc[s, "RKC"]) for s in ("qspan", "out", "last")]
        lines.append(" & ".join(row) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (A / "tab_e11.tex").write_text("\n".join(lines) + "\n")


def e12():
    d = pd.read_csv(O / "E12_summary.csv"); short = lambda s: s
    lines = [r"\begin{table}[h]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Object captioning on 400 COCO photos (E12, Qwen3-VL-8B, 100 heads). Knockout: hide one object box from the heads "
             r"while the model writes a free caption; \rkc$_\text{cap}$ is the drop in naming that object, as a fraction of the effect of "
             r"graying the box (607 objects). Steering ($\beta{=}3$): point the heads at one of two objects and ask for the main object "
             r"(640 objects). Rate = share of answers that lose (knockout) or name only (steering) the object; control = the same edit on "
             r"another box. $p$ = one-sided rank against 10 layer-matched random groups (lowest possible 0.09).}",
             r"\label{tab:e12}", r"\begin{tabular}{l cc c cc c}", r"\toprule",
             r"Group & \rkc$_\text{cap}$ [95\% CI] & rate / control & $p$ & \rsc$_\text{cap}$ [95\% CI] & rate & $p$\\", r"\midrule"]
    for _, r in d.iterrows():
        pk = "" if pd.isna(r.RKC_rank_p) or r.RKC_rank_p == "" else f"{float(r.RKC_rank_p):.2f}"
        ps = "" if pd.isna(r.RSC_rank_p) or r.RSC_rank_p == "" else f"{float(r.RSC_rank_p):.2f}"
        lines.append(rf"\texttt{{{r.setting}}} & {f2(r.RKC_cap)} [{f2(r.RKC_lo)}, {f2(r.RKC_hi)}] & {100*r.ko_rate:.0f}\% / {100*r.ko_rate_ctrl:.0f}\% & {pk} & "
                     rf"{f2(r.RSC_cap)} [{f2(r.RSC_lo)}, {f2(r.RSC_hi)}] & {100*r.st_rate:.0f}\% & {ps}\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (A / "tab_e12.tex").write_text("\n".join(lines) + "\n")


def e26():
    d = pd.read_csv(O / "E26_summary.csv"); d["rank_p"] = pd.to_numeric(d["rank_p"], errors="coerce"); d["rand_mean"] = pd.to_numeric(d["rand_mean"], errors="coerce")
    lines = [r"\begin{table}[h]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Do the head edits harm language tasks? (E26, Qwen3-VL-8B, 1{,}000 MMLU and 500 HotpotQA questions.) Change of "
             r"accuracy (MMLU) and exact match (HotpotQA) in points against the same input without the edit: range over the 12 found groups, "
             r"mean of the layer-matched random groups (10 for the photo edits, 20 for the ablation), and the number of the 4 tested settings "
             r"whose found group is worse than every random group. Without a photo, the edits leave every output bit-identical (12 groups "
             r"$\times$ 4 edits, 100 questions each).}",
             r"\label{tab:e26}", r"\begin{tabular}{l ccc ccc}", r"\toprule",
             r" & \multicolumn{3}{c}{MMLU accuracy} & \multicolumn{3}{c}{HotpotQA exact match}\\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Edit & found [min, max] & random & worse & found [min, max] & random & worse\\", r"\midrule"]
    pa = d[d.cond == "photo_attach"]
    pm = pa[(pa.bench == "mmlu") & (pa.metric == "acc")].iloc[0]; ph = pa[(pa.bench == "hotpotqa") & (pa.metric == "em")].iloc[0]
    lines.append(rf"Attach the photo (no edit) & \multicolumn{{3}}{{c}}{{{100*pm.delta:+.1f}}} & \multicolumn{{3}}{{c}}{{{100*ph.delta:+.1f}}}\\")
    label = {("B", "knockout"): r"Photo + knockout ($-10^4$)", ("B", "steer_b3"): r"Photo + steering $\beta{=}3$", ("B", "steer_b1e4"): r"Photo + steering $\beta{=}10^4$",
             ("B", "turn_down_b1e4"): r"Photo + turn-down edit", ("C", np.nan): r"Zero the heads, text only"}
    for (c, e), name in label.items():
        x = d[(d.cond == c) & ((d.edit == e) if isinstance(e, str) else d.edit.isna())]
        row = [name]
        for b, m in (("mmlu", "acc"), ("hotpotqa", "em")):
            y = x[(x.bench == b) & (x.metric == m)]; r = y.dropna(subset=["rank_p"])
            floor = 1 / 11 if c == "B" else 1 / 21
            row += [rf"[{100*y.delta.min():+.1f}, {100*y.delta.max():+.1f}]", f"{100*r.rand_mean.mean():+.1f}", f"{int((r.rank_p <= floor + 1e-9).sum())}/4"]
        lines.append(" & ".join(row) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (A / "tab_e26.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    e11(); e12(); e26(); print("wrote tab_e11.tex tab_e12.tex tab_e26.tex")
