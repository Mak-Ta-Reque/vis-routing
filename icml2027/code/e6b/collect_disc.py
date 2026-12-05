"""E6b discovery summary: per setting, composition of the hybrid top-78 (DeltaNet vs full-attention), overlap of the exact vs
headfinder-approx DeltaNet top-78, mean read share by layer kind, max reconstruction error. Writes icml2027/out/E6b_discovery.csv."""
import glob
import numpy as np, pandas as pd
D = "/mnt/abka03/Projects/vis-head/logs/e6b/disc"; O = "/mnt/abka03/Projects/vis-head/icml2027/out"
FULL = [3, 7, 11, 15, 19, 23, 27, 31]                                  # Qwen3.5-9B full-attention layers (full_attention_interval 4)
nh = lambda l: 16 if l in FULL else 32
rows = []
for corpus in ("comics", "coco"):
    fs = sorted(glob.glob(f"{D}/{corpus}/strip_*.npz")); Z = [np.load(f) for f in fs]
    err = max(float(z["max_recon_err"]) for z in Z)
    for q in ("ordinal", "referring"):
        for src in ("last", "qspan"):
            ex = np.nanmean([z[f"{q}_{src}_exact"] for z in Z], 0); ap = np.nanmean([z[f"{q}_{src}_approx"] for z in Z], 0)
            heads = [(l, h) for l in range(32) for h in range(nh(l))]
            top = sorted(heads, key=lambda x: -ex[x])[:78]
            dl = [x for x in heads if x[0] not in FULL]
            te = set(sorted(dl, key=lambda x: -ex[x])[:78]); ta = set(sorted(dl, key=lambda x: -ap[x])[:78])
            rows.append({"setting": f"{corpus}_{q}_{src}", "n_strips": len(Z), "top78_delta": sum(x[0] not in FULL for x in top), "top78_full": sum(x[0] in FULL for x in top),
                         "top10": ";".join(f"L{l}H{h}{'d' if l not in FULL else 'f'}" for l, h in top[:10]),
                         "mean_share_full": float(np.nanmean([ex[x] for x in heads if x[0] in FULL])), "mean_share_delta": float(np.nanmean([ex[x] for x in dl])),
                         "max_share_delta": float(max(ex[x] for x in dl)), "delta_top78_exact_vs_approx_overlap": len(te & ta), "max_recon_err": err})
d = pd.DataFrame(rows); d.to_csv(f"{O}/E6b_discovery.csv", index=False); pd.set_option("display.width", 250); print(d.drop(columns="top10").round(3).to_string(index=False)); print(d[["setting", "top10"]].to_string(index=False))
