# E25 result (2026-12-03; P1 full 3886262; collect_e25_e3.py -> out/E25_per_group.csv, E25_two_level_ci.csv)
10 bootstrap resamples of the 400 per-strip discovery scores, top-100 of each, 199 items, RKC + RSC (beta 3).
- Re-found groups share 96-98 of 100 heads with the paper's group (min 94); scores vary little (sd <= 0.026):
  cm-ref-qsp RKC 0.44 (0.42-0.46), RSC 0.84; co-ref-qsp 0.24 (0.22-0.28), 0.72; cm-ref-last 0.02, -0.01; co-ref-last 0.02, 0.11.
- Two-level bootstrap (groups x items, 2000 draws), question words minus last token:
  comics RKC +0.42 [0.36, 0.49], RSC +0.84 [0.80, 0.87]; COCO RKC +0.22 [0.17, 0.27], RSC +0.62 [0.59, 0.65].
  -> The reading-place difference survives discovery uncertainty (no interval comes near 0).
