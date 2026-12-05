# E16 result (2026-12-05; discovery 3902923, test P1 3905979; collect: code/p1_grid/collect_e16.py -> out/E16_summary.csv)
Gradient x activation head finder (no attention read), top-100 per setting, 20 layer-matched random groups, 199 items.
| group | RKC (random mean / max, p) | RSC (random mean / max, p) | shared heads with attention groups (last / answer / question words) |
| e16 comics referring | 0.30 (0.00 / 0.01, 0.048) | 0.73 (-0.15 / 0.14, 0.048) | 13 / 26 / 29 |
| e16 coco referring | 0.04 (0.00 / 0.01, 0.048) | 0.73 (-0.17 / 0.35, 0.048) | 21 / 31 / 27 |
| e16 comics ordinal | 0.04 (0.01 / 0.02, 0.048) | 0.65 (-0.08 / 0.33, 0.048) | 13 / 18 / 19 |
| e16 coco ordinal | 0.02 (0.01 / 0.03, 0.33) | 0.04 (0.22 / 0.58, 0.71) | 4 / 11 / 14 |
-> A finder that does not read attention gives mostly DIFFERENT heads (4-31 of 100 shared). Three of its four groups steer like the
question-word / answer groups (0.65-0.73); blocking is weak except comics-referring (0.30, vs 0.44 for the attention cm-ref-qsp group).
Steering needs fewer, more replaceable heads than blocking (cf. E10); the attention read at the question words finds heads that block.
