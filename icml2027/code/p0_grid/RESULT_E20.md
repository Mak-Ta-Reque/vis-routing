# E20 result (2026-12-03; P0 jobs 3889599 discovery, 3899410 eval; collect_e20.py -> out/E20_summary.csv)
Region-free control: top-100 heads by TOTAL image attention at the question words (no target region), 400 strips per corpus,
20 layer-matched random groups, all 199 items.
| | region-free comics | region-free COCO | paper cm-ref-qsp | paper co-ref-qsp |
| RKC | 0.15 (random 0.00, p = 0.048) | 0.13 (p = 0.048) | 0.48 | 0.28 |
| RSC | 0.42 (random 0.15, max 0.46, p = 0.095) | 0.33 (random 0.18, max 0.61, p = 0.24) | 0.88 | 0.73 |
Overlap with the paper's referring question-word group: 70 (comics) and 77 (COCO) of 100 heads.
-> Heads that look at the image a lot block somewhat, but a third to half as much as heads that look at the asked region, and they
do not steer reliably better than random heads. The target region in the discovery score matters; the 23-30 heads it changes carry
much of the effect.
