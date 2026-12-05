# E18 result (2026-12-02; Pegasus 3886262 P1 full; collect_e18.py -> out/E18_dip.csv, E18_dip_attention.csv, E18_cm_ord_last.csv)
## k=50 dip (knockout RKC, 199 items)
| setting | top40 | top50 | top63 | ranks 41-50 alone | top50 without head 18.14 |
| co-ref-qsp | 0.21 | 0.15 | 0.24 | 0.00 | 0.30 (rank 44) |
| cm-ref-qsp | 0.27 | 0.16 | 0.25 | 0.00 | 0.32 (rank 45) |
| co-ord-qsp | 0.09 | 0.05 | 0.14 | 0.00 | 0.08 (rank 41) |
| cm-ord-qsp | 0.08 | 0.05 | 0.10 | 0.00 | 0.08 (rank 44) |
One head, layer 18 head 14, sits at rank 41-45 in all four question-word rankings. Adding it to the group halves knockout; every
other leave-one-out changes RKC by <= 0.03. Alone, ranks 41-50 do nothing. Its unedited attention is not unusual (0.045 on the target
cell, 0.027 on each other cell; first 50 items). So the dip is caused by one head whose knockout counteracts the others (a
compensating head), not by noise. From k=63 on, the added heads outweigh it.
## cm-ord-last steering (RSC beta=3, 100 items, 10 layer-matched random groups each)
top-5: 0.25 (random mean -0.03, max 0.13, p = 0.09); top-20: 0.25 (random mean 0.00, max 0.20, p = 0.09).
The steering effect of cm-ord-last is carried by its top 5 heads.
