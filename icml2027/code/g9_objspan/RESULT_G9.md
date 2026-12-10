# G9 result: the referring question-word heads are object heads (Qwen3-VL-8B; 2026-12-10)
Pegasus: test 4028801, disc 4030152-53, eval 4032963 (timeout 12 h) + 4032964 + finishing job 4043166 (4 random groups of comics
name_last / refq_frame; scores below use 104 of 108 groups -> R for those two settings is 9 and 7 of 10). collect_g9.py ->
out/G9_overlap.csv, G9_scores.csv. 600 strips per corpus, top-100 groups, 199 grids, normalised RKC / RSC (beta 3).
## Overlaps (shared heads of 100; comics / COCO)
refq_full vs published referring-qspan 98 / 99 (rho 0.999 / 1.000) -> the strip copy reproduces the published heads.
name_span (name alone) vs referring-qspan 84 / 84; vs refq_name 91 / 88; vs ordinal-qspan 65 / 65.
refq_frame ("Find the.") vs ordinal-qspan 79 / 76.  name_last vs referring-last 87 / 84.
## Causal scores (comics / COCO)
| group | RKC | RSC | random (max RKC / max RSC) |
| name_span | 0.522 / 0.431 | 0.895 / 0.874 | 0.005 / 0.14, 0.33 (R=20; beats all 20 on both) |
| refq_name | 0.491 / 0.396 | 0.872 / 0.862 | 0.006 / 0.26, 0.02 (R=10; beats all) |
| refq_frame | 0.113 / 0.080 | 0.365 / 0.279 | 0.008 / 0.47, 0.39 (steering NOT above random) |
| name_last | 0.050 / 0.023 | 0.364 / 0.137 | 0.007 / 0.36, 0.32 |
-> Heads that block and steer read the image while the model reads the object's NAME; the question frame recruits weak heads that
overlap the ordinal question-word heads. Separates direct-object heads (referring question words) from question-frame heads.
In paper: Sec 5 "Heads read at the question or the answer block the region" (3 sentences), App G "Heads read at the object name".
Page section 2 updated (b8131d5).
