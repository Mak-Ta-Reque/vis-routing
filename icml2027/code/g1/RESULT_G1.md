# G1 result: heads chosen by their causal effect (Qwen3-VL-8B; 2026-12-09 collect; Pegasus search 3977798-99, eval 3980728-29)
Greedy forward search over 305 candidates (top-60 of 12 attention + 4 gradient rankings), proxy on the first 24 grids (2 rotations),
up to 24 heads, separately for knockout and steering. Evaluated on the other 175 grids (never used in the search); normalised RKC/RSC
as in the main table; collect_g1.py -> out/G1_scores.csv, G1_summary.csv. 95% CI: item bootstrap.
| group | RKC | RSC | best attention top-k (RKC / RSC) | 10 layer-matched random (max RKC / RSC) |
| greedy knockout k=8  | 0.149 [0.107, 0.195] | 0.481 | 0.036 / 0.552 | 0.001 / 0.105 |
| greedy knockout k=24 | 0.413 [0.351, 0.480] | 0.792 | 0.227 / 0.619 | 0.008 / 0.326 |
| greedy steering k=8  | 0.001 | 0.719 [0.688, 0.750] | 0.036 / 0.552 | 0.001 / 0.141 |
| greedy steering k=24 | 0.010 | 0.870 [0.847, 0.891] | 0.227 / 0.619 | 0.009 / 0.105 |
All four beat all 10 random groups on their own objective (rank p = 1/11). Overlap knockout vs steering set: 0/8, 8/24.
Layers: knockout k=8 in 15, 17, 18; steering k=8 in 19-23. 22/24 knockout heads (19/24 steering) are in some attention top-100 group.
Dev proxy (knockout): 0.000 at 1 head, 0.16 at 8, 0.37 at 24.
-> Choosing heads by effect needs far fewer heads (24 greedy ~ 100 attention-ranked for knockout). Blocking and steering use different
heads (mid vs late layers). The attention scores find the right pool, not the order of causal effect.
In paper: Sec 5 (how many heads), App G "Heads chosen by their effect", App H table, Limitations ("published scores" removed). Page updated.
