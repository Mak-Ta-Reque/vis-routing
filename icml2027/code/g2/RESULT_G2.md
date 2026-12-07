# G2 result: halves of a head group (redundancy)
## Qwen3-VL-8B (2026-12-07; Pegasus 3977794; collect_g2_qwen.py -> out/G2_halves_qwen.csv)
Top-100 group S of each of the 12 settings split into A (odd ranks) / B (even ranks) and 5 random 50/50 splits; knockout (RKC) and
steering (RSC, beta 3), normalised by the item ceilings, first 100 main items. share = (score(A) + score(B)) / score(S).
Question-word and answer groups (8 settings):
| | full group S | random half | share A+B (odd/even) | share, random splits |
| RKC | 0.16-0.46 | 0.02-0.05 (8-27% of S) | 0.10-0.55, median 0.23 (every 95% CI upper end < 0.72) | 0.16-0.54, median 0.25 |
| RSC | 0.50-0.88 | 0.21-0.50 (42-59% of S) | 0.69-1.19, median 1.04 | 0.84-1.17, median 0.92 |
Last-token groups block ~0 (S <= 0.02), so their shares are noise.
-> Knockout is far from additive: the heads back each other up, a cell is blocked only once most of the group is cut off, whichever
heads remain (odd/even and random splits agree). Steering adds up head by head. In paper: Section 5 (how many heads), App. G
"Halves of a group"; Limitations no longer lists redundancy. Page updated.
## LLaVA-1.5-7B (3977796; collect_g2_gridkit.py; raw p units, 50 items) -- preliminary, not in paper
Knockout effects are tiny (S raw 0.00-0.16); shares are noisy (strongest: cm-ref-qsp 0.49, random 0.47-1.07; co-ref-qsp 1.04).
## Gemma-4-E4B (3977795) -- running
