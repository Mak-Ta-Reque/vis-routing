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
## Gemma-4-E4B (2026-12-07; 3977795; collect_g2_gridkit.py, raw p units, 100 items, k=29 -> halves 14-15)
One unit (comics_ordinal_last A) lost: worker 1 crashed at start (triton 'CompiledKernel' has no attribute 'module') after claiming it;
rerun 3994275 done 12-08 (all 12 settings collected; cm-ord-last blocks nothing, RKC -0.005). Question-word and answer groups (8):
| | S | random half / S | share A+B (odd/even) | share, random splits |
| RKC | 0.24-0.60 | 0.21-0.51 | 0.39-1.81, median 0.88 | 0.42-1.03, median 0.63 |
| RSC | 0.53-0.87 | 0.35-0.65 | 0.44-1.59, median 0.72 | 0.71-1.30, median 0.88 |
In 6 of 8 groups one odd/even half alone gives 0.57-1.78 of the full knockout.
-> On Gemma-4 knockout is closer to additive than on Qwen (0.63 vs 0.25) and a few heads carry most of the block (cf. 4 heads block).
In paper: App. G "Halves of a group" + Sec 5 clause; page updated.
## LLaVA-1.5-7B head-count sweep (3977797 + follow-on 3983483; 2026-12-08; out/G2_ksweep_llava_1_5_7b.csv; raw p, 50 items, 5 random/k)
| reading place | k=4 | 16 | 45 | 89 | beats all random at 89 |
| question words RKC | 0.000 | 0.001 | 0.025 | 0.097 | 4/4 |
| answer RKC | -0.001 | 0.000 | 0.021 | 0.051 | 4/4 (also 4/4 at 16 and 45, tiny values) |
| last token RKC | 0 | 0 | 0 | 0 | - |
Steering weak and non-monotone (qsp 0.055 at 45, -0.001 at 89). -> knockout needs many heads on LLaVA too, still rising at 89.
In paper: App. G "A third model family"; page section 4.
