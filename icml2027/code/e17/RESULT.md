# E17 result (2026-12-05; Gemma-4-E4B, k=29; swap 3889594, ksweep 3889595/3904131/3916907; collect_e17.py -> out/E17_swap.csv, E17_ksweep*.csv)
Gate: no-op patch exact (<= 9e-4), output swap of ALL heads with the gray-target run = the gray input (0.228 vs 0.228).
## Output swap / split swap (100 test items; NCS as a fraction of the image-edit effect; 10 random groups for 4 settings, p floor 0.09)
- Output swap: all 12 groups carry the target-cell content: question-word / answer groups 1.00-1.06, last-token groups 0.66-0.95;
  random groups 0.00-0.04 (max 0.19); all 4 tested groups p = 0.09.
- Look (reference attention weights, own values): answer groups 0.84-0.98, cm-ref-qsp 0.76, other question-word 0.23-0.57,
  last-token 0.27-0.91. Pass on (own weights, reference values at the image): question-word / answer groups 0.34-0.53, last-token ~0.
- As on Qwen3-VL-8B: last-token heads carry the cell when their outputs are swapped although knockout of their attention does not
  block; their effect sits in where they look, not in what they read.
## Head count (50 items, 10 random groups per k), mean per reading place
| k | 1 | 2 | 4 | 8 | 16 | 29 |
| RKC question words | 0.00 | 0.01 | 0.43 | 0.50 | 0.60 | 0.43 |
| RKC answer | 0.06 | 0.23 | 0.55 | 0.47 | 0.39 | 0.50 |
| RKC last token | 0.00 | 0.00 | -0.01 | -0.01 | -0.01 | -0.01 |
| RSC question words | 0.13 | 0.23 | 0.53 | 0.61 | 0.73 | 0.83 |
| RSC answer | 0.29 | 0.41 | 0.45 | 0.59 | 0.59 | 0.73 |
Random groups: RKC <= 0.04, RSC -0.27 to 0.03. -> On Gemma-4 a few heads already block (4 heads, 1.2% of 336, give RKC 0.43-0.55);
on Qwen3-VL-8B blocking needs ~63 of 1,152. Steering grows up to 29 heads. Last-token groups never block.
