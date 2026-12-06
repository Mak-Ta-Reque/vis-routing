# E6b result (2026-12-05, final 2026-12-06 with all 212 units; Qwen3.5-9B, all 896 heads; collect_disc.py -> out/E6B_discovery.csv, collect_eval.py -> out/E6b_eval.csv)
Corrected DeltaNet head finding (instance hooks, exact value-form decomposition, write-gate edits; headfinder library unchanged).
Screen: 218 of 248 grids clean for Qwen3.5-9B (thinking off); tests on the first 100; k = 78 hybrid (8.7% of 896).
| group | DeltaNet heads | RKC (random mean / max) | RSC (random mean / max) |
| cm-ref-qsp hybrid | 24/78 | 0.60 (0.005 / 0.008) | 0.72 (-0.05 / -0.01) |
| co-ref-qsp hybrid | 27/78 | 0.64 (0.006 / 0.008) | 0.74 (-0.02 / 0.01) |
| cm-ord-qsp hybrid | 55/78 | 0.41 | 0.64 |
| co-ord-qsp hybrid | 56/78 | 0.37 | 0.60 |
| last-token hybrid (4) | 22-75/78 | 0.004-0.018 | 0.05-0.14 |
| cm-ref-qsp DeltaNet-only | 78/78 | 0.008 (0.001) | 0.06 (-0.01) |
| co-ref-qsp DeltaNet-only | 78/78 | 0.008 (0.001 / 0.002) | 0.05 (-0.01) |
| cm-ref-qsp full-only | 0/11 | 0.40 (0.02 / 0.04) | 0.46 (-0.03 / 0.18) |
| co-ref-qsp full-only | 0/11 | 0.38 (0.02 / 0.05) | 0.51 (-0.01 / 0.09) |
All question-word hybrid groups beat all 20 random groups (p = 0.048); DeltaNet-only groups are above their (near-zero) random groups
but block and steer almost nothing; 11 full-attention heads give most of the hybrid effect.
Sanity (4 grids): hiding ALL image tokens from all 768 DeltaNet heads leaves P(correct) at 0.94-1.00; from the 128 full-attention heads
0.15-0.38.
-> DeltaNet heads read the image (discovery shares up to 0.19, many enter the top-78) but do not carry it to the answer; in Qwen3.5-9B the
image reaches the answer through the 8 full-attention layers. Adding DeltaNet heads to the pool does not find additional causal heads.
