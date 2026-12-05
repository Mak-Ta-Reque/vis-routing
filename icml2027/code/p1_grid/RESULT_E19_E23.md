# E19 + E23 results (2026-12-02; Pegasus 3883272 / 3883273; collect_e19_e23.py -> out/E19_summary.csv, out/E23_summary.csv)
## E19 screen sensitivity: the 49 grids that fail the leak screen (20 near pass, 17 leak, 12 weak), 12 groups x 20 random
- Near-pass grids behave like clean ones: all 8 question-word/answer groups block (RKC 0.40-0.83, random ~0.00, p = 0.048) and
  steer (RSC 0.49-0.84, p <= 0.095). Last-token groups do not block (<= 0.03).
- Leak grids (the model answers without the cell): knockout mostly vanishes (0.01-0.32), steering stays (0.47-0.87).
- Weak grids (full-grid accuracy < 0.9): random groups also block (0.22-0.34), so knockout is no longer specific (p up to 0.095).
  -> The screen removes items where knockout cannot work (leak) and items where any head group harms the answer (weak).
## E23 other removals (100 items, 4 settings, S vs 20 layer-matched random groups)
| group | mean-ablation drop | resample drop | knockout question rows | last row only | all rows |
| co-ord-out | 0.53 | 0.77 | 0.33 | 0.00 | 0.35 |
| cm-ref-qsp | 0.65 | 0.77 | 0.42 | 0.00 | 0.47 |
| cm-ord-last | 0.57 | 0.78 | 0.00 | 0.00 | 0.00 |
| co-ref-last | 0.04 | 0.25 | 0.01 | 0.00 | 0.02 |
Random groups: drops <= 0.006, knockout 0.00; all four S beat all 20 random groups on both ablations (p = 0.048).
- Removing the heads' OUTPUT after the image (mean or resample ablation) hurts for question-word/answer groups and also for the
  last-token group cm-ord-last, which knockout does not hurt: its heads carry the cell content but take it from elsewhere when
  their attention to the cell is cut (consistent with the output-swap result in App. A.7).
- Knockout acts while the heads read the question: limited to the question-word rows it gives 94% / 89% of the full effect;
  limited to the last row it gives nothing.
