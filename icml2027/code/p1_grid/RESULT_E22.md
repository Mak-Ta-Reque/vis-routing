# E22 result (2026-12-02; Pegasus P1 full 3886262; collect_e22.py -> out/E22_summary.csv, E22_per_set.csv)
Any-layer random groups (100 heads drawn from all layers, 20 per setting) vs the layer-matched random groups of the main table (20),
first 100 items, knockout RKC and steering RSC (beta=3).
| setting | S RKC / RSC | layer-matched RKC / RSC mean (sd, max) | any-layer RKC / RSC mean (sd, max) |
| cm-ref-qsp | 0.47 / 0.88 | 0.00 / -0.17 (0.08, 0.01) | 0.00 / -0.03 (0.07, 0.09) |
| co-ord-out | 0.35 / 0.79 | 0.00 / -0.12 (0.10, 0.09) | 0.00 / -0.05 (0.08, 0.10) |
| cm-ord-last | 0.00 / 0.31 | 0.00 / -0.13 (0.07, 0.02) | 0.00 / 0.03 (0.17, 0.52) |
| co-ref-last | 0.02 / 0.11 | 0.00 / 0.03 (0.12, 0.30) | 0.00 / 0.06 (0.11, 0.31) |
- Knockout: both random kinds score ~0; the control choice does not matter for RKC.
- Steering: any-layer groups score higher on average (+0.07 to +0.19) and, for cm-ord-last, spread twice as wide; the best any-layer
  group (0.52) beats cm-ord-last S (0.31). So depth explains part of the random steering spread, and a steering claim against
  unmatched random heads can flip. Question-word / answer groups stay far above both controls.
