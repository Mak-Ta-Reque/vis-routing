# P1 grid batch: E18, E22, E25 (Qwen3-VL-8B) — specification (2026-12-02, before any GPU run)
User request 2026-12-02 "do all of them" (all items of icml2027/LIMITATIONS_PLAN.md). Code p1_grid.py; same items, prompts and
edits as the main grid tables (v3_lib: 199 leak-screened grids, 4 rotations, knockout -1e4, steering beta=3); heads from the
600-strip discovery means unless stated. New folders only ($W/p1/out).

## E18 k=50 dip (L6)
4 question-word settings. Groups: top40, top50, top63, r41_50 (ranks 41-50 alone), loo41..loo50 (top50 without the head of that
rank). Knockout RKC on all 199 items. Plus unedited last-row attention of the rank 41-50 heads on the 4 cells (NCS prompt, rotation
0, first 50 items). Question: does one or a few of ranks 41-50 lower RKC (compensation: they attend to other cells)?
Read-out: RKC(top50) - RKC(loo_r) per r; RKC(r41_50); per-cell attention of those heads.

## E18 cm-ord-last exception (L6)
Steering RSC (beta=3) with the top-5 and top-20 heads of cm-ord-last alone, each vs 10 layer-matched random groups, first 100
items. Question: is the cm-ord-last steering effect carried by a few top heads? (layer profile / overlap with question-word groups:
CPU from heads.json.)

## E22 any-layer random control (L9, P2)
4 control settings; 20 random groups of 100 heads drawn uniformly from all heads (S excluded); first 100 items; RKC + RSC (beta=3).
Compared with the layer-matched random groups of the main table on the same items: how much of the random spread is depth.

## E25 discovery bootstrap (§6.2)
cm/co-ref-qsp and cm/co-ref-last. 10 bootstrap resamples of the 400 per-strip discovery scores (logs/persample, the noise-ceiling
data; the 600-strip per-strip cache no longer exists, so 400 strips are used and the full-400 top-100 is also tested), top-100 of
each, all 199 items, RKC + RSC (beta=3). Two-level CI of (question-words minus last-token) RKC/RSC: resample groups x items.

## Test run: 2 items per mode, 1 worker: checks finite readouts, group sizes (top40=40, loo=49, any-layer=100, boot=100), cost.
