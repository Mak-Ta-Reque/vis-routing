# P0 grid batch: E15, E20, E3 (Qwen3-VL-8B) — specification (written 2026-12-02, before any GPU run)

User request 2026-12-02: "do all of them" (all items of icml2027/LIMITATIONS_PLAN.md). Rules: spec first, test run, then full run;
nothing existing is overwritten (new folders only). Code: icml2027/code/p0_grid/ (discover.py, grid_eval.py, collect.py).

## E15 Noise ceiling completion (L5)
- Per-strip discovery for comics and coco `ordinal_out`, 400 strips, same strip builder, seed and scoring as the 10 existing
  settings (discover.py = session_handoff_2026-09-25/scripts/discover_persample.py + an --out option). Output
  `persample/{corpus}_ordinal_out_persample.npy`.
- Ceiling: the split-half script (noise_ceiling.py: 200 random half-splits, top-k overlap within a setting vs. across settings at
  the same N) on all 12 settings, for k = 100 (table tab:noise-ceiling) and k = 20 (new, for the crossover table).
- Check: the mean of the new per-strip scores vs. disc600/mean/{corpus}_ordinal_out.npy (600 strips): top-100 overlap reported.

## E20 Region-free attention-mass control (L9)
- Discovery cell `referring_qspan_imgmass`: the referring question-word score (VRH input query, "Find the X.") with the target
  box replaced by the whole image = total image attention of each head at the question words. Same 400 strips per corpus.
- Head groups: flat top-100 per corpus (`e20_comics`, `e20_coco`); 20 layer-matched random groups each (K.head_sets, same seed rule).
- Test: knockout (-1e4) RKC and steering (beta=3) RSC on all 199 leak-screened grids, 4 rotations, ceilings from bounds/.
  Rank p one-sided vs the 20 random groups (floor 1/21); compared with the paper's 12 groups.
- Question: does picking heads that look at the image a lot suffice, or does the target region matter?

## E3 Float32 vs bfloat16 at beta=1e4 (L6)
- First 20 items, 4 settings (cm-ref-qsp, co-ord-out, cm-ord-last, co-ref-last), group S (k=100, eval600 heads.json).
- Per dtype (bfloat16 as loaded; float32 = the same weights cast with .float(), inputs cast to float32): steering readouts at
  beta = 3 and 1e4, knockout readouts, and for rotation 0 the steered heads' last-row attention share on the boosted cell, the
  other cells, all image tokens and the text tokens.
- Reported: RSC (beta 3, 1e4), RKC, broken-format rate (letter mass < 0.9), attention shares, per dtype; bf16 rerun vs the stored
  eval600 bf16 readouts (determinism check).
- Question: is the beta=1e4 failure a bf16 rounding effect (appendix claim)?

## Test run (1 Slurm job): discovery on 5 strips per corpus for both cells; E20 on 3 items for S + 1 random group per corpus; E3 on
2 items, both dtypes. Checks: (T1) imgmass score = attention over all image tokens (box covers all tokens, score >= target-box
score per head); (T2) E3 float32 model really float32, readouts finite; bf16 readouts equal to stored eval600 ones; attention shares
sum to ~1 (image + text); (T3) cost per unit for the full-run estimate.
