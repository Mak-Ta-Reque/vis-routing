# E24 third model family: LLaVA-1.5-7B (spec 2026-12-02, before any GPU run)
User request 2026-12-02 "do all of them" (LIMITATIONS_PLAN §5.1, P1). Through gridkit (same code as the Gemma-4 tables):
1. Discovery: the 12 settings on the 600 discovery strips per corpus used for Gemma-4/Qwen3-VL-4B (disc4b/strips from .34);
   the referring query for comics strips is the model's own caption (gridkit own_queries).
2. Screen: ImageNet 2x2 grids (gridkit pool), model-specific leak screen (full >= 0.9, cell grayed <= 0.4, gray image <= 0.4).
3. Head groups: flat top-k with k = 89 (8.7% of 32 x 32 = 1,024 heads, the same share as k=100 of 1,152 for Qwen3-VL-8B and
   k=29 for Gemma-4); 50 layer-matched random groups stored, R = 20 used.
4. Gates (gridkit): hook acts, cell mapping right, ceilings sane on 12 items.
5. Eval: first 50 screened test items, RSC (beta=3) and RKC (knockout -1e4), 12 settings x (S + 20 random). Rank p one-sided.
Weights: llava-hf/llava-1.5-7b-hf copied from .34 HF cache. Test run first: gates on 4 items, discovery on 4 strips, screen of
10 grids; checks: gates pass, discovery matrices finite (32 x 32), screen pass rate not ~0.
Note: an older run found a weakly necessary last-token group on Qwen2-VL-7B; report whatever this family shows.

Test result (2026-12-03, job 3902922): screen, discovery (12 finite 32x32 matrices) and hooks work. Gates on 4 items: behavioural cell
map PASS (4/4); embedding diagnostic 0.55 (Gemma-4 0.90; reported only); validity: positive controls NCS 0.98 / CERS 0.57 pass, empty
set exact, retest exact, random NCS 0.052 vs limit 0.05 -> FAIL by 0.002 on 4 items. Decision: run discovery + screen; the 12-item gate
in the post stage decides; if it fails there, E24 is reported with that caveat.
