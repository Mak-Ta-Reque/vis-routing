# ICML 2027 plan: "What Do Visual-Head Discovery Scores Actually Find?" (written 2026-11-27)

Start version: `draft/main.pdf` (built 2026-10-17 22:02, 21 pages, grid-only, ASD-STE100). Source of truth: `draft/sections`, `draft/appendix`.
ResearchFlow: project VisHead, paper "What Do Visual-Head Discovery Scores Actually Find? ..." (venue ICML2027, deadline 2027-01-14). Internal full-draft date: 2026-12-17 (the existing ResearchFlow task "ICML visual head paper prepartion").
Rebuttal evidence: `rebuttal_runs/RESULTS.md` (old estimators: pairwise RSC, matched/mismatched RKC). Audit: `audit_2026-11-06/AUDIT_SUMMARY.md`.

## 0. Names of the two scores (decided 2026-11-27, user request: more accurate names than CERS and NCS)
* **Region-Steering Contrast (RSC)** replaces CERS(grid): change in the probability of a region's class when the head-set is steered to that region instead of to other regions, as a fraction of the image-edit ceiling.
* **Region-Knockout Contrast (RKC)** replaces NCS(grid): drop in the probability of the target class when the head-set's view of the target cell is knocked out, compared with knocking out another cell, as a fraction of the image-edit ceiling.
* Earlier estimators (rebuttal runs and appendix): "pairwise steering contrast" (old CERS) and "whole-image knockout contrast, matched/mismatched" (old NCS). In this file "RSC"/"RKC" replaced "CERS"/"NCS" everywhere, including where an old-estimator run is meant; read the estimator from the context (rebuttal_runs = old).
* Task W0 renames the scores in the draft (macro, text, tables, Fig. 1, captions).

## 1. Reviewer asks of ICLR -> status in the grid-only draft -> action for ICML
| Ask | In draft | Action |
|---|---|---|
| Equal layer-matched random controls for all 12 settings | Yes (grid, R=250, Holm over 12, held-out N=187, 4B R=100) | keep; state one-sided; see D1 |
| Steering strength sweep, and a test that does not use tuned beta | Partial (80 items, 5 random sets, 4 settings) | E1: sweep with all 12 settings, 3 new strengths |
| Why random heads steer at beta=1e4 | Hypothesis only (bf16 / lost text attention) | E2 text-preserving redirect, E3 bf16 check; rebuttal D gives the old-estimator result |
| Cross-model and out-of-domain with repeated random draws | 4B only | E4/E5 Gemma-4, Gemma-3n on the grid; Qwen3.5-9B size-matched (E6); appendix with the rebuttal C1/C2 numbers (old estimator, R=20) |
| Qwen3.5-9B controls not size-matched; Gemma controls smaller than S | not in draft | E6 or state as not run |
| Pointing suite "73%" is one draw | removed | appendix note from rebuttal C4 (R=20: -10% mean) |
| One vs two-sided rank p; Holm families | one-sided, not always stated | D1, W3 |
| Run-to-run difference of the same head-set (cm-ref-qsp RKC 0.162 vs 0.116) | not checked in new pipeline | E0 determinism check |
| Text errors found by the audit | still present (list in W2) | W2 |

## 2. Decisions (defaults chosen now; change only with the user)
* D1 Sidedness. Primary test: one-sided rank p (the hypothesis is directional: discovered set > random sets), stated in Method and in every table caption; also report the two-sided rank p and z. Reason: two-sided Holm over 12 needs R >= 480 (12 x 2/(R+1) < 0.05); at R=250 the best adjusted two-sided value is 0.096. Do not claim two-sided Holm at R=250.
* D2 Other models. P0: Gemma-4-E4B on the ImageNet grid (N=100, R=20). P1: Gemma-3n, Qwen3.5-9B with k small enough that every random set can exclude all selected heads (pool 128 full-attention heads; k <= 11 keeps the 8.7% fraction). Not run: Ovis1.5, InternVL3.5, LLaVA (state in Limitations).
* D3 Old-estimator results (rebuttal B, C, D) go into one appendix "Check with the earlier estimator", labelled as such; main text keeps the grid estimators.
* D4 Hardware: local RTX 3090 only. Remote GPUs only with the user's OK (iml-05 never GPU 2; 172.16.32.34 writes only under /mnt/hdd/abka03_data/vis-head).
* D5 Holm families are fixed before the runs: 12 settings per score and model. Runs with R < 100 make no Holm claim (report effect size, z, rank, "above all R").

## 3. Experiments (new grid estimators; seconds per (item, head-set) pair measured on 2026-10-17: Qwen3-VL-8B RSC 2.3 s, RKC 2.3 s; Gemma-4 6.2 s for both; Gemma-3n 5.8 s)
| ID | What | Settings | GPU hours (estimate = pairs x s / 3600; upper bound) | Priority |
|---|---|---|---|---|
| E0 | Throughput test + determinism: rerun RKC_grid and RSC_grid of 4 head-sets on the same 199 items twice; max |diff| of per-item scores | 4 sets | 2 | P0 |
| E1 | Strength sweep, new RSC: beta in {1,10,100} (beta=3 and 1e4 reused from the main run on the same items and sets) | 12 settings, first 100 items, first 10 random sets | 3 x 12 x 100 x 11 x 2.3 s = 25 | P0 |
| E2 | Text-preserving redirect V1, boost-only V2, suppress-only V3 vs original V0 | 4 settings (cm/co-ref-qsp, cm/co-ord-last), beta 3 and 1e4, first 100 items, 10 random sets | 24 x 100 x 11 x 2.3 s = 17 | P0 |
| E3 | Real-head check of the bf16 explanation: attention inside the target cell at beta=1e4 vs 3, float32 reference | 4 settings, 20 items | 2 | P0 |
| E4 | Gemma-4-E4B, ImageNet grid, 12 settings, R=20 | N=100 | 12 x 21 x 100 x 6.2 s = 43 | P0 |
| E5 | Gemma-3n-E4B, same | N=100 | 41 | P1 |
| E6 | Qwen3.5-9B, size-matched k, 12 settings | cost unknown; measure in E0 first | ? | P1 |
| E7 | Second-model mechanism (patching only, Qwen3-VL-4B) | cost unknown | ? | P2 |
P0 total about 89 GPU hours (about 4 days on the free local GPU). The first Qwen3-VL-8B R=250 run cost about half of this formula, so real cost may be lower.

## 4. Writing tasks (no GPU)
W1 ICML template and page limit (limit and format to confirm). W2 Audit text fixes: beta=1e4 wording in Method and App A.6; "each uses one random draw" (intro, related work); Park claim; App A.1 "independent re-implementation"; App B Fig 7 ranges and Gemma note; state sidedness. W3 Table captions: one-sided/two-sided and Holm family. W4 Appendix "Check with the earlier estimator" (rebuttal B1-B3, C1, C2 4B, C4, D; numbers only from rebuttal_runs/RESULTS.md). W5 "Questions we expect" table in the appendix mapping each ICLR ask to a section. W6 Figures: new sweep figure (E1), text-preserving figure (E2), Fig 7 chance levels. W7 Limitations and conclusion rewritten after E1-E6. W8 Number audit: each number in the draft traced to a saved file (registry). W9 ASD-STE100 pass and independent reviewer pass; page count. W10 Anonymised code and data release.

## 5. Schedule
2026-11-27 to 12-03: W1, W2, W3, E0, start E1. 12-03 to 12-12: E1, E2, E3, E4. 12-12 to 12-17: analysis, W4-W6, internal full draft (12-17). 12-17 to 01-07: E5/E6 if time, W7-W9, reviewer pass. 01-07 to 01-14: submission prep. Confirm the abstract/registration date (may be earlier than 01-14).

## Update 2026-11-27 evening
* Done: W0 (rename), W2 (audit text fixes), W3 partly, E0 (determinism: same-machine identical; cross-hardware means within 0.003), E1 (sweep: 9, 9, 2, 0, 1 of 12 sets above all 10 random sets at beta 1, 3, 10, 100, 1e4). E2 running on Pegasus (4 jobs, end ~21:00).
* Found: ICML 2027 abstract 2027-01-14, full paper 2027-01-22 (AoE, CFP not yet posted); ICML 2026 limit was 8 pages (draft has 9). The paper is under review at ICLR 2027 and public on arXiv (2610.13111): dual-submission decision is the user's (task W12).
* Framing proposal (task W11): "best practices for finding and validating visual heads"; details in the ResearchFlow agent log.
