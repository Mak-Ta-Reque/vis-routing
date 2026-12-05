# icml2027 changelog (draft/ = source of truth)

## 2026-11-27 W2 audit text fixes and W3 sidedness wording (backup: draft/legacy/before_w2_text_fixes_2026-11-27)
1. sections/01_introduction.tex: "Each uses one random draw of heads as the control" replaced by a statement about the released Gaze Heads code only (one random set, drawn once from the lowest-scoring heads; audit_2026-11-06 answer 19a: seed 42, 58 heads on Qwen3-VL-8B). The claim about the masking study (Park et al.) could not be verified and is removed.
2. sections/02_related_work.tex: same change.
3. sections/03_method.tex and sections/05_results_necessity_steering.tex: "a steered head attends equally to the chosen cell and no longer attends to the prompt" replaced by "puts all of its attention on the chosen cell and none on the prompt text (Appendix beta)". Measured: rebuttal_runs/stepA/A7_attention_mass.csv (last query row, 20 grid items: 0.000 text, 0.000 other cells, 0.999 chosen cell at beta=1e4, same for discovered and random sets).
4. appendix/A_grid.tex (A.6): the bfloat16 explanation is replaced by the measurement above and "We did not test why the format breaks; rounding of 1e4 in bfloat16 is one possible cause" (task E3 will test it).
5. appendix/A_grid.tex (A.1): "an independent re-implementation of the Gaze Heads score" replaced by "the released Gaze Heads code" (the code is a line-for-line copy; audit answer 19c).
6. appendix/B_discovery_overlap.tex (Fig. 7 caption): random-overlap ranges corrected to 3-76/100 (ord-last) and 1-78/100 (ref-qspan), with the head-pool size N and chance level 100*100/N for all eight models (2B 448/22, 4B 1152/9, 32B 4096/2, Qwen2-VL-7B 784/13, Qwen3.5-9B 128/78, Gemma-4 336/30, Ovis 1024/10, InternVL3.5-14B 1600/6); the Gemma "ord-last only" note now says this holds for the discovery file used in the figure.
7. W3: sections/04_setup.tex states that the rank p is one-sided; Table 1 caption: "Holm-adjusted one-sided rank p"; Limitations: rank tests are one-sided and a two-sided Holm test over 12 settings needs at least 480 random head-sets.
Open: the Fig. 7 bars themselves still come from the unified-corpus files (task W6 regenerates them); two-sided p columns in the appendix tables (W3); the ResearchFlow copy of the text is one revision behind for the sections touched above (re-sync after E1/E2 text).

## 2026-11-27 story rewrite (backup: draft/legacy/before_story_rewrite_2026-11-27)
Goal: a simple story in which every step says why we do it and what it leads to.
* Abstract and Introduction: problem -> two tests ask two questions -> our goal -> four steps -> five findings -> checklist.
* Method (03): four steps, each opens with its goal: (1) find heads with different scores, (2) build items in which the answer needs one region (leak screen moved here in short), (3) two tests with one operator (additive bias on attention scores; why the two tests use different bias patterns; ceilings; compare ranks, not values), (4) tell real effects from chance (random head-sets, one-sided rank p, Holm, held-out, repeatability).
* Setup (04): shortened to models, discovery, items, controls.
* Results: each subsection opens with its goal and ends with one sentence on what it shows. New subsection 5.3 "At the default strength, the edit decides the result" with Table (E2: four steering edits). Steering subsection now includes the E1 sweep over all 12 settings. Size-sweep figure moved to Appendix A.7.
* Discussion: answer to the goal in three parts, then five recommendations, each with its reason. Limitations: E1/E2 sample sizes, one-sided tests. Conclusion rewritten.
* Appendix A: new subsections A.7 "Steering strength over all 12 settings" (tab_e1.tex, generated from icml2027/out/E1_summary.csv), A.8 "Four versions of the steering edit" (tab_e2.tex from E2_summary.csv), A.9 "Repeatability" (E0).
* Build: 22 pages, 0 undefined references, 0 overfull lines; main text (Conclusion) now ends on page 8.
Not changed: title (needs the user's OK, task W11), figures for E1 (old 80-item sweep figure kept), ICML template (W1), ResearchFlow section texts (re-sync after the user reviews the new text).

## 2026-11-27 narrative pass (user: "dont like goal or something; do a good story telling like a top tier paper")
* Removed all "Goal." labels, "Step N" headings and italic take-away lines (sections and new appendix subsections).
* Abstract and Introduction rewritten as narrative: context -> where a head looks is not what the model uses it for -> two validations ask two questions and are not comparable -> our end-to-end study -> five findings -> what it means.
* Method: concept subsections (discovery scores and the attention source; test items that depend on one region; steering and knockout as one intervention; random controls and statistics) with reasons in the running text.
* Results: claim-led subsection titles ("The model needs the heads found from the query or the answer", "Steering singles out the same heads, but only at a weak strength", "At the default strength, the edit rather than the heads decides the result", "Whether a head-set is necessary depends on the test") and paragraphs that open with the claim.
* Discussion: what the results mean, then five practices with reasons. Conclusion rewritten.
* Build: 22 pages, 0 undefined refs, 0 overfull; main text ends on page 8. Numbers unchanged from the previous pass.
- 2026-11-27: title changed to "Finding Visual Heads in VLMs: The Attention Source Decides Which Heads You Get, and the Test Decides Whether They Matter" (user).

## 2026-11-27 R1: cross-model results added
* New Appendix "Other models and other datasets" (app:xmodel) with tab_xmodel.tex generated from vis-head-grid/results/tables/scores_<model>_<dataset>.csv (4 models x COCO/VAW/CountBenchQA, test split, R=20). One sentence each in Sec. 5.2 and 5.3, abstract, intro, setup, limitations.
* Checked: beta selection rule applies to the two Gemma models only (beta_choice.json: beta 3 chosen; beta 10 broken readouts 70% and 20%); Qwen models use beta=3 fixed earlier. First wording ("for all four models") was wrong and corrected before release.
* Build: 23 pages, main text ends on page 8, 0 undefined refs.

## 2026-11-28 Gemma-4 in the main table and E8 wording (user OK; backup draft/legacy/before_gemma4_edits_2026-11-28)
* tab_grid_main.tex: new Gemma-4 columns for RSC and RKC (ImageNet test50, R=20, 29-head sets), values filled by script from icml2027/out/E9_gemma4_e4b_it.csv; caption updated (N, R, random means, Holm note).
* Sec. 5.2: Gemma-4 removes 37-83% on ImageNet, last-token sets at zero. Sec. 5.3: Gemma-4 steering 62-94%.
* Sec. 5.4: on Gemma-4 the default edit breaks the answer format (88-100% of readouts) while suppress-only steering keeps it (0.94-0.98); details in Appendix A.8 (E8). Abstract, intro finding 4 and discussion now say: on Qwen random head-sets steer as well; on Gemma the format breaks.
* Trimmed to keep the main text on page 8: damage sentence in 5.2 (details stay in the appendix), strength-sweep caption, last conclusion sentence.
* Build: 23 pages, 0 undefined refs, 0 overfull; Conclusion on page 8.

## 2026-11-29 — E10 head-count ablation added
- Appendix A (app:mechanism): new paragraph "How many heads each test needs" + Table tab:e10 (appendix/tab_e10.tex, generated by icml2027/code/e10_table.py from out/E10_summary.csv).
- Main text Sec. 5 (knockout-mechanism paragraph): head-count sentence now cites E10 (5 heads = half of 100-head steering effect; knockout needs ~63).
- Backup: draft/legacy/before_e10_2026-11-29/. Build: 23 pages, 0 undefined refs, Conclusion on page 8.

## 2026-11-29 — Full ICML rewrite in plain language (user: "re write the full draft for icm, in simple human language; promote the novelty as how to correctly find heads for steering or blocking image information (knockout); no complicated terms")
- Template: ICLR -> ICML (icml2026.sty as placeholder until the 2027 kit is out); two columns; appendix one column.
- New title: "Finding the Heads That Steer or Block What a Vision-Language Model Sees" (old title kept in legacy main.tex).
- Rewrote abstract, intro, related work, method (+setup merged), results (one file sections/05_results.tex: reading place -> heads; knockout; gentle steering; why strong push fails + turn-down edit; how many heads (E10 table now in main); name the test), recipe/discussion + limitations + conclusion, Impact Statement (replaces ICLR AI-use/ethics/reproducibility statements).
- Plain terms: attention source -> reading place; head-set -> head group; query span -> question words; output tokens -> answer; ceiling -> effect of editing the image; activation patching -> output swap; suppress-only -> turn down the other cells. RSC/RKC names kept.
- Appendix: same term replacements, new overview with a "words used here" paragraph; duplicate E10 table removed (now main Table 5). Patch table headers: pass on / look / both.
- Retired files moved to legacy/before_icml_rewrite_2026-11-29/ (04_setup, 05_results_discovery, 05_results_necessity_steering, 07_limitations_conclusion) together with the full pre-rewrite draft and PDF.
- Build: 20 pages, 0 undefined refs, 0 overfull boxes, main text ends on page 7 (limit 8).

## 2026-11-30 — head-count text limited to 1-100 heads (user OK; backup draft/legacy/before_k100_limit_2026-11-30)
- Sec. 5.5: "k from 1 to 100"; removed the k=200 sentence; knockout "still rising at 100 heads, the best size in this range for both tests". Recipe step (5): "60-100 to block".
- App. A (head group size, how many heads each test needs): text, figure caption and table caption limited to k<=100; removed the 320/512 statements.
- figures/appendix/fig_ksweep_grid.pdf and appendix/tab_mech_ksweep.tex regenerated by draft/scripts/make_ksweep_1to100.py from out/E10_merged_per_setting.csv (k<=100, 20 random groups; band = random mean to max).
- tab:protocol row: k in {1..100}, R=20.
- Plan to close the limitations: icml2027/LIMITATIONS_PLAN.md.
