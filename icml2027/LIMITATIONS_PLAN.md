# Plan: closing the limitations with new experiments (written 2026-11-30)

Source: `icml2027/LIMITATIONS_EVALUATION.md` (L1-L10 and the detailed sections 2-9; checked section by section on 2026-11-30, rows marked with § cover points not in the L1-L10 table). Deadlines: internal full draft 2026-12-17, ICML abstract 2027-01-14, full paper 2027-01-22 (AoE).
Compute: Pegasus A100-80GB, several workers per GPU (sized from GPU memory, see `~/.claude/CLAUDE.md`); 172.16.32.34 GPUs 2 and 4 only when they are free; never iml-05.
Cost unit: one "item-set" = one item scored with one head group for both tests (4 rotations x 4 steers + 4 hides = 32 forward passes, about 4.6 s on one A100 process for Qwen3-VL-8B; Gemma-4 about the same). GPU-h below are single-process hours; packing 4 workers per A100 gives about 3x throughput.

Already decided by the user (kept unless the user changes them): E11 uses no random head groups (R=0, 2026-11-29); E6 (Qwen3.5-9B) not needed; E3 (bf16 check) only if asked; head-count claims stay within 1-100 heads (2026-11-30).

## 1. Summary: what closes each limitation

| # | Limitation | How we close it | New experiment | Priority | Cost |
|---|---|---|---|---|---|
| L1 | ICLR/ICML dual submission, template | decision by the user (W12); swap in the ICML 2027 style when released (W1) | none | P0 (admin) | 0 |
| L2 | Only 2x2 grids and letter answers | object captioning on natural COCO photos: steer to or hide one object box and check whether the caption mentions it (plus object-word probability) | **E12** COCO object captioning (E13 grid version only if needed) | P0 | ~36 GPU-h per model |
| L3 | Softmax-attention only; Gemma-4 KV-shared layers unchecked | (a) hook check on every Gemma-4 layer type; (b) state the softmax-attention scope in Limitations | **E14** hook and attention check | P0 | <2 GPU-h |
| L4 | One-sided p; small R in side experiments; E11 has no random groups | (a) define the test family per score (12 tests each) in Method and captions; (b) add a tail-based p from the random distribution (z-score) next to the rank p; (c) optional: R=500 for knockout on the main table; (d) optional, needs the user's OK: random groups for E11 on 4 settings | **E21** larger R (optional); **E11-R** (optional) | P1 | (b) CPU; (c) ~380 GPU-h; (d) ~27 GPU-h |
| L5 | ord-out missing from the noise ceiling; one score family; cm/co not independent | (a) add ord-out to the split-half ceiling; (b) top-20 split-half ceiling for the crossover table; (c) add a gradient-based head finder as a 13th way of finding heads; (d) text: cm and co are two image sets, not independent repeats | **E15** noise ceiling completion; **E16** attribution-based finder | P0 (a, b), P1 (c) | ~2 GPU-h; ~25 GPU-h |
| L6 | Mechanism checks only on Qwen3-VL-8B; unexplained k=50 dip and cm-ord-last; bf16 untested | (a) repeat output swap, split swap and head count on Gemma-4; (b) small checks for the dip and cm-ord-last; (c) float32 run at beta=1e4 | **E17** Gemma-4 mechanism; **E18** dip and cm-ord-last; **E3** float32 | P1 | ~50; ~7; ~2 GPU-h |
| L7 | Screen keeps only easy items; different items per model; attrition on hard benchmarks | (a) score the items that just fail the screen; (b) compare models on the items that pass for all of them; (c) report attrition per benchmark in the paper | **E19** screen sensitivity and shared items | P1 | ~16 GPU-h + CPU |
| L8 | E11: referring last-token groups block some items (CountBenchQA up to 25%) | (a) find which questions they block (counting, object word near the end of the prompt); (b) qualify the claim in the text before adding E11 | analysis of E11 per-item data | P0 | CPU |
| L9 | No region-free attention-mass control; no any-layer random control | (a) heads ranked by total image attention at the question words, no region; (b) random groups drawn from any layer | **E20** region-free control; **E22** any-layer control | P0 (a), P2 (b) | ~3; ~10 GPU-h |
| L5.1 / §5.1 | Only two model families (Qwen, Gemma) in the causal tests | run the main ImageNet grid on a third, standard-attention family with its own head finding and screen | **E24** third family (LLaVA-1.5-7B weights already on .34; InternVL3.5-8B if downloaded) | P1 | ~25 GPU-h |
| §4.1 | Only attention knockout; edit applied at all prompt positions | (a) mean and resample ablation of the heads' outputs at the target cell; (b) knockout only at the question-word rows vs. only at the last row | **E23** other removals and position-limited knockout | P1 | ~20 GPU-h |
| §6.2 | Paired t-tests treat head groups as fixed; random groups capped (98/100 on co-ord-qsp) | (a) two-level bootstrap: resample discovery strips (re-find heads) and items; (b) state the capped size in the caption | **E25** discovery bootstrap (10 re-findings x 4 settings) | P1 | ~15 GPU-h |
| §4.2 (3) | Negative steering of referring last-token groups at beta=1e4 | include in E18: per-cell attention of these heads at 1e4 (which cell they actually push) | part of E18 | P2 | <1 GPU-h |
| L10 | Reproducibility, stale tables/figures, untracked files | number audit (W8), protocol table and figures (W6), git commit of `draft/` and `icml2027/` (needs the user's OK), anonymous code (W10) | none | P0 (housekeeping) | 0 |

Total new GPU time without the optional items: about 260 single-process GPU-h, i.e. about 90 A100-h with packing, about 3 days on 4 A100s.

## 2. Experiments in detail

### E12 Object captioning on natural COCO photos (L2, P0; user 2026-11-30: "use other data like COCO with object related captioning")
Covers both parts of L2 at once: single natural photos instead of grids, and free-form text instead of letters.
- **Data:** COCO val2017 (local: `/mnt/abka03/raw_data_download/coco_cc0`, 5,000 photos, instance boxes and 5 human captions each). Exclude every photo used in the COCO discovery strips (COCO 2014 ids in `data/discovery_corpus_cache/coco_strips`; val2017 photos come from the 2014 sets). Keep photos with at least 3 object categories; a target object must (i) have a box of at least 5% of the image, (ii) overlap other target boxes by IoU < 0.2, and (iii) be named in at least 2 of the 5 human captions (so it is an object people describe). Target about 400 photos, 2 target objects each.
- **Region:** the image tokens under the object box (irregular size and place, not a grid cell). Control region: the box of another object in the same photo with a similar size.
- **Object mention:** a caption mentions an object if it contains the COCO category name or one of its synonyms (the fixed synonym list of the CHAIR metric); no LLM judge.
- **Readout 1, captioning (main):**
  - Knockout: "Describe this image in one sentence." Greedy decoding, max 40 new tokens. Score = drop in the mention rate of the target when its box is hidden from S, minus the drop when the control box is hidden, divided by the drop when the target box is grayed in the image (ceiling). This is RKC on captions.
  - Steering: same prompt, turn-down edit toward one target box (beta=3 and 1e4) and toward the other; score = mention rate of the steered object minus its rate when steering to the other object, divided by the same contrast with the image edited (only that box visible). This is RSC on captions.
  - Side measure: hallucinated objects per caption (CHAIR-i: mentioned categories that are not in the photo), so we see whether steering or knockout makes the model invent objects.
- **Readout 2, object-word probability (low noise):** teacher-forced probability of the object name after the prefix "This image shows a"; same contrasts as above. Agrees with readout 1 if the effect is real and not decoding noise.
- **Screen (same idea as the grid):** keep an object if the unedited caption mentions it (or the object-word probability is high) and graying its box removes the mention; drop objects the model names from context alone.
- **Groups and controls:** the 12 Qwen3-VL-8B groups (k=100) with 10 layer-matched random groups for 4 settings (cm-ref-qsp, co-ord-out, cm-ord-last, co-ref-last); then Gemma-4 (k=29) on the same photos.
- **Cost (Qwen):** about 7 generations of 40 tokens per object and head group; 400 photos x 2 objects x (12 + 40) groups x 7 x ~0.4 s with batched generation = ~30 GPU-h; probability readout ~3 GPU-h; screen ~3 GPU-h. Gemma-4 about the same.
- **Success:** question-word/answer groups lower the target mention rate (knockout) and raise the steered object's mention rate (steering) more than all random groups; last-token groups near zero; hallucination does not rise at beta=3.
- **Optional second data set:** RefCOCOg or Visual Genome region descriptions (object-level captions for a box), if the user wants a region-caption task; needs a download.

### E13 Free-form answers on the grid (merged into E12)
E12 now gives the free-form test on natural photos. Run the grid version only if E12 and the grid disagree: first 100 grid items, 4 settings, 10 random groups, "What object do you see? Answer in a few words.", ~10 GPU-h.

### E14 Hook check on Gemma-4 and attention at beta=1e4 (L3, L6, P0)
- Check that the attention-bias hook changes the attention in every layer type of Gemma-4-E4B (35 sliding-window, 7 full-attention, 18 KV-shared layers): on 5 items, read the attention weights with and without the hook per layer and confirm the bias lands on the image tokens of the target cell (and that sliding-window layers can see the image tokens at all).
- Measure the steered heads' attention on the prompt at beta=3 and 1e4 on Gemma-4 (the E8 gap), 20 items, 4 settings.
- **Cost:** < 2 GPU-h. **Output:** one paragraph in Appendix A.8 and the Limitations sentence on softmax attention.

### E15 Noise ceiling completion (L5, P0)
- Run per-strip discovery for cm-ord-out and co-ord-out (400 strips each) and add them to `tab:noise-ceiling` (all 12 settings). Add a top-20 split-half ceiling for the crossover table.
- **Cost:** ~2 GPU-h + CPU. **Note:** the audit estimate says the query-type median may move from 55 to ~71; the text must follow the new numbers.

### E16 Gradient-based head finder (L5, P1)
- Add head attribution (gradient x activation of each head's output on the answer logit, on the same 600 discovery strips, ordinal and referring questions) as a 13th/14th way of finding heads; test top-100 with the same two tests on the 199 main items with 20 random groups.
- **Question:** does a finder that does not read attention give heads that steer and block like the question-word/answer groups?
- **Cost:** discovery ~4 GPU-h; tests 4 x 21 x 199 x 4.6 s = 21 GPU-h.

### E17 Mechanism checks on Gemma-4 (L6, P1)
- Output swap and split swap (look / pass on) on Gemma-4-E4B, 12 settings, 100 items, 20 random groups.
- Head count on Gemma-4 within its range (k in {1, 2, 4, 8, 16, 29}; 29 = the paper's group size, the same 8.7% share as 100 of 1,152), 50 items, 10 random groups.
- **Cost:** swap ~28 GPU-h; head count 6 x 12 x 11 x 50 x 4.6 s = 18 GPU-h.

### E18 The k=50 dip and the cm-ord-last exception (L6, P1)
- Dip: knock out heads ranked 41-50 alone, and remove each of them from the top-50 group (leave one out), 199 items; check whether some of them attend to other cells and push the answer back (compensation).
- cm-ord-last: layer profile and overlap with the question-word groups (CPU); steer with its top 5 and top 20 heads alone (100 items).
- **Cost:** ~7 GPU-h.

### E3 Float32 run at beta=1e4 (L6, P1; was "only if asked")
- 20 items, 4 settings, beta=1e4, model in float32 vs. bfloat16: attention on the prompt, broken readouts, RSC. Tests the bf16 rounding idea that the appendix mentions.
- **Cost:** ~2 GPU-h.

### E19 Screen sensitivity and shared items (L7, P1)
- Score the 49 main-pool grids that fail the screen (with their screen values) using the 12 groups and 20 random groups; report RSC/RKC per screen bin (pass / near pass / leak).
- Shared items: Qwen3-VL-8B and 4B on the grids that pass for both (CPU from existing per-item results); Gemma-4 on the shared ImageNet items if enough remain.
- **Cost:** 12 x 21 x 49 x 4.6 s = 16 GPU-h + CPU.

### E20 Region-free attention-mass control (L9, P0)
- Rank heads by their total image attention at the question words on the discovery strips (no target region), take the top 100, and test them on the 199 main items with 20 layer-matched random groups.
- **Question:** is it enough to pick heads that look at the image a lot, or does the region matter? (The paper's top-100 image-heavy heads read at the last row score RKC 0.022.)
- **Cost:** ~3 GPU-h.

### E22 Any-layer random control (L9, P2)
- 4 settings, first 100 items, 20 random groups drawn from all layers (no layer matching), to show how much of the random spread comes from depth.
- **Cost:** ~10 GPU-h.

### E23 Other removals and position-limited knockout (§4.1, P1)
- **Other removals:** replace the outputs of the heads in S at the text positions with (i) their mean over 100 other grids (mean ablation) and (ii) their outputs on another grid with a different target-cell photo (resample ablation); contrast target cell vs. other cell as in RKC. 12 settings, 100 items, 20 random groups.
- **Where the heads read the cell:** apply the -1e4 knockout only at the question-word rows, only at the last row, and at all rows (current). Shows whether question-word heads need the cell while reading the question or at the answer position.
- **Cost:** ~20 GPU-h.

### E24 A third model family (§5.1, P1)
- LLaVA-1.5-7B (weights cached on 172.16.32.34; grid region mapping exists in `vis_head/multi_family.py`), or InternVL3.5-8B (needs a download in a Slurm job). Own head finding (12 settings, 600 strips each), own leak screen of the ImageNet pool, 50 test grids, top 8.7% of heads, 20 random groups (same design as E9).
- **Cost:** discovery ~6 GPU-h, screen ~3 GPU-h, tests 12 x 21 x 50 x 4.6 s = 16 GPU-h.
- **Note:** an older run found a weakly necessary last-token group on Qwen2-VL-7B; report whatever this family shows.

### E25 Discovery bootstrap for the reading-place comparison (§6.2, P1)
- Re-find heads on 10 bootstrap resamples of the 600 discovery strips for 4 settings (cm/co-ref-qsp, cm/co-ref-last), test each re-found group on the 199 items (no random groups needed), and compute the question-words minus last-token gap with a two-level bootstrap (strips and items). Replaces the item-only paired t-test as the main statistic.
- **Cost:** discovery ~4 GPU-h; tests 40 x 199 x 4.6 s = 10 GPU-h.

### Optional, need the user's decision
- **E11-R (L4):** the paper's own recipe says "compare with many random groups". A small version: 10 random groups for 4 settings (best, second best, 2 last-token) on the 7 benchmarks: 7 x 4 x 10 units, ~27 GPU-h. The user decided R=0 for E11 on 2026-11-29; we keep that unless the user asks.
- **E21 (L4):** R=500 for knockout on the main table (two-sided Holm over 12 settings needs R >= 479): 12 x 250 x 199 x 2.3 s = ~380 GPU-h (~130 A100-h packed). Do only if the cheaper fixes (test family per score, tail-based p) are not enough.

## 3. Text-only fixes that go with the experiments
- Limitations paragraph: grids + letter answers (until E12/E13 land), model-specific screen and attrition (E11 counts), softmax-attention scope (Qwen3.5-9B hybrid layers cannot be edited), single-model mechanism checks (until E17), one-sided tests and R per experiment.
- Qualify "last-token heads do not block" before adding E11: true on ImageNet and VAW, weaker on counting and spatial questions (CountBenchQA 13% knockout on average, 25% for cm-ref-last).
- Pair plain words with standard terms at first use: reading place (attention source), output swap (activation patching), turn-down edit (suppress-only).
- Protocol table, Fig. 2 from E1, Fig. 7 Gemma-4 bars (W6); number audit (W8); captions with one-sided p and the Holm family (W3).

## 4. Schedule
| Dates | Work |
|---|---|
| 12-01 to 12-04 | E14, E15, E20, E3 (small, fast); E8 Gemma-4 attention; L8 analysis; build E12 items (COCO val2017, discovery photos removed) and the mention scorer; finish E11 Gemma-4 |
| 12-04 to 12-09 | E12 COCO object captioning on Qwen3-VL-8B, then Gemma-4; E19 |
| 12-08 to 12-13 | E16, E17, E18, E23, E24, E25 |
| 12-13 to 12-17 | tables, figures, text; internal full draft 12-17 |
| 12-17 to 01-07 | optional E21 / E11-R / E22 if the user asks; reviewer pass, W8, W9 |
| 01-07 to 01-14 | submission prep (W1, W10, W12 decided before) |

## 5. Rules for every run
- New folders only (`icml2027/code/e12_scene`, ... ; results under new `logs/` or Pegasus `e12/root`); no existing result is overwritten.
- Pegasus: Slurm jobs from login1 only, files under `/netscratch/kadir/work/vis-head-icml`, workers packed by GPU memory, a smoke test before every full run, claims + atomic writes.
- Each experiment ends with: summary CSV in `icml2027/out/`, a table script, a CHANGELOG entry, and a ResearchFlow agent-log result. Paper text changes only after the user approves.
