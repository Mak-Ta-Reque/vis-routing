# E12 specification: object captioning on natural COCO photos (written 2026-11-30, before any GPU run)

Goal (limitation L2): check on single natural photos, with free-form text, that heads read at the question words or the answer
block an object region (knockout) and steer the model's description toward it (steering), while last-token heads do not.
Rule from the user (2026-11-30): first a test run; nothing ill-defined is run or implemented. Section 4 lists what the test run
must show before the full run; section 5 lists what was ill-defined and how it is now fixed or dropped.

## 1. Items (built, CPU): `data/e12_coco_caption/items.json`
- COCO val2017, minus the 3,810 photos of the COCO pool that head finding drew from (481 removed). 234 photos, 2 target
  categories each (468 targets). A target region = the union of all boxes of that category; 5-50% of the photo; named in at least
  2 of the 5 human captions; the two regions of a photo overlap by < 20% and differ in area by at most 3x. Each target's control
  region is the other target of the same photo.

## 2. Image and region tokens
- **Canvas:** each photo is resized (aspect kept) so that its long side is 640 px and pasted in the centre of a 640 x 640 canvas
  filled with gray (128,128,128). Boxes are mapped with the same scale and offset. A square canvas is needed because the
  tested token mapping (`region_ids_for_square_grid`) covers square inputs only; Qwen3-VL gives 20 x 20 tokens of 32 px, as in E11.
- **Region tokens:** an image token belongs to a region if at least 50% of its 32 x 32 px block lies inside the union of the
  region's boxes. A target with fewer than 4 region tokens is dropped (logged).
- **Image edits (ceilings):** "gray region": the region's boxes are filled with gray (128,128,128) on the canvas; "only region":
  everything on the canvas outside the region's boxes is gray.

## 3. Conditions and scores
Model: Qwen3-VL-8B-Instruct (Gemma-4 only after the Qwen test run is accepted; its token grid must be checked the same way).
Decoding: greedy, max 40 new tokens, chat template as in all other runs. A caption mentions a category if `synonyms.mentions()`
returns it (fixed word lists, whole-word match, multi-word names first; no LLM judge).

### 3a. Knockout (RKC on captions)
- Prompts (3, the analogue of the 4 letter rotations): P1 "Describe this image in one sentence." P2 "Write a short caption for this
  photo." P3 "What is in this picture? Answer in one sentence."
- For target t with control region o, per prompt: m_full (unedited), m_gray_t (image edit), m_hide_t (heads of S get -1e4 on
  the tokens of t, at every query position, prompt and generated), m_hide_o (same for o). m = 1 if the caption mentions t's category.
- **Screen:** keep t if mean over prompts m_full >= 2/3 and m_gray_t <= 1/3 (the model names t and needs its region to do so).
- **Score:** RKC_cap(S) = mean over kept targets of [mean_p m_hide_o - mean_p m_hide_t] / [mean_p m_full - mean_p m_gray_t].
  The denominator is >= 1/3 for every kept target, so the ratio is always defined; 0 = no effect, 1 = the effect of graying t.
- **Knockout rate:** share of (target, prompt) pairs with m_full = 1 that turn to m_hide_t = 0; control: same with m_hide_o.

### 3b. Steering (RSC on captions)
- Prompts (3): Q1 "What is the main object in this image? Answer in a few words." Q2 "Name the most important thing in this
  picture." Q3 "What does this photo mainly show? Answer briefly."
- For the two targets a, b of a photo: steer S to a = +3 on a's tokens, -3 on all other image tokens (the paper's edit, beta=3);
  same for b. n_x|y = 1 if the answer under condition y mentions x.
- **Ceiling and screen:** image edit "only a" vs "only b". Keep the pair if, averaged over prompts, n_a|only a - n_a|only b >= 1/3
  and n_b|only b - n_b|only a >= 1/3.
- **Score:** RSC_cap(S) = mean over kept targets x in {a, b} (y = the other) of [mean_q n_x|steer x - mean_q n_x|steer y] /
  [mean_q n_x|only x - mean_q n_x|only y].
- **Steering rate:** share of (target, prompt) pairs whose answer mentions the steered target and not the other one.

### 3c. Side measure
- Hallucination: share of mentioned categories that are not among the photo's COCO categories (CHAIR-i style), for every condition.

### 3d. Head groups and controls (full run, not the test run)
- The 12 Qwen3-VL-8B groups, k = 100 (best size in the 1-100 ablation), and 10 layer-matched random groups for 4 settings
  (cm-ref-qsp, co-ord-out, cm-ord-last, co-ref-last). Rank p one-sided against the 10 random groups (floor 0.091; no Holm).

## 4. Test run (before anything else; Pegasus, 1 Slurm job, 1 GPU)
10 photos (20 targets), Qwen3-VL-8B, head groups cm-ref-qsp (S) and co-ord-last (S) and 1 random group of cm-ref-qsp.
Each check has a pass rule; the full run starts only if all pass (or the spec is changed and the test repeated).
- **T1 token mapping:** image tokens = 400 (20 x 20) on the 640 canvas; for every target, region tokens / 400 within 0.10 of
  the region's area fraction on the canvas; save an overlay PNG of the region tokens for 5 photos to check by eye.
- **T2 edit active while generating:** a counter in the hook records, for every generated token and every hooked layer, that the
  attention mask was present and the bias was added. Pass: count = (number of generated tokens incl. prefill) x (hooked layers)
  for every edited caption. Extra check: hiding all image tokens from all heads of the model gives a caption with no mention of
  either target (on all 10 photos).
- **T3 repeatability:** the same condition twice gives the same caption (greedy).
- **T4 screen yield:** report the share of targets kept by each screen (knockout and steering). Needed for the full run:
  enough kept targets, at least 30% of targets (otherwise extend with COCO val2014 minus the discovery pool, decided with the user).
- **T5 mention matcher:** print every caption with the detected categories; I read all of them and count wrong detections.
  Pass: no more than 1 in 50 captions with a wrong detection of a target category.
- **T6 cost:** seconds per target for all conditions; extrapolate the full run (must fit the plan, about 30 GPU-h on Qwen).
- **T7 not degenerate:** for the 2 groups and 1 random group, captions under the edits are still sentences (not empty, not
  repeated tokens) and RKC_cap / RSC_cap are computable. These numbers are not results and are not reported.

## 5. What was ill-defined and how it is settled
- Free-form outputs give 0/1 scores, so per-item ratios could divide by zero -> 3 prompts per test and a screen that guarantees a
  denominator >= 1/3 (3a, 3b).
- "Object-word probability after 'This image shows a'" (in the first plan) -> **dropped**: a category has many words ("person":
  man, woman, player ...), so one word's probability is not a defined measure of the object.
- Region tokens on non-square photos -> square gray canvas and a 50% coverage rule (section 2); checked in T1.
- Whether the attention edit acts on generated tokens -> checked in T2 before any use.
- Steering a full caption cannot show a change when both objects are always named -> steering uses a "main object" question (3b).
- Gemma-4 token grid on this canvas -> not used until the same T1/T2 checks pass on Gemma-4.

## 6. Changes after test run 1 (2026-11-30, job 3864140; outputs logs/e12_coco_caption/testrun)
Passed: T1 (400 tokens; token share vs area within 0.025), T2 counter (edit present at every generated token, 550 edited
generations), T3 (0 repeat differences), T4 (knockout screen 16/20, steering screen 10/10), T7 (0 broken captions of 820).
Failed or ill-defined, now fixed (spec v2):
- T5: target words missed ("red Ford Mustang" = car; "lone figure", "traveler", "motorcyclists", "bikers" = person) and two
  false hits ("bikes" of motorcyclists = bicycle; "cleaning gloves" = baseball glove). -> synonyms v2 (person, car and tv words;
  bike and glove rules; v1 in synonyms_v1.py). On the 319 captions of run 1 all 43 changed detections are corrections. Because
  v2 was written after reading these captions, T5 is judged again on 10 new photos (ids 10-19).
- Steering prompts 2 and 3 produced long explanations naming several objects -> all three prompts end with "Answer with one to
  three words." and steering answers are capped at 12 new tokens.
- T2 extra rule was wrong: hiding the whole image from all heads gives one identical caption for all photos ("...a person's hand
  holding a small, dark, textured object..."), i.e. no image information is left; the word "person" in it was counted for the 4
  photos with a person target. -> new rule: the hide-all caption is the same for every photo.
- The model names "person" with no image -> knockout screen also requires mean m on an all-gray canvas <= 1/3 (as on the grid).

## 7. Test run 2 (2026-11-30, job 3864479, photos 0-19; outputs logs/e12_coco_caption/testrun_v2)
Passed: T1 (400 tokens, share vs area within 0.025, none < 4 tokens), T2 (1,100 edited generations, edit present at every
generated token; hide-all caption identical for all 20 photos), T3 (0 differences), T4 (knockout screen 30/40, steering screen
15/20), T6 (90 s per photo with 3 head groups), T7 (0 broken of 1,760).
Failed: T5 on the 10 new photos (10-19): about 13 missed target mentions in about 250 captions (5%, rule <= 2%), almost all
person words ("spectators", "musher", "racers", "friends", "family"), plus "Siberian Husky" (dog) and one false hit
("toilet bowl" counted as bowl).
Fix (spec v3): person is not a target any more (person words are open-ended; still counted for the hallucination measure);
synonyms v3 adds person, dog-breed and toilet words (v2 kept in synonyms_v2.py). Without person targets COCO val2017 gives only
122 photos (244 targets; data/e12_coco_caption/items_v3.json) -> proposal: add COCO val2014 photos (on 172.16.32.34, captions
included) minus the discovery pool, same rules, up to 400 photos. T5 must be judged again on photos never seen before.

## 8. Test run 3 (2026-12-01, job 3866877, photos 200-209 of items_v3, never seen; outputs logs/e12_coco_caption/testrun_v3)
Passed: T1 (share vs area within 0.020), T2 (550 edited generations, edit at every token; hide-all caption identical), T3, T4
(knockout 13/20, steering 9/10), T7 (0 broken of 880). T6: 178 s per photo with 3 head groups (test 2: 90 s; other GPU node).
Failed: T5, about 20 missed target mentions in 327 captions (6%): "armchair" not counted as chair (~7); potted plant named
"terracotta pot", "planter", "plant inside" (~12). Non-target false hit: "landscaped bed" counted as bed.
Fix (v4): chair adds armchair, recliner, high chair, office chair; potted plant is not a target (its words are ambiguous: pot,
planter, plant); flower/garden/landscaped bed is not a bed. Items rebuilt: data/e12_coco_caption/items_v4.json (400 photos,
800 targets). T5 judged again on 10 photos never seen (ids 300-309 of items_v4).

## 9. Test run 4 (2026-12-01, job 3867223, photos 300-309 of items_v4, never seen; outputs logs/e12_coco_caption/testrun_v4)
All checks pass. T1 (share vs area within 0.015), T2 (550 edited generations, edit at every token; hide-all caption identical),
T3 (0 differences), T4 (knockout screen 16/20, steering screen 5/10), T6 (100 s per photo with 3 head groups, RTX A6000),
T7 (0 broken of 880).
T5 (read all 315 distinct captions): about 4 missed target mentions (1.3%, rule <= 2%): "computer screens" for a tv (2-3) and
"urinal" for a toilet (1-2). Both words are ambiguous (laptop screen; urinal is not always the annotated toilet) and are left out.
Other differences are the model's own naming (a bench called "woven chair", a bowl called "plate", "seating"), which the matcher
should not change.
Spec v4 is fixed for the full run (synonyms v4, items_v4.json, prompts and screens as in sections 3 and 6-8).
