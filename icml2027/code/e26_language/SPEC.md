# E26 specification: do the head edits harm language tasks? (written 2026-12-01, before any GPU run)

User request (2026-12-01): "see the performance degradation of the model in text generation in language tasks: does knockout and
steering affect text generation performance when there is no image as input; try 1 RAG and 1 QA benchmark; check how much
degradation happens due to the visual attention modification." The user chose all three conditions below (2026-12-01).
Rule from the user (2026-11-30): first a test run; nothing ill-defined is run.

Key fact: the steering and knockout edits add a bias only to attention scores toward image tokens. With no image there are no
image tokens, so the edits are a no-op by construction. Condition A checks this; conditions B and C measure real side effects.

## 1. Data (CPU, fixed seed 26) -> data/e26_language/items.json
- **QA: MMLU** (cais/mmlu, all/test, 14,042 questions, 57 subjects). 1,000 questions: 18 per subject in a fixed shuffled order
  (subjects with fewer test questions give all of theirs), then the first 1,000 of the shuffled pool.
  Prompt: "The following is a multiple choice question about {subject with spaces}.\n\n{question}\nA. {c0}\nB. {c1}\nC. {c2}\n
  D. {c3}\nAnswer with only the letter." Readout: one forward pass, probabilities of the 4 letter tokens (as in the grid tests).
  Scores: accuracy (top letter = gold) and mean P(gold) (letters renormalized).
- **RAG: HotpotQA, distractor setting** (hotpotqa/hotpot_qa, distractor/validation, 7,405 questions; each question comes with 10
  paragraphs, 2 of which hold the answer). 500 questions, random with seed 26. Prompt: "Answer the question using the passages
  below.\n\n[1] {title}: {sentences joined}\n...\n[10] ...\n\nQuestion: {question}\nAnswer with a short phrase only."
  Greedy decoding, at most 24 new tokens. Scores: exact match (EM) and token F1 with the standard SQuAD/HotpotQA answer
  normalization (lower case; remove punctuation, the articles a/an/the, extra spaces).
- **Unrelated photo** (condition B): each question gets one photo from E12 items_v4 (fixed by seed 26), on the same 640 x 640 gray
  canvas, with its first target region as the edited region (region tokens as in E12, >= 50% coverage).

## 2. Head groups
The 4 Qwen3-VL-8B settings with random controls in E12: cm-ref-qsp, co-ord-out (question-word/answer heads), cm-ord-last,
co-ref-last (last-token heads); k = 100; per setting the found group S and 10 layer-matched random groups from the same head-set
file (44 groups).

## 3. Conditions (each compared with the same input without any edit)
- **A. Text only, edit on.** No image. The edit code runs with the same hooks as in E11/E12 and an empty set of image positions.
  Expected: outputs bit-identical to no edit. 50 questions per benchmark, the 4 found groups, the 4 edits of condition B.
- **B. Unrelated photo + edit.** Photo first, then the text prompt (chat template as in all runs). Edits on the heads of the group,
  at every query position: (B1) knockout, -1e4 on the region tokens; (B2) gentle steering, +3 on the region, -3 on the other image
  tokens; (B3) strong steering, +1e4 / -1e4 (the default of earlier work); (B4) turn-down edit, 0 on the region, -1e4 on the other
  image tokens. Baseline: same photo + prompt, no edit. Also reported: the effect of adding the photo at all (no-edit with photo vs
  text only).
- **C. Whole-head ablation, text only.** No image. The output of every head of the group is set to zero (its slice of the
  attention output before o_proj, at every position, prompt and generated). Zero, not mean, ablation: a mean over positions is
  undefined during generation (one position per step). Generic damage from removing 100 heads is controlled by the 10 random
  groups of the same layers.

## 4. Reported numbers
Per benchmark, group and condition: score difference to its baseline (accuracy / P(gold) for MMLU, EM / F1 for HotpotQA), with a
95% paired bootstrap interval over questions (2,000 draws). For S: its drop against the 10 random groups (rank, and mean of the
random drops). Nothing else is reported as a result.

## 5. Test run (before anything else; Pegasus, 1 Slurm job)
30 MMLU + 20 HotpotQA questions; groups: cm-ref-qsp S, 1 random group of cm-ref-qsp, and cm-ord-last S.
- **L1 no-op:** condition A outputs identical to no edit (letter probabilities equal to the last bit; same generated text).
- **L2 ablation hook:** (a) a hook that zeroes no head leaves outputs identical; (b) heads x head_dim == o_proj in_features in
  every layer; (c) zeroing all heads of all layers changes the MMLU answer distribution (sanity that the hook acts); (d) the
  counter shows the hook ran at every generated token.
- **L3 photo condition:** 400 image tokens, region tokens >= 4, edit present at every generated token (counter as in E12).
- **L4 scoring:** EM/F1 of a gold answer against itself = 1; normalization unit tests; baseline MMLU accuracy and HotpotQA EM/F1
  printed (should be in the range reported for 8B instruct models; a very low value means a prompt/readout problem).
- **L5 answer format:** read all HotpotQA answers; the share that is a short phrase (not a sentence or explanation) must be >= 90%;
  otherwise change the prompt and repeat.
- **L6 cost:** seconds per question per condition; extrapolate the full run.

## 6. Test run (2026-12-01, job 3869978; outputs logs/e26_language/testrun)
All checks pass. L1: condition A identical to no edit in 600/600 runs (letter probabilities to the last bit, same text).
L2: zeroing no heads leaves 50/50 outputs identical; zeroing all heads changes 30/30 MMLU answers; o_proj slicing correct in
every layer; the ablation hook ran once per layer per forward step (prompt and each generated token). L3: 400 image tokens,
region >= 20 tokens, edit present at every generated token. L4: scoring unit tests pass; baselines (30 / 20 questions) MMLU
accuracy 0.70 (text and photo), HotpotQA EM 0.70, F1 0.76 (text) / 0.79 (photo). L5: 316/340 HotpotQA answers <= 8 words (93%,
rule >= 90%); I read all answers: the base answers are short phrases; the long or broken answers come from the edits themselves
(strong steering beta=1e4 gives "666666...", empty strings or unrelated objects; ablating cm-ref-qsp S gives "None of the
above."), which is what the test measures, so the prompt stays as is. L6: per question about 0.3 s (text, MMLU much faster than
HotpotQA), 0.3 s per ablation, 0.5 s per photo edit. Full run (1,500 questions, 44 groups, 4 edits + ablation + bases) is about
36 single-process GPU-h, about 12 A100-h with packed workers. Spec unchanged.

## 7. Full-run design (user 2026-12-01: "make sure this is sufficient to test the effect of visual head intervention")
Changes to section 2 for sufficiency:
- All 12 found groups S (k=100), not only 4: every setting gets conditions B and C (A for all 12 on the first 50 + 50 questions).
- Condition C (the specificity question: are the visual heads also needed for language?) uses 20 layer-matched random groups for
  each of the 4 control settings (smallest rank p 1/21 = 0.048); condition B uses the first 10 of them (as in E12).
- Power: 1,000 MMLU / 500 HotpotQA questions give a 95% interval of about +-2 / +-3 points on a paired accuracy / EM change.
- Reported per benchmark and, for HotpotQA, per question type (bridge, comparison); plus the effect of attaching the photo.
Units of work: (group, condition, chunk of 100 questions); bases (text, photo) once per question. Groups: 12 S + 4 x 20 random
(rand00-rand19; B only for rand00-rand09). Cost about 50 single-process GPU-h (about 17 A100-h packed).
