# Response to the reviewer-style questions (2026-12-06)

Status per question: **A** = answered by existing results (paper location given), **T** = answered, but the paper must say it more
clearly (text change made 2026-12-06), **X** = needs a new experiment (plan in `REVIEW_EXPERIMENTS.md`, IDs G1-G8).
Evidence: `icml2027/code/<exp>/RESULT*.md`, `icml2027/out/*.csv`.

## The central question
*How do you establish that the findings reflect visual-routing mechanisms rather than artifacts of head selection, intervention and
evaluation protocols?*

We vary each protocol part independently and keep only the conclusions that survive every variation.

| protocol part | variations tested | what survives |
|---|---|---|
| head selection | 12 attention scores; region-free image attention (E20); gradient x activation, no attention (E16); bootstrap re-discovery (E25); top-k for k = 1-100 (E10, E17); leave-one-out (E18) | question-word/answer heads block, last-token heads do not; re-found groups keep 96-98 of 100 heads and their scores |
| intervention | attention knockout; output swap; mean and resample ablation (E23); split swap look / pass on (App. A.7, E17); position-limited knockout (E23); write-gate edits on DeltaNet (E6b); strength beta 1-1e4 (E1); turn-down edit; float32 (E3) | blocking by question-word/answer groups under every removal; last-token heads carry content under output removals but not under knockout; gentle steering is selective, strong steering is not |
| evaluation | letter read-out on grids (199 main + 187 held-out, analysis fixed before scoring); 7 benchmarks (E11); free-form COCO captions (E12); failed-screen items (E19); language tasks (E26) | same ordering of reading places everywhere; effect sizes depend on the task |
| model | Qwen3-VL-8B/4B, Gemma-4-E4B, Gemma-3n, LLaVA-1.5-7B (E24), Qwen3.5-9B hybrid (E6b) | knockout ordering holds on every model; gentle steering transfers except to LLaVA |
| statistics | 250-500 layer-matched random groups, two-sided Holm (E21); any-layer random groups (E22); bootstrap CIs (E12, E25); held-out confirmation | all knockout claims pass two-sided Holm at R = 500 |

Conclusions that survive all variations are stated as model properties; conclusions that change with a variation are stated as
protocol-specific (paper: Discussion "Mechanism or protocol?" + App. H). Remaining gap: no selection by causal effect (G1).

## 1. Head selection
- *Why attention-based ranking instead of causal selection?* **T** The paper studies the selection rules that published methods use
  (Gaze Heads, visual retrieval heads) and asks when they yield causal heads; attention ranking is the object of study. A selector that
  does not read attention is E16 (gradient x activation): 3 of 4 groups steer like the attention groups, only one blocks strongly.
  Selection by causal effect: **X G1**.
- *Compare with combinatorial / greedy causal selection?* **X G1**.
- *Overlap of optimal steering and knockout heads?* Partly **A** (the same group steers and blocks; E16 steering heads need not block);
  separately optimized sets: **X G1**.

## 2. Steering / knockout asymmetry
- *Why does steering need fewer heads?* **T** Steering adds a signal (a few heads can push), knockout must remove a signal that several
  heads carry; E18 shows a single head can counteract knockout; E23 shows last-token heads carry the cell but take it from elsewhere
  when their attention is cut. Direct test: **X G2**.
- *Demonstrate redundant pathways?* **X G2** (disjoint halves; redundancy index) + **G4** (rerouting).
- *Across models?* **A/X** Qwen3-VL-8B: 5 vs ~63 heads (E10); Gemma-4: 4 heads already block (E17) -> the size of the asymmetry is
  model-specific; LLaVA head-count sweep: **X G2b**.

## 3. Intervention strength
- *Reproduce the exact Gaze Heads protocol?* **A/T** Released code reproduces their top-100 heads (App. A.1); their free-text + LLM-judge
  protocol on comics gives 68.3% (they report > 0.7); 5 layer-matched random groups give 16.3% (repo GAZE_HEAD_REPRODUCTION_NOTES.md).
  Added to App. H. The judge must always pick a panel and matches by meaning (likely inflation): strict re-scoring + beta sweep under
  their protocol **X G7**.
- *Sensitivity to strength, head count, architecture?* **A** beta 1-1e4 (E1), k 1-100 (E10, E17), 5 architectures; summary in App. H.
- *Strong steering vs coherence / language?* **A** E1: 4-38% broken read-outs from beta = 10; E14: at 1e4 steered heads put 0% attention
  on text; E26: beta = 1e4 drops MMLU by 18-49 and HotpotQA by 36-54 points (random groups too).

## 4. Head interactions
- *Why does adding one head reduce knockout?* **A/T** E18: head 18.14 halves RKC in all four question-word rankings, does nothing alone;
  its attention looks ordinary. Mechanism: **X G3c**.
- *Isolated or systematic?* **X G3a** (leave-one-out over all heads, Qwen and Gemma).
- *Quantify redundancy / synergy / antagonism?* **X G3b** (Shapley sampling / pairwise interaction on the top-20).

## 5. Activation patching vs knockout
- *Why different conclusions?* **A/T** Knockout cuts a head's attention to the cell; the head can still receive the cell's content
  through other tokens that earlier layers have mixed. Output swap replaces what the head writes, including content it received
  indirectly. Knockout limited to the question-word rows gives 89-94% of the effect, the last row alone nothing (E23); split swap:
  last-token heads act through where they look, not through what they read (App. A.7, E17).
- *Alternative pathways?* **X G4**.
- *Carry vs control routing?* **T/X** Split swap separates "look" from "pass on" (App. A.7, E17); per-head router / carrier
  classification **X G4**.

## 6. Hybrid architecture
- *Are DeltaNet and softmax interventions comparable?* **T** Not identical (attention bias vs write-gate logit); both stop the region's
  content from entering the head; both checked (no-op exact, exact decomposition). Stated in App. G/H.
- *Rule out an ineffective DeltaNet intervention?* Partly **A** (no-op exact, hooks fire on every layer, decomposition exact; hiding all
  image tokens from all 768 DeltaNet heads changes little while hiding them from 128 softmax heads removes the answer). Positive control
  that the write-gate edit can change outputs: **X G5**.

## 7. Robustness
- *CIs, significance, seeds?* **A/T** Rank p against 250-500 random groups with two-sided Holm (E21); bootstrap CIs (E12, E25);
  re-discovery spread (E25, s.d. <= 0.03); determinism check (E0). Summary in App. H.
- *Independent data?* **T** Discovery on comics/COCO strips, evaluation on disjoint ImageNet grids; beta and k from ablations on main
  items, confirmed on 187 held-out grids scored after the analysis was fixed (App. A.4). Stated in App. H.
- *Question types, resolutions, natural images?* **A/X** 2 question types x 7 benchmarks; natural photos in captions (E12) and benchmark
  images; resolution **X G6**.
- *Baselines beyond layer-matched random?* **A** any-layer random (E22); attention sinks, text-heavy heads, whole layers (App. A.5);
  region-free image attention (E20); gradient selector (E16).

## 8. Novelty
- *New vs Gaze Heads / visual retrieval heads?* **T** (i) both methods are two cells of one 12-setting design, and the reading place -
  not the score family - decides blocking; (ii) the standard steering validation at beta = 1e4 cannot separate found from random heads;
  (iii) steering and blocking need different head counts; (iv) knockout and output removal disagree for last-token heads; (v) the
  routing goes through softmax layers in a hybrid linear-attention model.
- *New mechanism?* **T** Mechanistic statements that survive all variations: question-word/answer heads need the region while they read
  the question; last-token heads route by where they look, and their content reaches the answer by other paths; strong steering fails by
  saturation (0% attention to text). No claim of a complete circuit.
- *Intrinsic vs protocol-specific?* **T** Discussion "Mechanism or protocol?": intrinsic = ordering of reading places,
  need-the-region-while-reading, the softmax route in the hybrid model; protocol-specific = absolute effect sizes, best beta, head counts
  per model, steering success on LLaVA.
