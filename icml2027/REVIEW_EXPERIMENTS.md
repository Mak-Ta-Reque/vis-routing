# Experiments for the reviewer-style questions (plan 2026-12-06; NOT started - user OK needed before full runs)

Rules as before: spec + test run first; new folders only; Pegasus; fill GPUs; no Claude in git. Costs in single-process GPU-h
(Qwen3-VL-8B ~2.3 s per item per test; divide by 3-4 for packed A100-80GB workers).

| ID | question | experiment | model / items | cost | priority |
|---|---|---|---|---|---|
| G1 | 1a-c | **Greedy causal selection.** Forward greedy on 50 dev items: each step adds the head with the largest gain in RKC (resp. RSC). Candidate pool per step = top-200 heads by an attribution-patching estimate of the gain, each verified on the dev items; k up to 30. Evaluate the greedy RKC set and RSC set on the other 149 items against the attention groups at the same k and 20 random groups; overlap(greedy RKC, greedy RSC) and with the attention groups. | Qwen3-VL-8B, grid | ~45 search + 10 eval | P0 |
| G2 | 2a-c | **Redundancy test.** Split each top-k group into disjoint halves A (odd ranks) and B (even ranks); RKC and RSC of A, B, A u B and of random halves. Redundancy index RI = RKC(A u B) - RKC(A) - RKC(B) (> 0: the halves back each other up). G2b: LLaVA head-count sweep k in {4, 16, 45, 89}. | Qwen (12 settings, 199 items), Gemma-4 (12, 100), LLaVA (12, 50) | 14 + 8 + 6 | P0 |
| G3 | 4a-c | **Head interactions.** (a) Leave-one-out over all heads of the group, 4 settings Qwen (k=100) and 12 Gemma (k=29): marginal contribution per head, number of antagonistic heads (negative marginal). (b) Shapley values from 200 random orders over the top-20 heads, 50 items, and pairwise interactions for the top-10. (c) Attention of head 18.14 to the cell when the other 49 heads are knocked out. | Qwen + Gemma | 25 + 12 + 1 | P1 |
| G4 | 5b-c, 2b | **Rerouting.** Under knockout of S, measure every other head's attention to the cell; output-swap the 20 heads whose cell attention rises most; double knockout S + those heads. Classify heads as router (look effect only), carrier (pass-on effect) or both. | Qwen, 4 settings, 100 items | 15 | P1 |
| G5 | 6b | **DeltaNet positive control.** Text-only key-value recall (fact early in the prompt, question at the end): block the write gates of the fact tokens in all DeltaNet heads vs block the same tokens from all softmax heads. If DeltaNet blocking lowers recall, the edit works and the grid result reflects the model. | Qwen3.5-9B, 200 prompts | 3 | P0 |
| G6 | 7c | **Resolution.** Main 4 settings at 2x canvas (896 px, 4x image tokens) and 0.5x (224 px), 100 items, 20 random groups, both tests. | Qwen3-VL-8B | 8 | P1 |
| G7 | 3a | **Gaze Heads protocol, strict.** Re-score the stored Gaze Heads free-text generations with a strict judge (allows "no match") and exact panel match; rerun their protocol at beta in {3, 1e4} with 20 layer-matched random groups. | Qwen3-VL-8B, comics, 120 samples | 4 + judge API | P0 |
| G8 | 1a, 7d | **Selector comparison** (CPU): attention (12), region-free (E20), gradient (E16), greedy (G1), random, any-layer random in one table on the same items. | - | CPU | after G1 |

Total ~150 GPU-h (~45 A100-80 h packed). Order: G5, G7, G2 (fast, P0) -> G1 -> G3, G4, G6.
Paper: App. H "Questions about the protocol" (added 2026-12-06), Discussion "Mechanism or protocol?" (added 2026-12-06).
