# G5 result (2026-12-07; Pegasus 3977793; collect_g5.py -> out/G5_summary.csv): the write-gate edit on GatedDeltaNet heads is effective
Qwen3.5-9B. Text recall: four "<Name>'s code is <NNN>." facts, then a 4-option letter question about one of them (4 rotations, 200 items);
knockout = the asked fact's tokens hidden from a group, minus hiding another fact; ceiling = the same contrast with the fact deleted from
the input (0.51-0.52). Grids: knockout of the target cell on 100 grids screened for this model (fraction of the image-edit effect).
| task | all 768 DeltaNet heads | all 128 softmax heads | all 896 heads |
| text, facts right before the question | 0.98 of ceiling [0.96, 1.01] | 0.93 | 0.93 |
| text, ~150 filler tokens before the question | 1.16 of ceiling | 0.91 | 0.93 |
| grid (RKC) | 0.01 | 0.45 | 0.62 |
No-op edit exact (0.0); fact spans 9-10 tokens; hooks on all 8 + 24 layers.
-> The same write-gate edit that removes a text fact from the DeltaNet heads (as much as deleting it from the input) removes almost none of
an image cell. In Qwen3.5-9B the DeltaNet layers carry text facts to the answer but not the image; the image goes through the softmax layers.
