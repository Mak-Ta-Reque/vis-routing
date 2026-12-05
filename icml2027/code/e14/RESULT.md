# E14 result (2026-12-02, Pegasus jobs 3883123 test, 3883185 full; Gemma-4-E4B, k=29; out/E14_layers.csv, out/E14_attention.csv)
(A) Hook check, 5 grids, edit on all heads of ONE layer at a time: attention of that layer moves in all 42 layers and all four
    layer types (20 sliding, 15 sliding KV-shared, 4 full, 3 full KV-shared); no layer ignores the hook; no non-finite rows.
    Share on the boosted cell: beta=3 from 0.01-0.03 to 0.16-0.31; beta=1e4 to 1.00.
(B) Steered heads of 4 settings, 20 grids, rotation 0, steer to each cell:
    beta=3: boosted cell 0.35-0.51 of the last-row attention, other cells <= 0.005, text 0.48-0.65; letter mass >= 0.998.
    beta=1e4: boosted cell 1.00, text 0.00 (the heads stop reading the prompt). Answer format breaks for the question-word /
    answer groups (letter mass 0.04 cm-ref-qsp, 0.08 co-ord-out; 100% broken readouts) but not for last-token groups (0.98-1.00).
Text: App. A.8 / Limitations: the hook acts on every Gemma-4 layer type incl. KV-shared layers; scope = softmax attention.
