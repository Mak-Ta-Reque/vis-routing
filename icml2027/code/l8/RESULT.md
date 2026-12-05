# L8 result (2026-12-02, CPU, from out/E11_per_item.csv.gz; Qwen3-VL-8B, 7 benchmarks)
Blocked item = knockout rate >= 0.5 (answer flips from correct to wrong in at least half the rotations when the target cell is
hidden from the group). Tables: out/L8_last_token_blocking.csv, out/L8_question_features.csv.

- Mean knockout rate of last-token groups: CountBenchQA 0.13, Spatial457 0.08, MMStar 0.06, CV-Bench 0.05, VAW 0.01,
  MathVista 0.01, ImageNet 0.00 (question-word / answer groups: 0.19-0.71).
- Only the REFERRING last-token groups block items: cm-ref-last / co-ref-last block 26% / 20% of CountBenchQA items, 12% / 14%
  of Spatial457, 10% / 12% of MMStar, 4% / 6% of CV-Bench (all counting questions there), 0% of ImageNet and MathVista.
  Ordinal last-token groups almost never: cm-ord-last <= 8% (CV-Bench), co-ord-last 0% everywhere.
- Blocked questions are counting ("How many X ...") and compositional spatial/attribute questions ("What shape is the gray
  object behind the gray bicycle?"). They are not longer (CountBenchQA 8.1 vs 8.1 words; Spatial457 blocked ones are SHORTER,
  16 vs 24 words) and their image-edit ceiling is similar (0.80 vs 0.83 on CountBenchQA).
- Item knockout rates of last-token and question-word / answer groups correlate r = 0.16-0.47: partly the same fragile items.
Text consequence: qualify "last-token heads do not block" -> true for ordinal last-token groups and for recognition questions
(ImageNet, VAW, MathVista); referring last-token groups block a minority of counting and compositional questions (up to 26%).
