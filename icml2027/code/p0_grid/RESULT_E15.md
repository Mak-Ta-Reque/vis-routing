# E15 result (2026-12-02/03; Pegasus 3889599 discovery; noise_ceiling_e15.py on logs/persample_e15 = 10 old + 2 new ordinal_out)
Per-strip discovery for cm-ord-out and co-ord-out (400 strips, same builder/seed/scoring as the other 10 settings) added; the
split-half ceiling now covers all 12 settings (out/E15_noise_ceiling_k100.csv, _k20.csv; 200 half-splits).
- Within a setting (ceiling), top-100: 96-99 shared heads (ord-out: comics 98.9, coco 97.1).
- Across settings, top-100, median [min, max] shared heads (fraction of the ceiling):
  attention source 51.6 [35.8, 79.1] (0.53); query type 70.4 [35.2, 78.8] (0.72); corpus 83.8 [78.5, 90.5] (0.86).
  -> the query-type median moves from ~55 (10 settings) to 70 (12 settings), as the audit predicted (~71). Text must follow.
- Top-20: attention source 8.4 of 20 (0.44 of ceiling); query type 8.6 (0.44); corpus 15.5 (0.80).
