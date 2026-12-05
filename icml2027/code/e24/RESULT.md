# E24 result (2026-12-05; LLaVA-1.5-7B via gridkit; collect_e24.py -> out/E24_summary.csv)
Own discovery (600 strips x 12 settings), own screen (106 of 249 ImageNet grids clean), k = 89 (8.7% of 1,024 heads), 20
layer-matched random groups, first 50 test grids, steering beta=3, knockout -1e4. Gate on 12 items passed (NCS+ 0.99, CERS+ 0.45,
random NCS 0.028; behavioural cell map 12/12; embedding diagnostic 0.56 reported only).
- Knockout (RKC), mean by reading place: question words 0.10, answer 0.05, last token 0.00. Beat all 20 random groups (p = 0.048):
  co-ref-qsp 0.18, cm-ref-qsp 0.13, co-ref-out 0.09, co-ord-qsp 0.08, co-ord-out 0.07; cm-ord-qsp 0.016 / cm-ref-out 0.02 / cm-ord-out
  0.015 do not; no last-token group blocks (<= 0.001).
- Steering (RSC, beta=3) is weak on LLaVA: only co-ref-out 0.13 (p = 0.048) and cm-ord-last 0.02 (tiny) beat random; question-word
  groups break the answer format on 24-26% of readouts (collapse) and score <= 0.06.
-> The reading-place ordering for knockout (question words > answer > last token) holds on a third family, with smaller effects;
gentle steering does not transfer at beta=3 (the gridkit pipeline would choose beta per model on dev items; we fixed it at 3).
