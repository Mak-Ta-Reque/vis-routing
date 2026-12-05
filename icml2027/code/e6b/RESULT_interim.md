# E6b interim (2026-12-03 16:00): test, sanity, discovery done; eval 3912591 running
- Test 3908683: exact decomposition on real activations, max relative error 0.0035-0.005 over all DeltaNet calls (bf16 output limit;
  2e-7 in fp32). No-op edit exact; hooks fire on 8 full-attention + 24 DeltaNet layers.
- Sanity 3909342 (4 clean grids, located question, P(correct)): hiding ALL image tokens from all 768 DeltaNet heads: 0.94-0.998
  (base 0.99-1.00); from all 128 full-attention heads: 0.15-0.38. Steering all DeltaNet heads (+-3 on the write-gate logit) gives
  P(chosen class) 0.05-0.71, all full-attention heads (+-3 attention bias) 0.11-0.99.
  -> In Qwen3.5-9B the image reaches the answer through the 8 full-attention layers; DeltaNet memory is not the route.
- Discovery (out/E6B_discovery.csv; 200 strips per corpus, 8 settings): DeltaNet heads read the target panel (best share 0.14-0.19,
  best full-attention ~0.15-0.17); hybrid top-78 = 22-56 DeltaNet heads for ordinal / question-word settings, 72-75 for referring
  last-token settings. Top DeltaNet heads L12H10, L16H1 (same as headfinder README). Exact vs headfinder-approx DeltaNet top-78
  share only 35-54 heads.
