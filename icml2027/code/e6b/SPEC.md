# E6b: Qwen3.5-9B hybrid head finding over all 896 heads (spec 2026-12-03, before any GPU run)
User 2026-12-03: implement the GatedDeltaNet head finding (headfinder idea) with fixes, without changing the headfinder library, and run.
Model: Qwen/Qwen3.5-9B, 32 layers = 8 full-attention (16 heads) + 24 GatedDeltaNet (32 value heads) = 896 heads; thinking off.
Fixes vs headfinder (see e6b.py docstring; checked 2026-12-03): (1) hooks on the layer instances (headfinder patched the module
function, which the layers never call: 0 calls in a CPU test in its own env); (2) exact DeltaNet read share via the value-form
decomposition o_t = sum_s W(t,s) v_s (relative error 2e-7 against the transformers kernel on random tensors; headfinder's formula
overstates an aligned region 2-6x on synthetic data); (3) DeltaNet edits on the write-gate logit (in_proj_b output) of the head.
Discovery: 200 discovery strips per corpus (disc4b), 8 settings = {comics, coco} x {ordinal, referring} x {last token, question
words}; the answer reading place is left out (needs generation). Score = share of the head's read on the target panel (full
attention: attention mass; DeltaNet: exact contribution share); ordinal = mean over the 6 panel prompts.
Groups: hybrid top-78 (8.7% of 896, as k=100/1152 for Qwen3-VL-8B) per setting + 20 layer-matched random groups; for cm/co-ref-qsp
also DeltaNet-only top-78 and full-attention-only top-11 (8.7% of 128), 10 random groups each.
Items: own leak screen of the 248-grid pool (located question, 4 rotations, full >= 0.9, cell grayed <= 0.4, gray image <= 0.4),
first 100 clean grids; RKC (knockout -1e4: attention mask / write gate) and RSC (beta=3: attention bias / write-gate logit +-3).
Test run (1 job): T1 exact decomposition on real activations (max relative error <= 1e-3 on every DeltaNet layer call) and the
shares of one strip; T2 no-op edit exact, hooks fire on both layer kinds, knockout of the target cell with all DeltaNet / all full /
all heads lowers P(correct) more than knockout of another cell; screen of 6 grids.
Known limit: the causal conv (kernel 4) before q/k/v lets a blocked token reach the next 3 positions.
