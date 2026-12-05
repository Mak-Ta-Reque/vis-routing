# E17 mechanism checks on Gemma-4-E4B (spec 2026-12-02, before any GPU run)
User request 2026-12-02 "do all of them" (LIMITATIONS_PLAN L6). Port of the Qwen3-VL-8B mechanism checks (App. A.7):
- Output swap (patch_ncs.py): heads' attention outputs after the image replaced by those of a run with cell i grayed.
- Split swap (patch_decomp.py): "pattern" (look) = reference attention weights x own values; "value" (pass on) = own weights x
  reference values at the image positions; "both".
  NCS_patch = mean_{i != t} P(c | patch i) - P(c | patch t), located question, 4 rotations, fraction of the item ceiling.
  Groups: 12 settings S (k=29) + 10 layer-matched random groups for the 4 control settings; first 100 Gemma-4 test items
  (gridkit ImageNet screen, n_dev=30).
- Head count: k in {1, 2, 4, 8, 16, 29} (29 = 8.7% of 336 heads), 10 layer-matched random groups per k, 50 items, 12 settings,
  steering beta=3 + knockout (gridkit eval_item).
Gemma-4 specifics: per-layer head size (global_head_dim on full-attention layers) handled by patching the attention output tensor
(b, q, h, d) inside eager_attention_forward; KV-shared layers record/patch the K/V they actually use.
Gate (test run, 6 items): no-op patch exact (|P - base| < 1e-3) for all 4 modes; patching ALL heads with the gray-target reference
removes most of P(correct) for "output"/"both" (as on Qwen).
