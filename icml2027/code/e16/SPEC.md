# E16 gradient-based head finder (spec 2026-12-02, before any GPU run)
User request 2026-12-02 "do all of them" (LIMITATIONS_PLAN L5). Qwen3-VL-8B.
Discovery: 200 gridkit discovery strips per corpus (comics, COCO; disc4b strips, the 600-strip corpus also used for Gemma-4 and
Qwen3-VL-4B), ordinal and referring questions (same prompts as the attention finder). The model answers greedily (<= 16 tokens);
score A_h = sum over positions after the image of grad x activation of the head's attention output (o_proj input slice), gradient
of log P(own answer). Setting score = mean over strips. 4 new settings: e16_{comics,coco}_{ordinal,referring}.
Test: top-100 per setting + 20 layer-matched random groups (same rule as the main table), 199 items, RKC (knockout) and RSC (beta 3).
Question: does a finder that does not read attention give heads that steer and block like the question-word / answer groups?
Note (test 2026-12-03): for "Find the X." Qwen3-VL answers in its grounding format (a JSON box); that answer is kept (a localisation answer).
Test run: 3 strips per corpus and question; checks: finite scores, nonzero gradients in every layer, answers are short phrases,
logP finite; cost per strip.
