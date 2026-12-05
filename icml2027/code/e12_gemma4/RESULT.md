# E12 on Gemma-4-E4B (2026-12-05; k=29; collect = e12_coco_caption/collect.py on logs/e12g_full -> out/E12_gemma4_summary.*)
Screen: 486 knockout targets, 243 steering pairs (486 objects) kept of 800 / 400. co-ord-qsp S is missing 2 of 20 chunks (439 objects;
rerun 3951799) - its numbers are partial.
- Knockout RKC_cap: question-word / answer groups 0.28-0.48 (Qwen3-VL-8B 0.08-0.15); captions lose the object in 30-48% (control box
  4-5%). Ordinal last-token groups 0.10-0.11, referring last-token 0.04-0.05. Tested groups vs 10 random: all p = 0.09.
- Steering RSC_cap: question-word / answer 0.63-0.87; ordinal last-token 0.61-0.69; referring last-token 0.18-0.19 (co-ref-last p = 0.18).
- Hallucination (CHAIR-i, all photo categories): 4.8-6.4% under the edits vs 6.2% unedited, 7.5% with the box grayed.
