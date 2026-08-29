# Gaze-Head / VIR causal steering — reproduction & evaluation notes

Working notes from the geaze-head reproduction + vis-head cross-comparison
arc (2026-08-21/22). Written so a future Claude session (or you) can pick
this up without re-deriving it.

## Repos involved

- `/mnt/abka03/Projects/vis-head/` — your own VIR/gaze-head research repo.
- `/mnt/abka03/Projects/geaze-head/` — the paper's official released code
  (`rohitgandikota/gaze-heads`, arXiv 2606.14703 "Gaze Heads: How VLMs Look
  at What They Describe"). Confirmed byte-identical steering mechanism to
  vis-head's own (`gaze_heads/steering.py` vs `vis_head/steering.py` diff to
  only two things vis-head added later: the layer-matched control functions,
  and two defensive fixes for Gemma-3n/Gemma-4 attribute lookups).
- Python env for everything: `/mnt/abka03/.conda/virheads/bin/python`
  (conda env `virheads`). `.bashrc` is NOT sourced by the Bash tool in this
  session — env vars (e.g. `OPENAI_API_KEY`) must be sourced explicitly per
  command from `/home/abka03/.claude/jobs/942c2ffc/tmp/openai_env.sh`.

## The paper's real protocol (confirmed by reading the released code, not just the paper text)

- **Discovery corpus**: raw COMICS corpus (Iyyer et al. 2017), 500
  randomly-sampled 6-panel strips, gap=6px between panels (matches
  vis-head's own default — earlier claims of a 0px gap / letter-overlay in
  the paper were WRONG, corrected after reading `gaze_heads/common.py`).
- **Evaluation corpus**: 500 GPT-Image-1-generated OpenAI comic strips
  (`baulab/openai-comic-strips`), DISJOINT from the discovery corpus. Never
  mix these two — this was the one real methodology gap vis-head's earlier
  runs had (discovering on the same comics used for eval), now fixed.
- **Gaze score**: mean diagonal of the queried-panel × attended-panel
  attention matrix, averaged over the 500 discovery strips. Simplest of all
  methods tried.
- **Judge**: originally Claude; this session ported to OpenAI GPT-4o
  (`gaze_heads/judge.py`, kept the same public interface so `03/04/05_*.py`
  needed no changes). `DEFAULT_JUDGE_MODEL = "gpt-4o"`.

## Head-selection methods compared (all on Qwen3-VL-8B-Instruct, 500 raw-corpus comic strips, same seed)

Implemented in `geaze-head/01d_discover_gaze_heads_all_methods.py`, reusing
`vis_head/vir_extra.py` functions directly (not reimplemented):

| method | what it measures | top-100 overlap with gaze |
|---|---|---|
| **gaze** (paper's original) | mean diagonal attention | — |
| **rank_mean** | outlier-robust mean rank across strips | 0.90-0.98 (converges with gaze) |
| **query_follow** | diagonal minus off-diagonal (controls for position-biased heads) | 0.90-0.98 (converges with gaze) |
| **snr** | mean/std of diagonal across strips | ~0.00-0.02 (near-total outlier) — rewards *consistency of a weak signal*, finds early-layer (L0-18) heads with modest but stable attention, systematically disjoint from the real (late-layer, higher-magnitude) gaze heads |
| **neg_entropy** | negated attention entropy (target-agnostic — vir_extra's own docstring warns against using this as a primary criterion) | ~0.00-0.02 outlier — position-blind concentration, not query-following |

**Takeaway**: gaze/rank_mean/query_follow are three views of the same real
signal. SNR and neg_entropy each fail for distinct, identifiable reasons and
should not be used as standalone selection criteria.

Excluded from this comparison (not standalone discovery-time scores):
`query_agnostic_correction` (needs an extra neutral-prompt pass not
collected here), `ablation_effect`/`direct_logit_attribution` (need a
ground-truth answer token only available at causal-eval time).

## Causal evaluation — three different protocols tried, with a clear conclusion about which to trust

### 1. VQA/comics + GPT-4o judge (the paper's own protocol)
- Free-text generation ("what's the main action..."), judged by GPT-4o:
  does the text semantically describe the target panel (forced 1-of-6
  choice, chance=1/6)?
- Results (20 held-out strips × 6 panels = 120 samples/condition):
  gaze_top100 = **68.3%** (comics-discovered) / **83.3%** (ImageNet-grid-
  discovered) — closely matches the paper's own reported >0.7 claim.
- **Caveat found this session**: the judge prompt (`judge.py:145-186`) has
  two built-in leniency mechanisms — it's forced to always pick *some*
  panel even for vague text ("if generic... still pick whichever panel it
  best matches"), and it does full-context semantic matching (not exact
  match) against panels that often share thematic/lexical content. This is
  a plausible source of *inflated* accuracy relative to a stricter metric.
  Not fully quantified — a natural follow-up experiment would be re-scoring
  the same generations with a stricter judge (allow "no clear match").

### 2. Layer-matched control (`vis_head.steering.layer_matched_random_controls`), same VQA/comics task
- Script: `geaze-head/06_steer_vqa_layer_matched_control.py`.
- gaze_top100 = 68.3% vs. **5 layer-matched control draws**: mean=16.3%,
  std=7.4% (best single control 30.0%). 0/5 controls beat gaze.
  Permutation p < 0.167 (the floor for R_CTRL=5; `capped_layers={}`, exact
  histogram match, no layers needed relaxing).
- Much stronger evidence than a raw percentile-based control
  (`sample_non_gaze_heads`, geaze-head's own weaker default) since it rules
  out "the heads are just deeper" as the explanation.

### 3. MCQ/ImageNet-grid pointing game — the strict, no-LLM-judge test
- Original vis-head protocol: `mcq_causal_intervention.ipynb` /
  `experiments/17_pointing_game_demo_reproduce.py`. Qwen2-VL-7B-Instruct +
  vis-head's own top-30 VIR heads (discovered directly on this task, not
  transplanted). Grid sizes 2x2/3x3/4x4, 100 samples/size, 4-option exact
  letter match, chance=0.25. Conditions: no-cue baseline / language
  location-cue baseline / attention-steered. Results:
  `logs/mcq_causal_intervention/summary.json` — steered clears no-cue with
  p<1e-4 at every grid size (0.57/0.50/0.47 vs 0.26-0.29 baseline).
- **First rerun (confounded)**: swapped BOTH the model (→ Qwen3-VL) AND the
  head set (→ comics-discovered gaze top-100) at once —
  `experiments/18_mcq_causal_intervention_gazehead_qwen3.py`. Results much
  weaker (steered barely beats no-cue: 0.31/0.32/0.28 vs 0.29/0.17/0.23,
  only significant at 3x3). Confounds domain-transfer, model-swap, and
  method-swap together — hard to interpret.
- **Isolated rerun (the good one)**: kept the VQA setup completely fixed
  (same Qwen3-VL-8B-Instruct, same gaze top-100 heads, same steering
  mechanism/hyperparams) and ONLY swapped the evaluation side: MCQ/
  ImageNet-grid data + layer-matched R_CTRL=5 control instead of no-cue/
  loc-cue baselines — `experiments/19_mcq_layer_matched_control_gazehead_qwen3.py`.
  Results (`logs/mcq_layer_matched_control_gazehead_qwen3/summary.json`):

  | grid | no_cue | gaze_top100 | R_CTRL mean±std | controls beating gaze |
  |---|---|---|---|---|
  | 2x2 | 0.29 | 0.31 | 0.186±0.097 | 0/5 |
  | 3x3 | 0.17 | **0.32** | 0.126±0.080 | 0/5 |
  | 4x4 | 0.23 | 0.28 | 0.140±0.070 | 0/5 |

  **Gaze heads beat every layer-matched control draw at every grid size**,
  even where the no-cue comparison alone was too noisy to show it (2x2,
  4x4). This is the cleanest, least-confounded positive result for the
  gaze-score method on a domain it wasn't discovered on.

## Head-to-head: comics vs ImageNet-grid as the DISCOVERY corpus (the 2x2 grid)

Ran all four cells (discovery corpus x eval task) under the same
layer-matched R_CTRL=5 control methodology, to settle "which corpus should
I discover heads on":

| Discovery corpus | VQA/comics (GPT-4o judge) | MCQ/ImageNet-grid (exact match) |
|---|---|---|
| **Comics** (500 raw strips) | 68.3% vs ctrl mean 16.3% — beats 0/5 controls | 0.28-0.32 (by grid size) vs ctrl mean 0.13-0.19 — beats 0/5 controls at every size |
| **ImageNet-grid** (500 samples) | 81.7% vs ctrl mean 23.8% — beats 0/5 controls | 0.36-0.44 vs ctrl mean 0.45-0.55 — beats only 2/5 controls, perm p=0.50-0.67 |

Scripts: `geaze-head/06_steer_vqa_layer_matched_control.py` (both VQA cells,
`--gaze-ranking` pointed at `gaze_discovery_raw_snr/` or
`gaze_discovery_imagenet_snr/`), `vis-head/experiments/19_...py` (comics
heads on MCQ) and `experiments/20_...py` (ImageNet heads on MCQ, "home
turf"). Full MCQ/ImageNet numbers for ImageNet-discovered heads: 2x2
gaze=0.44 (ctrl 0.55±0.20), 3x3 gaze=0.43 (ctrl 0.47±0.22), 4x4 gaze=0.36
(ctrl 0.45±0.23).

**Finding**: comics-discovered heads generalize robustly in both
directions (beat controls on both eval tasks, including cross-domain).
ImageNet-grid-discovered heads win on VQA/comics but FAIL on their own
home domain (MCQ/ImageNet-grid) — random layer-matched controls beat or
tie them in the majority of draws at every grid size, with 2-3x higher
control variance there than anywhere else in the grid (std 0.20-0.23 vs
0.07-0.10 elsewhere).

**Likely explanation**: the MCQ steering intervention always forces
attention onto the ground-truth-correct target cell regardless of which
heads are used (only the head SET varies, not the target); with
swap_bias=10000 this is a near-total forced override. On a small, saturable
forced-choice task (2-16 discrete, semantically distinct options), almost
any 100-head set in the right layers can channel that forced signal to a
correct answer once attention is pinned there — so head-selection quality
becomes hard to distinguish, hence the wide erratic control spread. VQA/
free-text generation (6-way open-ended semantic description) is far less
saturable, so real head-selection quality shows through more cleanly there.

**Recommendation**: use the **comics corpus for discovery** — it's the only
one that shows a real, controls-beating causal effect on both evaluation
tasks. ImageNet-grid discovery's strength doesn't replicate under a proper
randomized control on its own home task, a red flag that it may be picking
up something less causally specific (or that MCQ-with-forced-intervention
is too saturated a task to validate any head selection against).

## Why ImageNet-grid discovery underperforms comics discovery — root-caused (2026-08-22 follow-up arc)

Ran a systematic sweep testing candidate explanations for why the ImageNet-
grid-discovered gaze ranking failed the layer-matched causal test on its
own home domain (MCQ/ImageNet-grid), even though it looked strong on VQA/
comics. All tested with the same layer-matched R_CTRL=5 control, same
model (Qwen3-VL-8B-Instruct), evaluated on standard unblurred MCQ:

| Discovery variant | 2x2 gaze/ctrl (beat) | 3x3 gaze/ctrl (beat) | 4x4 gaze/ctrl (beat) |
|---|---|---|---|
| Original (comic-strip prompt reused verbatim, raw gaze score) | 0.44/0.55 (~4/5) | 0.43/0.47 (~3/5) | 0.36/0.45 (~3/5) |
| Fix A: grid-native prompt (no more "comic strip" framing), raw gaze score | 0.31/0.48 (5/5) | 0.25/0.38 (4/5) | 0.24/0.44 (5/5) — WORSE |
| Fix A+B: grid-native prompt + `query_following_score` (rejects position-biased heads) | 0.34/0.39 (3/5) | 0.24/0.34 (3/5) | 0.26/0.35 (3/5) |
| **Blur sigma=3**: grid-native prompt, raw gaze score, each grid cell Gaussian-blurred (radius 3) before the discovery forward pass | 0.35/0.324 (2/5) | 0.22/0.278 (2/5) | 0.24/0.300 (2/5) |
| **Blur sigma=8**: same, radius 8 (stronger blur) | **0.37/0.31 (1/5, floor)** | **0.30/0.27 (1/5, floor)** | 0.23/0.282 (2/5) |

Prompt was confirmed byte-identical between corpora before this arc (both
call `gaze_heads.gaze.panel_query_prompt`, literally saying "comic strip"
even for ImageNet-grid images) — ruling out a hidden prompt-text confound
as the ORIGINAL explanation, then Fix A tested removing that mismatch
directly (made things worse, ruling it out as a fix on its own).

**Root cause, confirmed**: ImageNet-grid cells are trivially distinguishable
by shallow visual features (color/texture/composition), letting a head
score well on raw gaze score merely by tracking which cell LOOKS different
-- not by doing genuine query-driven region binding. Gaussian-blurring each
cell before discovery removes exactly this shortcut, and causal robustness
against layer-matched random controls improves MONOTONICALLY with blur
strength (from ~3-5/5 controls beating gaze down to 1/5, hitting the
R_CTRL=5 permutation floor, matching comics discovery's strength class) at
2x2 and 3x3. 4x4 lags (still 2/5 at sigma=8, gaze roughly = no_cue) --
likely needs stronger blur, more discovery samples, or more R_CTRL draws to
resolve at that harder grid density (control-accuracy std is very high
there, ~0.27-0.30).

Scripts: `geaze-head/01e_discover_gaze_heads_imagenet_gridprompt.py` (fix A
+ A+B, one combined pass), `geaze-head/01f_discover_gaze_heads_imagenet_blur.py`
(blur, `--sigma` flag, blurs each cell via PIL `ImageFilter.GaussianBlur`
before compositing, everything else unchanged from 01e). Causal evals:
`vis-head/experiments/21_...py` (fix A), `22_...py` (fix A+B),
`23_...py` (blur sigma=3), `24_...py` (blur sigma=8) -- all copies of `20_...py`
with only `GAZE_RANKING_PATH` and the output dir name changed; MCQ eval
samples themselves are always the standard unblurred grid, for a fair
comparison across all variants.

**Practical implication**: if ImageNet-grid (or any synthetic tiled-photo
corpus) is ever needed as a discovery corpus instead of comics, blur each
cell substantially (sigma>=8) before discovery to force genuine
query-binding rather than shallow visual-shortcut exploitation. Comics
remains the recommended default corpus regardless (see below) since it
achieves this same robustness without needing an artificial preprocessing
step.

## Layout is the dominant factor, not photo content or blur (2026-08-23 follow-up)

Tested a THIRD ImageNet-based discovery variant: instead of a 2x3 grid, tile
6 random ImageNet class photos into a plain 1-row horizontal strip --
structurally IDENTICAL to comics (reuses `gaze_heads.data`'s own
`_resize_panels`/`_assemble_strip`/`ComicStrip`, `assign_panels_to_tokens`
unchanged) -- with the discovery prompt being the EXACT comics prompt minus
the single word "comic" ("six-panel comic strip" -> "six-panel strip",
otherwise verbatim). Script: `geaze-head/01g_discover_gaze_heads_imagenet_hstrip.py`.

Result -- this is the best ImageNet-based discovery variant found, no blur
needed at all:

| Discovery corpus | VQA/comics | MCQ 2x2 | MCQ 3x3 | MCQ 4x4 |
|---|---|---|---|---|
| Comics (1D strip, real panels) | 68.3-76.7% (ctrl 16.3%, 0/5 beat) | 0.31 (ctrl 0.19, 0/5) | 0.32 (ctrl 0.13, 0/5) | 0.28 (ctrl 0.14, 0/5) |
| ImageNet 2x3 grid (original) | 81.7% (ctrl 23.8%, 0/5 beat) | 0.44 (ctrl 0.55, 3/5) | 0.43 (ctrl 0.47, 3/5) | 0.36 (ctrl 0.45, 3/5) |
| ImageNet 2x3 grid + blur sigma=8 | not tested | 0.37 (ctrl 0.31, 1/5) | 0.30 (ctrl 0.27, 1/5) | 0.23 (ctrl 0.28, 2/5) |
| **ImageNet 1x6 horizontal strip (new, no blur)** | **72.5%** (ctrl 22.5%, 0/5 beat) | **0.34** (ctrl 0.26, 1/5) | **0.28** (ctrl 0.19, 1/5) | **0.26** (ctrl 0.21, 1/5) |

The 1x6 strip hits the R_CTRL=5 permutation floor (only 1/5 controls beat
gaze) at ALL THREE MCQ grid sizes -- something even blur sigma=8 on the 2x3
grid didn't achieve (it stalled at 2/5 for 4x4) -- AND is robust on VQA/
comics (0/5 controls beat gaze), with NO blur preprocessing needed.

**Conclusion**: layout (1D horizontal strip vs 2D tiled grid) is the
dominant factor behind ImageNet-grid discovery's earlier failure -- more so
than photo content (real comic panels vs synthetic ImageNet photos) or the
shallow-visual-shortcut effect blur was designed to fix. The 2D grid's
token-attention topology (or the query's spatial framing across 2 rows)
appears to be what broke discovery, not the syntheticness of the images
themselves. Comics discovery's advantage may be substantially explainable
by its layout alone, independent of its narrative-photo content.

Follow-up result: 2-row x 6-column (12-cell) grid with Gaussian blur
sigma=10 (`--rows 2 --cols 6 --sigma 10` on the same generic
`01f_discover_gaze_heads_imagenet_blur.py`). VQA/comics: 60.8% (ctrl mean
21.2%, 0/5 beat -- still robust there). But MCQ/ImageNet-grid was the WORST
result of the entire sweep -- gaze BELOW chance (0.25) and below no-cue at
every grid size, nearly every random control beats it:

| grid | gaze | ctrl mean | controls beating gaze |
|---|---|---|---|
| 2x2 | 0.17 | 0.406 | 5/5 |
| 3x3 | 0.12 | 0.316 | 4/5 |
| 4x4 | 0.11 | 0.336 | 5/5 |

A clean (no-blur) 2x6-grid discovery run is in progress
(`01e_discover_gaze_heads_imagenet_gridprompt.py --rows 2 --cols 6`,
`gaze_discovery_imagenet_2x6_clean/`) to isolate whether the 2x6+blur10
failure is caused by the blur itself (too strong for a denser 12-cell grid)
or by the wider/denser grid shape independent of blur.

## FINAL SYNTHESIS: discovery-corpus investigation, 8 variants (2026-08-23)

Complete sweep answering "what discovery corpus/setup actually explains
comics' causal robustness advantage over ImageNet-grid discovery", all
evaluated with the same layer-matched R_CTRL=5 control, same model
(Qwen3-VL-8B-Instruct), same two eval tasks (VQA/comics + GPT-4o judge, and
MCQ/ImageNet-grid at 2x2/3x3/4x4):

| Discovery corpus | VQA/comics | MCQ 2x2 | MCQ 3x3 | MCQ 4x4 |
|---|---|---|---|---|
| Comics (1x6, real panels) | 68.3-76.7% (ctrl 16.3%, 0/5 beat) | 0.31 (0.19, 0/5) | 0.32 (0.13, 0/5) | 0.28 (0.14, 0/5) |
| ImageNet 2x3 grid (original, comic-word prompt) | 81.7% (23.8%, 0/5) | 0.44 (0.55, 3/5) | 0.43 (0.47, 3/5) | 0.36 (0.45, 3/5) |
| ImageNet 2x3 grid + blur sigma=3 | not tested | 0.35 (0.324, 2/5) | 0.22 (0.278, 2/5) | 0.24 (0.300, 2/5) |
| ImageNet 2x3 grid + blur sigma=8 | not tested | 0.37 (0.31, 1/5) | 0.30 (0.27, 1/5) | 0.23 (0.282, 2/5) |
| ImageNet 1x6 horizontal strip (no blur, comic-word removed) | 72.5% (22.5%, 0/5) | 0.34 (0.26, 1/5) | 0.28 (0.186, 1/5) | 0.26 (0.206, 1/5) |
| ImageNet 2x6 grid + blur sigma=10 | 60.8% (21.2%, 0/5) | 0.17 (0.406, 5/5) | 0.12 (0.316, 4/5) | 0.11 (0.336, 5/5) -- WORST of the whole sweep |
| ImageNet 2x6 grid, clean (no blur) | not tested | 0.31 (0.386, 2/5) | 0.28 (0.354, 2/5) | 0.25 (0.380, 3/5) |
| **COCO 1x6 horizontal strip (no blur, comic-word removed)** | **76.7%** (13.7%, 0/5) | **0.42** (0.222, 1/5) | **0.41** (0.164, 1/5) | **0.32** (0.164, 1/5) -- **BEST of the whole sweep, beats comics on MCQ** |

**Ranked verdict on what actually explains comics' advantage** (ranked by
how well the full 8-variant evidence set supports each candidate):

1. **Layout (1D horizontal strip vs 2D tiled grid) -- dominant, most
   consistent factor.** Every 1D-strip variant (comics, ImageNet hstrip,
   COCO hstrip) massively outperforms every 2D-grid variant (2x3
   original/blur3/blur8, 2x6 blur10/clean) on MCQ, independent of blur or
   photo content. The single worst result in the whole sweep is a 2D grid
   (2x6+blur10); the three best results are all 1D strips.
2. **Dataset/content quality -- real secondary effect, on top of layout.**
   Among the three 1D-strip variants, COCO's natural, diverse photos
   actually beat comics' own MCQ magnitude (0.32-0.42 vs 0.28-0.32) despite
   tied VQA accuracy (76.7% both) -- natural photo diversity may build even
   more robust region-binding heads than either hand-drawn comic panels or
   synthetic single-class ImageNet crops.
3. **Grid density/width -- small negative effect, independent of blur.**
   Clean 2x6 (12 cells) is modestly worse than clean 2x3 (6 cells) with no
   blur confound present.
4. **Blur/shallow-shortcut removal -- real but conditional and fragile.**
   Helps the 2x3 grid specifically (beats-gaze count drops from 3/5 to 1/5
   as blur strength increases 0->8), but cannot rescue the wrong layout
   (best blurred 2D-grid result still underperforms every 1D-strip variant),
   and over-blurring a denser grid actively backfires catastrophically
   (2x6+sigma10 is the worst result in the entire sweep, worse than doing
   nothing).
5. **Prompt wording alone -- ruled out, actively harmful on its own.**
   Removing just the word "comic" from the prompt (Fix A, 2x3 grid, no
   other change) made results WORSE, not better -- prompt mismatch was
   never the real problem.

**Practical recommendation, superseding the earlier "use comics" advice**:
**COCO 1x6 horizontal-strip discovery is now the strongest known corpus**,
matching comics on VQA and exceeding it on the stricter MCQ/R_CTRL test --
if adopting a new discovery corpus, prefer this over both comics and any
ImageNet-grid variant. If comics remains preferred for other reasons
(matches the original paper's protocol, no extra COCO dependency), it is
still a safe, well-validated second choice; any 2D-grid-based discovery
corpus (ImageNet or otherwise) should be avoided regardless of blur
preprocessing, since layout -- not content or shortcut-removal -- is the
dominant factor.

Scripts (all in `geaze-head/`): `01e_discover_gaze_heads_imagenet_gridprompt.py`
(generic --rows/--cols, gaze+query_follow, grid-native prompt),
`01f_discover_gaze_heads_imagenet_blur.py` (generic --rows/--cols/--sigma,
Gaussian blur per cell), `01g_discover_gaze_heads_imagenet_hstrip.py` (1x6
ImageNet strip, comics' own tiling code reused verbatim),
`01h_discover_gaze_heads_coco_hstrip.py` (1x6 COCO strip, same tiling code,
COCO val2014 sampled randomly since it has no per-class folder structure
like ImageNet). Causal evals: `06_steer_vqa_layer_matched_control.py`
(generic, `--gaze-ranking` swappable) for VQA/comics; `vis-head/experiments/
19-28_*.py` for MCQ/ImageNet-grid (each a copy with only `GAZE_RANKING_PATH`
and the output-dir name changed).

## vis-head's "raw VIR score" vs "composite VIR score" vs geaze-head's "gaze score" -- clarified and numerically verified (2026-08-23)

Asked directly: is vis-head's own VIR score the same measure as geaze-head's
gaze score? Answer: **it depends which vis-head score you mean** -- there
are two, and only one matches.

- **`vis_head.vir.per_sample_head_scores`' `raw_target_mass`, averaged
  across samples ("raw VIR score")** -- confirmed via direct numerical
  test to be EXACTLY the same measure as gaze score, not just similar in
  formula. Computed independently via vis-head's own function (not
  geaze-head's) on the same COCO 1x6 corpus, same seed
  (`experiments/29_discover_vir_score_coco_hstrip.py`, `raw_vir_score.npy`/
  `raw_vir_head_ranking.json`): top-100 head overlap with geaze-head's
  `gaze_head_ranking.json` (same corpus/seed) = **1.00** (fully identical
  set), and top-10 scores match to 4 decimal places exactly. Since the
  selected head set and RNG seed are both identical, the causal-eval result
  is guaranteed identical too -- no need to separately re-run: raw VIR score
  on COCO 1x6 = the already-measured gaze-score MCQ result (2x2 0.42/ctrl
  0.222/1-5-beat, 3x3 0.41/0.164/1-5, 4x4 0.32/0.164/1-5).
- **`vis_head.vir.compute_visual_head_scores`' `visual_head_score`
  ("composite VIR score")** -- a genuinely DIFFERENT, stricter measure: sum
  of four z-scored components (spatial_sensitivity = SNR of control-
  corrected attention, object_localization = concentration ratio,
  spatial_correspondence = argmax hit-rate, instruction_selectivity). This
  is what vis-head's own MCQ pointing-game notebook (`mcq_causal_
  intervention.ipynb`) actually uses for VIR head selection -- NOT the raw
  score. Top-100 overlap with raw VIR score on the same COCO corpus = 0.81
  (related but meaningfully different ranking).
- **Empirically, on COCO 1x6 + MCQ/ImageNet-grid + R_CTRL: composite VIR
  UNDERPERFORMS raw/gaze score** -- 0.37/0.26/0.26 (ctrl 0.364/0.362/0.326,
  2-3/5 controls beat it) vs raw/gaze's 0.42/0.41/0.32 (ctrl
  0.222/0.164/0.164, only 1/5 beat it, at the R_CTRL=5 floor). The
  elaborate multi-criteria composite does not help on this corpus/task --
  the simple diagonal/raw measure is the stronger discovery-time score
  here. This is a new, separate finding from the earlier discovery-corpus
  sweep (which only ever used raw/gaze score) -- worth noting if choosing
  between vis-head's own composite VIR selection and the paper's simpler
  gaze score for future work.

Scripts: `experiments/29_discover_vir_score_coco_hstrip.py` (computes both
raw and composite scores in one discovery pass), `experiments/
30_mcq_layer_matched_virscore_coco_hstrip_qwen3.py` (composite VIR causal
eval), `experiments/31_mcq_layer_matched_rawvir_coco_hstrip_qwen3.py` (raw
VIR causal eval, not run since provably redundant with the gaze-score
result already measured).

## R_CTRL=19 stress test on raw VIR / gaze score, COCO 1x6 -- more precise, less optimistic (2026-08-23)

The earlier R_CTRL=5 result (0/5 or 1/5 controls beating gaze, hitting the
p=0.167 floor) looked like a near-total sweep. Re-ran with R_CTRL=19
(permutation floor 0.05) to check whether that holds up with more draws.

**Adaptive R_CTRL methodology used** (per explicit instruction: "19 is a
MAX, must be adaptive"): a strict zero-overlap-across-draws requirement is
infeasible here (layer 24 has 14/100 top heads out of only 32 total in
that layer, leaving 18 non-selected -- not enough for 2 fully disjoint
14-head draws). Used a soft constraint instead: draw layer-matched control
sets one at a time, ACCEPT a draw only if its total head-overlap with every
already-accepted draw is <=50%, up to a max of 19 accepted, with a 500-
attempt retry budget. In practice all 19 draws satisfied the threshold on
the first 19 attempts (zero rejections) -- the per-layer tightness at layer
24 didn't translate into high overall overlap once averaged across all 15
selected layers. Implemented in `experiments/31_mcq_layer_matched_rawvir_coco_hstrip_qwen3.py`.

Result (COCO 1x6, raw VIR / gaze score, MCQ/ImageNet-grid):

| grid | gaze | ctrl mean+-std (n=19) | controls beating gaze | permutation p |
|---|---|---|---|---|
| 2x2 | 0.42 | 0.295+-0.187 | 4/19 | 0.200 |
| 3x3 | 0.41 | 0.253+-0.189 | 4/19 | 0.200 |
| 4x4 | 0.32 | 0.253+-0.179 | 6/19 | 0.300 |

**This does NOT confirm the R_CTRL=5 result with a tighter p-value -- it
reveals the R_CTRL=5 sample was optimistic.** True beat-rate is ~21%
(2x2/3x3) to ~32% (4x4), not the near-zero rate the 5-draw sample implied.
None of the permutation p-values clear conventional significance (0.05)
even though the R_CTRL=19 floor allows it. What DOES still hold: gaze
clearly beats the control MEAN by a wide margin at every size, and McNemar
tests against most individual control draws remain significant (many
p<0.01). **Conclusion: the causal advantage on MCQ/ImageNet-grid is real
but noisier and less absolute than small-R_CTRL sampling suggested** --
worth keeping in mind before citing any of this session's R_CTRL=5 "0/5 or
1/5 beat gaze" results as strong evidence; they are directionally correct
but their precision was overstated by the small control-sample size. The
VQA/comics-task results in this document were NOT rerun at R_CTRL=19 and
may be subject to the same caveat.

## R_CTRL=19 comics vs COCO -- REVERSES the earlier "COCO is better" conclusion (2026-08-23)

Ran the identical adaptive-R_CTRL=19 stress test (same methodology as
above) on the COMICS-discovered gaze ranking
(`geaze-head/logs/gaze_discovery_raw_snr/gaze_head_ranking.json`) for a
direct, apples-to-apples comparison against the COCO 1x6 result:

| grid | comics gaze | comics ctrl mean+-std | comics beat (p) | COCO gaze | COCO ctrl mean+-std | COCO beat (p) |
|---|---|---|---|---|---|---|
| 2x2 | 0.31 | 0.183+-0.176 | 2/19 (0.10) | 0.42 | 0.295+-0.187 | 4/19 (0.20) |
| 3x3 | 0.32 | 0.133+-0.169 | 2/19 (0.10) | 0.41 | 0.253+-0.189 | 4/19 (0.20) |
| 4x4 | 0.28 | 0.149+-0.162 | 2/19 (0.10) | 0.32 | 0.253+-0.179 | 6/19 (0.30) |

**Comics holds up meaningfully better than COCO under the statistically
honest R_CTRL=19 test** -- roughly half the beat-rate at every grid size
(2/19~10.5% vs 4-6/19~21-32%), and consistently tighter p-values (0.10 vs
0.20-0.30). This REVERSES the earlier R_CTRL=5-based "COCO 1x6 hstrip is
the best discovery corpus" conclusion from the FINAL SYNTHESIS section
above -- that conclusion was based on the R_CTRL=5 sample, which the
subsequent R_CTRL=19 stress test (see the section above this one) showed
was systematically optimistic for BOTH corpora, but more so for COCO.

**Why**: COCO's higher raw gaze accuracy (0.42 vs comics' 0.31 at 2x2) is
misleading in isolation -- COCO's random layer-matched CONTROLS also score
much higher on average (0.295 vs comics' 0.183), meaning almost any head
set discovered on COCO looks decent on this MCQ task, diluting how
"special" COCO's selected heads really are relative to chance. Comics'
controls score much lower on average, so comics' selected heads stand out
more clearly against their own domain's random baseline, even though the
absolute accuracy ceiling is lower than COCO's.

**Revised final recommendation, superseding both the original "use comics"
AND the intermediate "COCO is better" calls**: **comics remains the more
robust discovery corpus** once compared under a properly-powered
(R_CTRL>=19) statistical test, not the smaller R_CTRL=5 sample used
throughout most of this session's discovery-corpus sweep. The broader
"layout matters more than content" finding from the FINAL SYNTHESIS still
stands (COCO and ImageNet 1x6 hstrips both still beat all 2D-grid variants
at R_CTRL=5, and this comparison didn't retest that against R_CTRL=19), but
the specific "COCO > comics" ranking within the 1x6-strip family does NOT
survive the tighter test and should not be relied on. If a definitive
answer between comics/COCO/ImageNet 1x6-hstrip is needed, rerun ALL THREE
at R_CTRL=19 (only comics and COCO have been so far); ImageNet 1x6 hstrip's
R_CTRL=19 numbers are not yet available as of this note.

## New eval task: COCO 2x2 grid MCQ -- both comics and ImageNet-named-object heads FAIL here (2026-08-24)

Built a genuinely new eval task (didn't exist before this session -- prior
MCQ evals only ever used ImageNet-grid data): a 2x2 grid of distinct-
category COCO objects (via `vis_head.coco.select_target_objects`, single-
instance/unambiguous annotations, 15,335 usable targets across all 80
categories), same exact-match MCQ mechanics and adaptive R_CTRL<=19
control as the ImageNet-grid scripts. Script:
`experiments/34_mcq_r19_coco_grid_2x2_qwen3.py` (takes `--gaze-ranking` so
any ranking can be tested).

Also built a NEW discovery variant for this test: ImageNet 1x6 horizontal
strip with a NAMED-OBJECT prompt ("Find the {class_name}.", matching
`vis_head.coco.instruction_for_category`'s convention) instead of the
positional "what is happening in panel N" query used everywhere else this
session -- scored by raw attention mass (= gaze score formula). Script:
`experiments/33_discover_rawmass_imagenet_hstrip_namedobject.py`.

Result -- BOTH discovery approaches essentially fail on this task:

| ranking | no_cue | gaze_top100 | ctrl mean+-std | controls beating gaze | perm p |
|---|---|---|---|---|---|
| Comics (1x6 real panels, positional prompt) | 0.24 | 0.18 | 0.196+-0.107 | 12/19 | 0.60 |
| ImageNet 1x6 (named-object prompt, raw mass) | 0.24 | 0.18 | 0.344+-0.122 | 18/19 | 0.90 |

Gaze accuracy is identical (0.18) for both and BELOW the no-cue baseline
(0.24) in both cases -- neither ranking shows a real causal advantage on
COCO 2x2 grid MCQ. The named-object ImageNet ranking is clearly worse (18/19
controls beat it, near-total reversal) than comics (12/19, roughly a coin
flip). Neither result supports steering working on this specific eval
domain, in contrast to both rankings' much stronger showing on ImageNet-grid
MCQ earlier in this document.

**Interpretation**: COCO 2x2 grid MCQ appears to be a genuinely different,
harder eval domain than ImageNet-grid MCQ for heads discovered on 1D-strip
corpora (comics OR ImageNet), regardless of whether the discovery prompt is
positional or named-object, and regardless of whether the eval-domain
photos are natural (COCO) or single-object (ImageNet). This is a new,
unresolved negative finding, not yet explained by anything in the earlier
layout/content/blur analysis -- worth flagging as an open question rather
than a settled one. Possible explanations not yet tested: COCO images
(natural photos with backgrounds/context, sometimes multiple objects even
if the ANNOTATION is unambiguous) may be visually noisier per-cell than
either comic panels or single-class ImageNet crops, diluting the steering
signal; or heads that route well on a 1-ROW strip topology may specifically
not transfer to a 2-ROW grid topology (an axis not isolated by this test,
since the ONLY eval-domain grid tested here is 2x2, i.e. always 2 rows).

## Follow-up: does the named-object ranking do better on its own ImageNet domain? NO -- rules out domain-mismatch (2026-08-24)

Ran the new ImageNet-1x6-named-object raw-mass ranking on ImageNet 2x2 grid
MCQ (its "closer to home" domain, vs the COCO 2x2 grid it was tested on
above), same adaptive R_CTRL<=19, single grid size for direct comparison.
Script: `experiments/35_mcq_r19_imagenet2x2_rawmass_named_qwen3.py`.

Full 2x2 four-way matrix (all R_CTRL<=19):

| ranking | ImageNet 2x2 grid | COCO 2x2 grid |
|---|---|---|
| Comics | gaze=0.31, ctrl=0.183, 2/19 beat, p=0.10 -- solid | gaze=0.18, ctrl=0.196, 12/19 beat, p=0.60 -- weak |
| ImageNet 1x6 named-object (new) | gaze=0.12, ctrl=0.509, 18/19 beat, p=0.90 -- fails BADLY | gaze=0.18, ctrl=0.344, 18/19 beat, p=0.90 -- fails |

**This rules out domain-mismatch (COCO vs ImageNet) as the explanation for
the named-object ranking's failure.** It does not do better on its own
"home" ImageNet domain -- it does WORSE there (gaze=0.12, actually
significantly BELOW the no-cue baseline of 0.29, p=0.0053 in the wrong
direction) than on COCO. Random layer-matched controls average 0.509
accuracy on this eval, dramatically outperforming the "selected" heads.
This is not a content/domain issue -- the named-object discovery METHOD
itself (positional-query -> named-object-query prompt change, still scored
by raw mass) appears fundamentally counterproductive for this MCQ task,
regardless of where it is evaluated.

**Likely explanation**: a named-object query ("Find the crock pot.") gives
the model a much stronger, more direct localization signal via the TEXT
itself (the object name alone may be enough to solve many MCQ items without
needing visual attention routing at all, especially for common/distinct
ImageNet classes) -- so heads that score highly on raw attention mass under
this prompt style may be capturing something closer to "attends to image
tokens in general when a concrete noun is present" rather than genuine
query-to-region binding, since the positional-query style ("what is
happening in panel N") CANNOT be solved by the query text alone and forces
genuine visual search. This is a plausible but UNTESTED hypothesis for why
named-object prompting produces a qualitatively worse discovery-time signal
than positional-query prompting, on top of and independent from the
established layout (1D-strip vs 2D-grid) and corpus-choice (comics vs
COCO/ImageNet) factors from the sections above.

**Bottom line for this whole matrix**: comics discovery with a POSITIONAL
query remains the only ranking in this entire investigation that shows a
solid, real causal effect anywhere -- ImageNet-2x2 (2/19 beat, p=0.10).
Every other cell of this 2x2 test (comics-on-COCO, named-object-on-
ImageNet, named-object-on-COCO) shows the selected heads performing at or
below the random-control baseline. Named-object-style discovery prompts
should be avoided in favor of positional/ordinal query prompts for future
VIR/gaze-head discovery work, pending a direct test of the hypothesis
above.

## Blur HURTS comics discovery -- opposite of the ImageNet-grid finding (2026-08-24)

Tested whether Gaussian blur (which helped ImageNet 2x3-grid discovery
earlier in this document) also helps comics discovery, on comics' own best
domain (ImageNet 2x2 grid MCQ, adaptive R_CTRL<=19). Prompt and scoring
unchanged (positional "what is happening in panel N", raw attention mass);
only the panel images are blurred before compositing. Scripts:
`experiments/36_discover_rawmass_comics_blur.py` (`--sigma`),
`experiments/37_...blur3...py` / `38_...blur8...py` (causal eval).

| variant | gaze | ctrl mean+-std | controls beating gaze | perm p |
|---|---|---|---|---|
| Unblurred comics (baseline) | 0.31 | 0.183 | 2/19 | 0.10 -- best |
| Blur sigma=3 | 0.40 | 0.386 | ~7/19 | 0.35 -- weaker |
| Blur sigma=8 | 0.39 | 0.404 (now ABOVE gaze) | ~8/19 | 0.35 -- weaker still |

**Blur monotonically HURTS comics' relative causal signal as strength
increases -- the OPPOSITE of the ImageNet 2x3-grid finding**, where blur
removed a shallow visual shortcut and improved robustness. For comics, the
control baseline climbs faster than (and eventually past) the gaze
accuracy as blur increases, until at sigma=8 the "selected" heads are
actually slightly BELOW the random-control mean. Absolute accuracy actually
goes UP with blur (0.31->0.40->0.39) but this is a red herring: it comes
with an even larger increase in the control baseline, diluting rather than
improving the real signal-to-noise separation -- the same "raw accuracy up,
relative advantage down" pattern seen with COCO discovery earlier in this
document.

**Interpretation**: comics photos/panels likely rely on fine-grained visual
detail (character identity, small objects, panel-specific art) that blur
destroys, unlike the ImageNet 2x3 grid where blur removed a genuinely
spurious shortcut (shallow cell-to-cell visual distinctiveness) without
touching the real signal. Blur is not a universally-good preprocessing
step; whether it helps or hurts depends on whether the underlying
discovery corpus actually has an exploitable shallow-visual-shortcut
problem to fix (ImageNet-grid did; comics does not).

**Standing conclusion, reconfirmed**: **unblurred comics discovery with a
positional query and raw-mass scoring remains the single most reliable
ranking found across this entire investigation** -- the only setup that
shows the controls-beating-gaze ratio anywhere near 2/19 (10.5%) on any
eval task tested. Every attempted "improvement" this session (composite
VIR scoring, named-object prompts, blur, denser/wider grids, COCO as
discovery corpus) either matched or underperformed this simple baseline.

## Cross-model sweep: comics VIR does NOT replicate reliably beyond Qwen3-VL-8B (2026-08-24)

Adapted `multistage_vis_head_causality.ipynb`'s Section 1/2 pattern (family-
generic model dispatch via `vis_head.demo_adapters`, the Gemma-4
monkey-patch trick for `find_image_token_range`, logit-based MCQ letter
decoding) to run comics discovery (1x6 uniform-cell grid of raw panels,
positional prompt, raw attention mass -- unchanged from this session's
convention) followed by causal MCQ on ImageNet 2x2 grid (this session's
other standard eval task), across 3 models (avoiding the InternVL env
blocker): Qwen2.5-VL-3B-Instruct, Qwen2.5-VL-7B-Instruct, Gemma-4-E4B-it.
K_FRACTION=0.10 (matches notebook convention), adaptive R_CTRL (draw up to
10, accept only if <=50% overlap with every prior accepted draw -- same
methodology as the R_CTRL=19 stress tests above, just capped at 10).
Script: `experiments/39_multimodel_comics_vir_mcq_imagenet2x2.py`.

| model | baseline | VIR | ctrl mean+-std (n) | beat | perm p |
|---|---|---|---|---|---|
| Qwen2.5-VL-3B | 0.280 | 0.300 | 0.200+-0.080 (2) | 0/2 | 0.333 -- weak positive, very low power |
| Qwen2.5-VL-7B | 0.240 | 0.140 | 0.323+-0.072 (4) | 4/4 | 0.800 -- FAILS, VIR below baseline AND every control |
| Gemma-4-E4B | 0.230 | 0.230 | 0.218+-0.088 (5) | 2/5 | 0.333 -- no effect, VIR ties baseline exactly |

**None of these three models reproduce the strong, robust effect this whole
session's Qwen3-VL-8B-Instruct results were built on** (comics gaze=0.31 vs
ctrl=0.183, 2/19 beat, p=0.10 at R_CTRL=19). Only the 3B model shows even a
weak positive signal, on just 2 accepted control draws. The 7B model
actively fails -- VIR heads perform WORSE than both the no-steering baseline
and every single random control. Gemma-4 shows literally zero effect (VIR
accuracy identical to baseline).

**Caveats**: (1) the adaptive-overlap-threshold control-drawing hit its
200-attempt retry cap well short of the requested max=10 for every model
(2, 4, and 5 accepted respectively) -- these smaller/differently-shaped
models (16, 28, and 8 heads/layer respectively, vs Qwen3-VL-8B's 32) make
low-overlap layer-matched draws harder to find at K_FRACTION=0.10, so every
per-model result here has much weaker statistical power than the R_CTRL=19
single-model tests above; (2) N_DISCOVERY=300 and N_CAUSAL=100 here (vs 500
and 120-300 elsewhere in this document) for tractable multi-model runtime,
a further precision reduction.

**Interpretation**: this is a genuine, important open question rather than
a resolved one -- it's not yet clear whether the strong single-model
Qwen3-VL-8B comics result generalizes to other models/families at all, or
whether it reflects something specific to that checkpoint. A properly-
powered version of this same sweep (full R_CTRL=10-19, N_DISCOVERY=500,
N_CAUSAL>=300) would be needed before drawing a firm conclusion either way.
Do not assume comics-VIR robustness transfers to other model families based
on this session's single-model results alone.

## Per-layer quota selection can rescue a failing discovery method -- but not the way expected (2026-08-25)

Follow-up to the score-vs-depth correlation analysis (named-object's raw
score correlates with layer depth far more weakly than comics/COCO's does,
Spearman rho=0.14 vs 0.40-0.48 -- see below), which predicted that
named-object's top-100 selection scatters across early layers the winning
corpora never touch. Tested whether forcing a PER-LAYER QUOTA selection
(top-N heads from EACH layer's own local ranking, instead of one global
top-K over the flattened score matrix) fixes this, using the SAME already-
computed named-object raw-mass score matrix (no new discovery needed).
Scripts: `experiments/40_mcq_r19_perlayer_all_named_qwen3.py` (quota across
all 36 layers, 3/layer=108 heads), `experiments/41_mcq_r19_perlayer_late_named_qwen3.py`
(quota restricted to L20-34 only, 7/layer=105 heads, matching where comics/
COCO's organic top-100 concentrates). Same ImageNet 2x2 grid MCQ eval,
adaptive R_CTRL<=19.

| Selection method | VIR acc. | ctrl mean+-sd | perm p |
|---|---|---|---|
| Original global top-100 | 0.12 | 0.509 | 0.90 (~18/19 beat) -- fails badly |
| **Per-layer quota, ALL 36 layers** | **0.47** | 0.336+-0.230 | 0.20 (~3/19 beat) -- big improvement |
| Per-layer quota, L20-34 ONLY | 0.11 | 0.329+-0.218 | 0.70 (~13-14/19 beat) -- fails again |

**This overturns the natural hypothesis that restricting to the "right"
depth band (matching comics/COCO's organic concentration) would help
most.** It didn't -- L20-34-only quota performed almost as badly as the
original global top-100. What actually worked was the OPPOSITE of depth
restriction: forcing broad coverage across ALL 36 layers, including the
early/shallow ones. The benefit isn't "avoid early layers" -- it's
something closer to "avoid letting a handful of dominant layers monopolize
the selection," which the naive global top-K does (named-object's score
distribution isn't strongly depth-correlated, so a flat top-K ends up
concentrated wherever noise happens to spike, not evenly) and a full-depth
per-layer quota structurally prevents by construction.

**Practical implication**: for a weak or noisy discovery signal (one whose
raw score doesn't reliably track a "real" depth structure), a per-layer
quota selection can substantially rescue causal performance without any
new discovery data -- purely a re-ranking of the SAME already-computed
scores. Worth trying as a cheap first fix before assuming a discovery
method has failed outright. **Follow-up, tested on comics (2026-08-25): per-layer 10% quota HURTS the
already-working setup, on BOTH models tried -- this overturns the "rescues
weak, neutral-to-mildly-disruptive on strong" framing above.**

| Model | Selection | VIR acc. | ctrl mean | Beat ratio |
|---|---|---|---|---|
| Qwen3-VL-8B | Global top-100 (baseline) | 0.31 | 0.183 | 2/19 -- works well |
| Qwen3-VL-8B | Per-layer 10% quota | 0.48 | 0.401 | ~9/19 -- clearly worse |
| Gemma-4-E4B | Global top-K (cross-model sweep baseline) | 0.230 | 0.218 | 2/5 -- no effect (tied baseline) |
| Gemma-4-E4B | Per-layer 10% quota | 0.140 | 0.345 | 16/19 -- actively worse, now below baseline |

Scripts: `experiments/42_mcq_r19_perlayer10pct_comics_qwen3vl.py`,
`experiments/43_discover_rawmass_comics_gemma4.py` (comics discovery for
Gemma-4, saving the score matrix this time since the earlier cross-model
sweep never persisted it), `experiments/44_mcq_r19_perlayer10pct_comics_gemma4.py`.

**Corrected conclusion**: per-layer quota selection is not a general-
purpose improvement, nor simply "helps weak / neutral-to-hurts strong." It
specifically rescued the ONE case where the underlying discovery score's
depth structure was itself broken (named-object, score-vs-layer-depth
Spearman rho=0.14). Comics has a well-structured, naturally depth-
concentrated score on every model tested (rho=0.40-0.48) -- forcing a
per-layer quota there consistently dilutes a good selection with weaker
heads pulled in from layers the organic top-K would never touch, making
results worse on BOTH the already-working case (Qwen3-VL) and the null
case (Gemma-4, pushed from neutral into active failure). **Diagnostic
takeaway, refined**: check the score-vs-layer-depth correlation (Spearman
rho) BEFORE deciding whether to try a per-layer quota fix -- low rho (like
named-object's 0.14) signals the scoring itself lacks depth structure and
a per-layer quota may help; high rho (like comics' 0.40-0.48) signals the
organic top-K is already exploiting real depth structure and a per-layer
quota will most likely hurt.

## S_high vs S_random vs S_low, k_l=1 per layer -- the strongest result in the whole investigation (2026-08-25)

User-proposed hierarchical selection design: exactly ONE head per layer
(k_l=1 for all 36 layers, K=36), compared across three score bands using
comics discovery (raw mass, positional prompt):

- **S_high** -- the single highest-scoring head in each layer (mean score
  0.213)
- **S_random** -- adaptive layer-matched random controls (R_CTRL<=19,
  <=50% pairwise overlap), automatically inheriting k_l=1 per layer since
  `layer_matched_random_controls` matches whatever histogram S_high has --
  no new control-drawing code needed, this reused the existing mechanism
  exactly
- **S_low** -- the single lowest-scoring head in each layer (mean score
  0.0013, ~160x lower than S_high)

All three (+ no-cue baseline) share the same model (Qwen3-VL-8B-Instruct),
K=36, per-layer distribution, intervention magnitude, and 100 MCQ/
ImageNet-2x2 eval samples -- the only systematic difference between S_high
and S_low is which end of each layer's own score distribution the head
comes from. Script: `experiments/45_mcq_hierarchical_high_random_low.py`.

| Population | Accuracy | vs no-cue |
|---|---|---|
| no_cue | 0.240 | -- |
| **S_high** | **0.670** | p=8.99e-10 |
| S_random (n=19) | 0.263 +- 0.225 (range 0.00-0.66) | -- |
| S_low | 0.310 | p=0.19 (not significant) |

**S_high beats every single one of 19 random draws -- 0/19, hitting the
permutation p-value floor (p=0.05) for R_CTRL=19.** This is the single
strongest, cleanest causal result in the entire investigation.

**The exact ordering S_high > S_random > S_low did NOT hold** (S_low's
0.310 sits slightly above S_random's mean of 0.263) -- but this sharpens
rather than weakens the causal claim. S_low is statistically indistinguishable
from no-cue (p=0.19, chance-level), and S_random has enormous variance
(0.00-0.66) that comfortably contains S_low's value. **The real finding**:
S_high is a uniquely powerful population sitting above every random draw,
while S_low and S_random are statistically the same thing -- both "typical,
non-special" heads. Score doesn't predict a smooth monotonic gradient of
causal importance from bottom to top; the real signal is concentrated
entirely in the top of each layer's score distribution, and everything
below that (both explicitly-bottom-ranked AND randomly-drawn) sits at a
common, unremarkable baseline.

This is the most statistically rigorous single-model result of the whole
session: exact k_l=1 layer-matching (the strictest possible layer control),
R_CTRL=19 with the adaptive overlap-acceptance methodology, and a genuine
score-band contrast rather than just "selected vs random."

**Cross-model check: does k_l=1 generalize to Gemma-4? No.** Ran the
identical design on Gemma-4-E4B-it (comics score matrix from
`experiments/43`, 42 layers x 8 heads, script `experiments/46_mcq_hierarchical_high_random_low_gemma4.py`):

| Model | S_high | S_random | S_low | S_high vs S_low |
|---|---|---|---|---|
| Qwen3-VL-8B | 0.670 | 0.263+-0.225 | 0.310 | p=1.4e-8 -- massively significant |
| Gemma-4-E4B | 0.230 (BELOW no_cue=0.330) | 0.338+-0.179 | 0.180 | p=0.499 -- no signal at all |

S_high beat S_random in only 8/19 draws for Gemma-4 (11/19 random draws
beat S_high, perm p=0.55) -- the complete opposite of Qwen3-VL's 0/19. **This
rules out "the selection algorithm was the problem" as an explanation for
Gemma-4's earlier failures** (global top-K: null; per-layer-10% quota:
actively harmful; k_l=1: still null, S_high statistically indistinguishable
from S_low). Across every selection strategy tried, comics discovery
carries no usable causal signal on Gemma-4 for this eval task -- the
problem is upstream of selection, in the discovery signal itself (or in
how it transfers to this specific model/architecture), not in how heads
are chosen from it.

**Home-turf check: does k_l=1 also work when discovery happens directly on
the eval domain?** Ran the same design with discovery moved from comics to
ImageNet 2x2 grid itself (concept-naming prompt "What shows the {name}?",
this project's own established ImageNet-grid discovery convention -- NOT
the positional panel-query style used for comics/hstrip elsewhere), same
2x2 grid geometry for both discovery and causal eval. Script:
`experiments/47_hierarchical_imagenet_concept_discovery.py`.

| Discovery | S_high | S_random | S_low | S_high vs S_low | Random beating S_high | Ordering S_high>S_random>S_low |
|---|---|---|---|---|---|---|
| Comics (cross-domain transfer) | 0.670 | 0.263+-0.225 | 0.310 | p=1.4e-8 | 0/19 (floor) | No -- S_low nudges above S_random mean |
| ImageNet-grid concept (home turf) | 0.630 | 0.296+-0.186 | 0.270 | p=6.6e-8 | 0/19 (floor) | **Yes** -- clean monotonic ordering |

Home-turf discovery matches comics almost exactly (0.63 vs 0.67 for
S_high, both hitting the R_CTRL=19 permutation floor with a full 0/19
sweep) -- **the k_l=1 algorithm is now validated on two independent
discovery corpora for Qwen3-VL-8B**, not a fluke of one particular
setup. Home-turf discovery additionally gives the textbook-clean version
of the ordering (S_low indistinguishable from no-cue, p=1.0, and sitting
below S_random's mean), while comics' cross-domain transfer -- though
equally strong on the primary S_high-vs-controls comparison -- has a
slightly messier S_low/S_random relationship. Remains Qwen3-VL-8B-specific
(Gemma-4 fails under every discovery corpus and selection strategy tried).

**Qwen3-VL prompt-phrasing sensitivity check**: reran home-turf discovery
with a different prompt style, "Where is the {name}?" (spatial framing)
instead of "What shows the {name}?" (concept-naming framing). Result:
S_high=0.500, S_random=0.312+-0.209, S_low=0.270, S_high vs S_low
p=1.3e-4, 6/19 random draws beat S_high (perm p=0.30) -- still real and
significant, ordering still holds, but MUCH weaker than the concept-naming
prompt's clean 0/19 sweep. Even within a working setup (home-turf
discovery on Qwen3-VL), prompt phrasing meaningfully changes the strength
of the causal signal.

**Gemma-4, final attempt -- CONCLUSIVE negative result (2026-08-25)**:
tried a completely fresh discovery corpus for Gemma-4 for the first time
(ImageNet-grid instead of comics, "Where is the {name}?" prompt), with the
k_l=1 selection strategy (the one method that worked cleanly, twice, for
Qwen3-VL). Script: `experiments/48_hierarchical_imagenet_where_gemma4.py`.

| Gemma-4 attempt | S_high | S_random | S_low | Beat ratio |
|---|---|---|---|---|
| Comics, global top-K | 0.230 | 0.218 | -- | 2/5 |
| Comics, per-layer 10% quota | 0.140 | 0.345 | -- | 16/19 |
| Comics, k_l=1 hierarchical | 0.230 | 0.338 | 0.180 | 11/19 |
| **ImageNet-grid, k_l=1, "Where is" prompt** | **0.240** | 0.336 | 0.170 | **13/19** |

S_high vs S_low: p=0.248 (not significant). Every single configuration
tried for Gemma-4 -- 2 discovery corpora, 2 prompt styles, 3 selection
strategies -- converges on the same null result: S_high ties or falls near
no-cue baseline, roughly half-to-most random layer-matched controls beat
it. **This is a conclusive negative result, not an artifact of any one
choice of corpus, prompt, or selection method.** It points to something
about Gemma-4-E4B-it's architecture or training making this specific
attention-steering approach ineffective for this model, rather than a
fixable methodology gap. No further Gemma-4 troubleshooting is recommended
without a fundamentally different approach (e.g. a different intervention
mechanism entirely, not just a different way of finding/selecting heads
for the same boost_suppress mechanism).

## Recommendation for future evaluation (asked and answered this session)

- **Dataset**: ImageNet-grid MCQ pointing game as the PRIMARY quantitative
  benchmark (deterministic, exact-match, no LLM judge, cheap/fast/local).
  Keep comics/VQA+GPT-judge only as a secondary "matches the paper's
  protocol" qualitative check, not the headline number, given the judge-
  leniency concern above.
- **Metric**: exact-match accuracy vs. a **layer-matched randomized control**
  (`vis_head.steering.layer_matched_random_controls` /
  `assert_layer_histogram_matches` / `permutation_pvalue_floor`), reporting
  accuracy + permutation p-value, NOT vs. a no-cue/location-cue baseline
  alone and NOT vs. geaze-head's percentile-based `sample_non_gaze_heads`
  (doesn't control for head depth).
- Current runs used R_CTRL=5 (p-value floor 0.167 — only directionally
  suggestive on its own). For a publishable/tighter p-value (<0.05), need
  **R_CTRL≥19** draws — not yet run, flagged as the natural next step.

## Key files for continuation

- `geaze-head/01b_discover_gaze_heads_snr.py`,
  `01c_discover_gaze_heads_snr_imagenet.py`,
  `01d_discover_gaze_heads_all_methods.py` — discovery scripts (comics,
  ImageNet-grid, all-5-methods respectively).
- `geaze-head/03_steer_vqa.py` (original, percentile control) vs.
  `geaze-head/06_steer_vqa_layer_matched_control.py` (layer-matched
  control) — VQA/comics causal eval.
- `vis-head/experiments/17_pointing_game_demo_reproduce.py` (Qwen2-VL, VIR
  heads, standalone reproduction of the notebook's demo-figure search) vs.
  `vis-head/experiments/18_mcq_causal_intervention_gazehead_qwen3.py`
  (Qwen3-VL, gaze heads, no-cue/loc-cue baselines — confounded) vs.
  `vis-head/experiments/19_mcq_layer_matched_control_gazehead_qwen3.py`
  (Qwen3-VL, gaze heads, layer-matched R_CTRL — the clean isolated test).
- All discovery/eval outputs under `geaze-head/logs/*` and
  `vis-head/logs/*` (see filenames above — each has an `aggregate_results.json`
  or `summary.json`).
- `vis_head/steering.py` — the layer-matched-control functions live here
  ONLY (not in geaze-head's copy).

## MAJOR CORRECTION (2026-08-27): `constrained_head_selection`, a control-contamination
bug in the "0/19 clean sweep" claim above, and full causal validation across all 5 demo models

The "S_high vs S_random vs S_low, k_l=1 per layer" section above, and its "0/19,
hitting the permutation floor" headline, needs three corrections. Read this
section before citing that 0/19 number for anything.

### 1. `constrained_head_selection`: the general algorithm

The ad hoc k_l=1 selection code from the section above was generalized into
`vis_head/vir.py::constrained_head_selection` — Algorithm 1, "Layer-Constrained
Head Population Selection": split heads into `Q` score-quantile groups, enforce
a per-layer quota `k_per_layer` within each group, draw `R` populations per
group under a `selection_rule` (`"top"` / `"bottom"` / `"systematic_rank"` /
`"random"`), with `group_by="per_layer"` (default) avoiding the score-depth
confound documented earlier in this file (score correlates with layer depth,
ρ≈0.40-0.48, so a *global* quantile split partly just encodes "deep vs
shallow"). It strictly subsumes every ad hoc method used earlier in this file:
`Q=1, k_per_layer=1, selection_rule="top"` = per-layer argmax (old "S_high");
`selection_rule="bottom"` = per-layer argmin (old "S_low", the *strict* form —
NOT the Q=2 "best-of-the-bottom-half" reading an earlier iteration of this
algorithm mistakenly produced); `selection_rule="random"` = the layer-matched
random controls. 9 unit tests pass (Q=1 top/bottom == argmax/argmin, per-layer
grouping avoids starvation on small-n_heads models, upfront validation, etc).

### 2. Control-contamination bug: the 0/19 number was inflated

When porting the ad hoc control-drawing loop into `constrained_head_selection`,
`selection_rule="random"` initially drew from **all** heads in a layer,
including S_high's own heads — measured contamination ~3.8% per control on a
36L×32H Qwen checkpoint, ~13% on a 42L×8H Gemma-4 checkpoint. This biases
controls **upward** (makes the test conservative, not liberal) — it can't
manufacture a false positive, but it weakens genuine effects and specifically
undermines *null* results. Fixed via a new `exclude=` parameter (+
`max_pairwise_overlap=`/`max_attempts=` restoring a diversity guarantee across
the R draws that had also been silently dropped in the port). With
contamination removed, the *same* Qwen3-VL-8B / comics / k_l=1 setup that
produced "0/19, p=0.05" reran at **perm_p=0.15** (S_high=0.650, S_random=0.431±0.197,
beat=3/19) — not below the R=19 floor. A same-seed rerun reproduces this exactly
(confirms the pipeline is deterministic, NOT independent statistical evidence).
A rerun on a *different*, independently-sampled ImageNet eval pool (not just a
different control seed) gave perm_p=0.25 (S_high=0.960, S_low=0.980, beat=5/19)
on the ambiguous task variant tested that day. **The "0/19 clean sweep" headline
above should be read as: real, large ATE over no-cue (see #3), but the
control-specificity claim (S_high beats layer-matched random) was never
independently reproduced below the R=19 significance floor once contamination
was fixed** — it hovers around perm_p=0.10-0.25 across every rerun attempted.

### 3. Eval-task methodology: the ambiguous no-cue baseline is BY DESIGN, not a bug

Mid-session, the low no-cue accuracy (~0.23-0.30, near 4-option chance 0.25)
on the standard `build_mcq_sample` task ("Which of the following is shown in
this image?", options drawn from the OTHER grid cells, no location hint) was
misdiagnosed as a broken/unanswerable question, and the task was rebuilt twice
(location-named "what's in the {position}", then object-named "where is the
{object}") chasing a non-ceiling baseline. **This was the wrong fix.**
`APPENDIX_GRID_AND_PROMPTS.md` §3 documents that this project's own validated
three-condition causal design (used by every prior causal-intervention
notebook: `mcq_causal_intervention.ipynb`, `prompt_phrasing_vis_head_vs_causal.ipynb`,
`head_count_sweep_qwen2vl.ipynb`, `linear_probe_causal_intervention.ipynb`)
deliberately keeps the no-cue baseline ambiguous — no-cue and steered share
the IDENTICAL location-free prompt, so a low no-cue baseline is the *point*
(same logic as activation patching: the model can't solve it unaided, so
resolving it under intervention demonstrates the intervention did the work).
The correct primary causal quantity is **ATE(steered, no-cue) via paired
McNemar**, not raw no-cue accuracy in isolation. Confirmed by reproducing the
project's own documented reference ATE (+0.378 generation-based / +0.395
probe-based, Qwen3-VL-8B-Instruct, top-15 heads) almost exactly: this
session's `constrained_head_selection` S_high got **ATE=+0.380** on the same
model, same task, independently. The task was reverted back to the original
`build_mcq_sample` design; the two "fixed" task variants were abandoned (though
the object-named "where is X" per-sample diagnostic did surface a real,
separate finding worth keeping: with the location NAMED in the prompt,
ablating any 36-head subset — discovered or random — changed 0/10-1/10
predictions while ablating ALL 1152 heads changed 10/10, meaning naming the
location lets the model solve it via ordinary text-to-region grounding that
doesn't require any small head subset — a genuine result about location-cue
robustness, just not a working *replacement* eval task).

### 4. Full causal validation across all 5 demo models (2026-08-27)

Ran comics discovery (500 strips, raw attention mass) → `constrained_head_selection`
(Q=1, k_per_layer=1, top) → causal MCQ eval on the corrected (original,
ambiguous) task → ATE via McNemar + R_CTRL layer-matched-random-control
permutation test, for every model in `demo/backend/precomputed_heads/`:

| model | heads | no_cue | steered | ATE | control | beat/R_CTRL | perm_p | p_mcnemar |
|---|---|---|---|---|---|---|---|---|
| qwen3_vl_instruct | 36 | 0.270 | 0.560 | **+0.290** | 0.345±0.165 | 2/19 | 0.10 | 2.21e-06 |
| qwen3_vl_thinking (final-query discovery) | 36 | 0.300 | 0.167 | −0.133 | 0.304±0.115 | 9/9 | 0.90 | 0.34 |
| qwen3_vl_thinking (**CoT-trace discovery**) | 36 | 0.300 | **0.733** | **+0.433** | 0.256±0.090 | **0/9** | 0.10 | **1.95e-03** |
| gemma4_e4b_it | 42 | 0.230 | 0.060 | **−0.170** | 0.376±0.174 | 19/19 | 0.95 | 8.49e-04 |
| gemma3n_e4b_it | 35 | 0.290 | 0.310 | +0.020 | 0.267±0.130 | 7/19 | 0.35 | 0.86 |
| gemma3n_e2b_it | 30 | 0.300 | 0.350 | +0.050 | 0.267±0.194 | 4/19 | 0.20 | 0.58 |

(n=100/R_CTRL=19 for all models except qwen3_vl_thinking, reduced to n=30/R_CTRL=9
given the ~14s/generation cost at the 400-token budget CoT models need — see
below.) Written into each model's `demo/backend/precomputed_heads/{key}.json` as
`constrained_k1_top_heads` + `constrained_k1_mcq_*` fields (and `cot_trace_k1_*`
for the CoT-trace variant, kept alongside `constrained_k1_*` for qwen3_vl_thinking
so both are directly comparable in the same file).

**Honest verdict: the causal picture is mixed, not a uniform win.** One real
positive (qwen3_vl_instruct, strong ATE, not yet significant vs. random
controls), one real *negative* (gemma4_e4b_it — steering hurts, worse than
every one of 19 controls), two flat nulls (both gemma3n checkpoints), and
qwen3_vl_thinking split entirely on discovery method (null/negative with the
wrong method, strong positive once corrected — see #5). This is architecture-
specific, not a general property of `comics/raw_mass/constrained_k1`.

### 5. CoT-trace discovery fix for reasoning/CoT-tuned models

`APPENDIX_GRID_AND_PROMPTS.md` §4 documents that the standard discovery method
(`collect_last_query_attentions` — attention at the single pre-generation
prompt token) measures attention **before** a reasoning-tuned model has done
any of its actual reasoning about the image, and was already shown (that
section's own validated notebook, `cot_vis_head_discovery_qwen3_thinking.ipynb`,
N=150) to select heads with **no causal effect** for Qwen3-VL-8B-Thinking
(steered 0.240 vs baseline 0.280, p=0.45). The fix,
`vis_head/vir.py::collect_cot_trace_region_attention` (backed by
`vis_head/steering.py::register_attention_trackers`), instead averages
attention to the target region across **every decode step of a full
generation** (150 tokens), area-normalized by the target region's token
share. That notebook's validated result: CoT-trace top-15 heads share **zero
overlap** with final-query top-15, cluster at layers 15-26 (vs 0-10), and
steering them lifts accuracy to 0.713 from 0.240.

This session independently reran CoT-trace discovery (80 comics strips,
max_new_tokens=150) + `constrained_head_selection` on qwen3_vl_thinking and
got a real, though smaller-N, confirmation of the same direction: ATE=+0.433
vs. the final-query method's ATE=−0.133 on the *identical* causal eval setup
(n=30/R_CTRL=9, max_new_tokens=400) — see table in #4. Note: at n=30 this is
noisy relative to the notebook's N=150 (a few flipped answers move accuracy
10+ points), so treat the *direction and rough magnitude* as confirmed, not
the exact numbers.

**Practical note for any future agentic/reasoning-model discovery or causal
eval**: `max_new_tokens` must be bumped from the instant-answer default (6) to
150-400+ for both discovery and eval — 6 tokens silently produces degenerate
all-zero results (every generation ends before emitting an answer letter,
`predicted=None` for every sample) that look like a valid null but aren't.
This exact bug was hit and fixed this session; the demo backend's own
`/api/generate_mcq` already has this guard (`if max_new_tokens==6 and
"thinking" in model_key: bump to 400`) — any new pipeline touching a
CoT/reasoning checkpoint needs the same guard.

## Not yet done (flagged, not started)

- Re-scoring VQA/comics generations with a stricter judge prompt (to
  quantify how much of the 68-83% VQA accuracy is judge leniency vs. real
  signal).
- Independent (not same-seed) replication of the control-specificity test
  (S_high vs. layer-matched random) at R_CTRL>19 to get below the current
  perm_p~0.10-0.25 floor — the ATE-over-no-cue claim is now well replicated,
  the specificity claim is not.
- Score-weighted (not just layer-index) characterization of where CoT-trace
  signal concentrates within the 36 selected heads, to directly compare
  against the validated notebook's "layers 15-26" claim — the layer_distribution
  captured this session (min=0, max=35, mean=17.5) is a construction artifact
  of `k_per_layer=1` (guaranteed to span every layer for any score matrix) and
  is NOT informative; the score matrix itself wasn't saved.

## Full `constrained_head_selection` hyperparameter ablation (2026-08-27)

Two notebooks, `constrained_head_selection_ablation_qwen3vl.ipynb` and
`constrained_head_selection_ablation_gemma4.ipynb`, swept every hyperparameter
`constrained_head_selection` exposes, on comics-discovery raw-mass scores,
evaluated via the project's own validated 3-condition ImageNet 2x2 grid MCQ
design (ATE via McNemar, R_CTRL=19 layer-matched-random-control permutation
test). A third notebook, `constrained_head_selection_remaining_axes_qwen3vl.ipynb`,
covered the axes not fitting the first two (Q, rank-depth, targeted-vs-uniform
allocation). All discovery reuses one saved score matrix per model
(`logs/constrained_ablation_raw_scores.npy` / `..._gemma4_raw_scores.npy`).

### k_per_layer sweep (uniform, every layer gets exactly k heads)

| model | k=1 | k=2 | k=3 | k=5 | k=8 |
|---|---|---|---|---|---|
| **Qwen3-VL-8B-Instruct** | ATE+0.29 (perm_p=0.10) | ATE+0.28 (p=0.30) | **ATE+0.33 (p=0.10, best)** | ATE+0.02 (null) | ATE-0.10 (p=0.05, significant negative) |
| **Gemma-4-E4B-it** | ATE-0.17 (p=0.95, 19/19 beat) | ATE-0.22 (19/19) | ATE-0.22 (only 2/19 ctrl, low power) | ATE-0.23 (only 1/19 ctrl) | ATE-0.23 (19/19 ctrl but ALL forced to 0 heads -- degenerate, control=no_cue exactly) |

Qwen3-VL: strong positive at k=1-3, collapses to null at k=5, flips
significantly negative at k=8 -- a real cliff, not a smooth degradation.
Gemma-4: uniformly negative at every k; k>=5 needs `cap_to_available=True`
on the control draw (8 heads/layer means excluding k>=5 already-selected
heads leaves too few candidates for a full-size layer-matched control --
without the cap this is a hard crash, not silent wrong output).

### Fixed (uniform per-layer quota) vs. soft (flat top-K, layers can get 0) allocation

Same total K's as the k-sweep, but soft-K lets score alone decide how many
heads come from each layer (0 allowed).

**Gemma-4**: no real difference between modes. Soft-K showed a small
non-significant positive blip at K=42 (ATE+0.10) that declines monotonically
to match fixed-K's significant-negative result by K=210/336 (ATE-0.23 both
modes, converging exactly). Allocation strategy doesn't matter because
there's no positive effect in either mode to modulate.

**Qwen3-VL**: allocation strategy is *load-bearing*. At K=36, fixed gives
this whole study's near-best ATE (+0.29-derived point) while soft gives
**ATE=-0.09** (negative) with only 8/36 layers touched (score concentrated
so tightly that flat top-K crams the whole budget into a handful of
layers). Soft never beats fixed at any matched K, and never reaches
perm_p<=0.05 in the positive direction anywhere (best 0.30). Uniform
per-layer spreading isn't a neutral implementation default here -- it's the
specific mechanism responsible for the positive effect existing at all at
low K.

### Remaining axes (Qwen3-VL only, K=108/k=3 baseline unless noted)

- **Q sweep (Q=1,2,3,4)**: DID NOT BIND -- `steered_acc`/`p_mcnemar` were
  byte-identical across all 4 Q values, because k_per_layer=3 picking the
  top-3-of-32 heads/layer stays inside the top score group for any Q up to
  ~10 (32/3≈10.67). This is not "Q doesn't matter", it's "this Q range was
  never large enough to change which heads got picked" -- would need Q>=11
  to test a real effect at this K/k_per_layer.
- **Rank-depth sweep** (`selection_rule="systematic_rank"`, k_per_layer=1,
  walking each layer's best/2nd-best/.../5th-best head): **non-monotonic**,
  not a smooth decay. rank=0 (best/layer): ATE+0.29 (matches the known
  k=1 baseline exactly). rank=1 (2nd-best/layer): ATE+0.28, **perm_p=0.05,
  0/19 controls beat it** -- reaches the R=19 significance floor CLEANER
  than rank=0 did (which only got 2/19 beat, p=0.10). rank=2: ATE+0.24,
  weaker (p=0.25). rank=3 (4th-best/layer): **ATE=-0.15, a sharp cliff,
  significantly WORSE than random (18/19 beat, p=0.90)**. rank=4: ATE+0.14,
  partial recovery. The 4th-best head per layer is doing something actively
  harmful that the 1st/2nd/3rd/5th-best are not -- unexplained, worth a
  follow-up if pursued further.
- **Targeted mid-stack allocation** (K=108 concentrated in layers 10-18,
  the band an earlier session experiment found routing-critical, vs. the
  uniform K=108 baseline spread across all 36 layers): uniform decisively
  wins (ATE+0.33 vs. targeted's ATE+0.07, steered_acc 0.60 vs. 0.34).
  Concentrating budget where routing supposedly "lives" underperforms
  spreading it thin across every layer -- goes against the naive intuition
  that targeting known-important layers should help. (Targeted's own
  perm_p is uninterpretable -- only 1/19 real controls due to the diversity
  constraint being unsatisfiable with such a concentrated 9-layer candidate
  pool -- but the ATE/p_mcnemar gap alone is already decisive without it.)

### Overall verdict: can constrained_head_selection's causal effect be improved via hyperparameters?

**Mostly no, with one interesting near-tie.** Nothing in the full swept
space (k_per_layer 1-8, fixed vs soft, Q 1-4, rank-depth 0-4,
targeted-vs-uniform) produced a larger ATE than the original
`k_per_layer=3, Q=1, group_by="per_layer", selection_rule="top"` baseline
(ATE=+0.33). But `rank=1` (k_per_layer=1, each layer's 2nd-best head
instead of its best) reaches the same significance floor (perm_p=0.05)
with a *cleaner* sweep (0/19 controls beat it, vs. 2/19 for the K=108
baseline) at a smaller ATE (+0.28) and a third of the head budget (36 vs
108). Depending on whether the goal is "largest raw effect" (K=108/k=3
wins) or "cleanest statistical separation from random controls at minimum
budget" (rank=1 wins), either is defensible as "best." The apparent ceiling
on this method's causal effect for Qwen3-VL-8B-Instruct sits around
ATE≈0.28-0.33 on the 2x2 ImageNet-grid MCQ task; nothing tested moved it
higher.

### Grid-size generalization check (2026-08-27)

Question: is the best-known 2x2-grid result specific to that task, or does
it hold on a harder task with more distractor cells? Re-evaluated both
top configs (`k=3`/K=108 and `rank=1`/K=36, `selection_rule="top"`/
`"systematic_rank"` respectively) on 2x2, 3x3, and 4x4 ImageNet grids,
same comics discovery scores, same 3-condition causal design
(`constrained_head_selection_gridsize_qwen3vl.ipynb`):

| grid (n_cells) | k=3/K=108 ATE | p_mcnemar | rank=1/K=36 ATE | p_mcnemar |
|---|---|---|---|---|
| 2x2 (4) | +0.33 | 4.8e-06 | +0.28 | 8.2e-07 |
| 3x3 (9) | +0.29 | 2.0e-05 | **+0.31 (peak)** | 1.8e-07 |
| 4x4 (16) | +0.17 | 6.8e-03 | +0.22 | 3.8e-05 |

**Yes, similar — qualitatively consistent, not 2x2-specific.** Both
configs stay positive and significant (`p_mcnemar` never returns to null)
at every grid size tested; neither reverses sign or collapses on the
harder task. `k=3` weakens substantially with grid size (0.33→0.29→0.17,
roughly halving by 4x4) — a real, monotonic decline. `rank=1` (2nd-best
head per layer, a third of the head budget) does NOT decline the same way:
it actually PEAKS at 3x3 (its strongest result of the three grid sizes,
also its most significant p_mcnemar), then degrades more gently to 4x4,
ending up the stronger of the two configs on the hardest task. So the
*specific* best-known point shifts with grid size (rank=1 overtakes k=3 by
4x4), but the qualitative finding — a real, positive, significant causal
effect from `constrained_head_selection`'s output — generalizes across
task difficulty.

### LLaVA-1.5-7B extension (2026-08-28): architectural incompatibility with the comics corpus

Extended the same methodology to a third, architecturally distinct family
(`llava-hf/llava-1.5-7b-hf`: CLIP-ViT-L/14 vision tower, 32 layers x 32
heads text backbone, fixed 24x24=576-token image patch grid — same head
count as Qwen3-VL-8B but a different layer count and a fundamentally
different image tokenization scheme, `constrained_head_selection_llava15.ipynb`).

**Real, quantified architectural constraint found before running anything**:
LLaVA's `CLIPImageProcessor` resizes the shortest edge to 336px then
center-crops to 336x336. The standard 1x6 horizontal comics strip (six
square panels, aspect ratio 6:1) used for discovery in every other model
this session is scale-invariant under this operation — crop-survival
fraction for an N-panel strip of square panels is always exactly `1/N`,
independent of `target_height`. For N=6, only 1/6 of the strip's width
survives, and because the strip geometry is identical for every comic, the
crop lands in the *exact same place* every time: only panels 3 and 4
(1-indexed; patch-grid columns 0-11 and 12-23 of 24 respectively) are ever
visible. Panels 1, 2, 5, 6 are geometrically cropped away before the model
ever sees them, for every single strip, by construction — confirmed via a
hand-derived `compute_panel_patch_columns()` mapping (exact crop window
`[640,896]` in original comic1 strip pixel coords) rather than assumed.

Per explicit decision, ran the standard 1x6 comics corpus unchanged
(no re-engineering of panel geometry) and treated the resulting 4-of-6
degraded discovery signal as a documented limitation to report, not a bug
to fix. `per_sample_head_scores`/`aggregate_region_attention` were verified
to handle the resulting zero-image-token target regions safely (plain
array indexing into a valid all-zero column — no crash, no NaN).

**Result** (comics discovery, n=500 valid strips; `k_per_layer=3`
matching Qwen3-VL-8B's best-known K=96/108 config; 2x2 ImageNet-grid MCQ,
n=100, R_CTRL=19):

| model | k_per_layer | K heads | no_cue | steered | ATE | control | beat | perm_p | p_mcnemar |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B-Instruct | 3 | 108 | 0.26 | 0.59 | **+0.33** | 0.29±0.09 | 2/19 | 0.10 | ~1e-6 |
| Gemma-4-E4B-it | 3 | ~96 | — | — | **-0.22** | — | 2/19 | low power | — |
| **LLaVA-1.5-7B** | 3 | 96 | 0.22 | 0.12 | **-0.10** | 0.10±0.07 | 7/19 | 0.35 | 0.078 |

LLaVA's result is a **null/mildly-negative, not-significant** finding —
`steered_acc` (0.12) is actually *below* `no_cue_acc` (0.22), and
`p_mcnemar=0.078` does not clear conventional significance. Critically,
`steered_acc` is statistically indistinguishable from the layer-matched
random-control distribution (perm_p=0.35, only 7/19 controls beat it) —
so unlike Qwen3-VL (where steering clearly and significantly beats random
layer-matched heads) or even Gemma-4 (consistently, if harmfully, distinct
from controls), LLaVA's `constrained_head_selection`-chosen heads are not
distinguishable from noise on this task. The most parsimonious
explanation is the panel-visibility limitation above: 4 of 6 discovery
queries (targeting panels 1,2,5,6) contribute zero real target-mass signal
under this corpus/architecture combination, degrading head-selection
quality relative to Qwen3-VL and Gemma-4, both of which see all 6 panels
cleanly. This is reported as an architecture-corpus mismatch finding, not
evidence against the method itself — a discovery corpus compatible with
LLaVA's square-crop preprocessing (e.g. a genuinely square multi-panel
layout, or per-panel single-image queries) would be needed to test the
method fairly on this family.

### LLaVA-NeXT (LLaVA-1.6) Vicuna-7B — visibility fix did NOT rescue the causal effect (2026-08-28)

Followed up directly on the LLaVA-1.5 panel-visibility hypothesis by
swapping in `llava-hf/llava-v1.6-vicuna-7b-hf` (same 32L x 32H Vicuna-7B
text backbone, but `anyres` vision preprocessing: resize-AND-PAD, not
crop, into a model-chosen tile grid from a fixed pinpoint list, then tile
through CLIP separately and reassemble; `constrained_head_selection_llavanext16.ipynb`).
**Comics data itself was left completely unchanged** — same `build_strip`
call, same 1x6 horizontal 1536x256 strip as every other model this
session; only the region-to-token mapping was rederived to match
LLaVA-NeXT's own internal tiling choice for that unchanged image.

For this 6:1-aspect strip, `select_best_resolution` autonomously picks the
`(336,1008)` pinpoint → a 1x3 patch-tile grid; after `unpad_image` removes
only the vertical letterboxing (no real image content, since a 1-row strip
has no height variation to lose), the resulting 72-column patch-token grid
spans the image's FULL, UNCROPPED width — verified against a real forward
pass (`region_ids` length matched actual `input_ids` image-token count
exactly: 1452). Panel-token coverage went from LLaVA-1.5's `{2:432, 3:432,
others:0}` to LLaVA-NeXT's `{0:144, 1:144, 2:432, 3:432, 4:144, 5:144}` —
every panel now gets real signal (the separate 576-token low-res "base"
view still crops to panels 3-4 only, but is now a minority alongside the
fully-visible 876 patch tokens).

**Result: still null, actually slightly worse than LLaVA-1.5, not rescued
by full panel visibility.**

| model | ATE | vs. no_cue (p_mcnemar) | vs. random controls (perm_p) |
|---|---|---|---|
| Qwen3-VL-8B-Instruct | +0.33 | ~1e-6 | 0.10 (2/19 beat) |
| Gemma-4-E4B-it | −0.22 | significant | low power (2/19) |
| LLaVA-1.5-7B (crop, panels 3-4 only) | −0.10 | 0.078 (n.s.) | 0.35 (7/19 beat) |
| **LLaVA-NeXT-Vicuna-7B (anyres, all 6 panels visible)** | **−0.12** | **0.045 (significant, wrong direction)** | **0.30 (6/19 beat)** |

no_cue=0.25, steered=0.13 — steering measurably *hurts* accuracy, now
crossing conventional significance against the no-cue baseline (p=0.045,
whereas LLaVA-1.5 was not significant at p=0.078). Against layer-matched
random controls, still statistically indistinguishable from noise
(perm_p=0.30, 6/19 beat) — essentially unchanged from LLaVA-1.5's 7/19.
**Conclusion: the panel-visibility hypothesis was wrong, or at best
insufficient** — restoring full geometric visibility of all 6 panels did
not rescue (and if anything slightly worsened) the causal effect. This
points to something more fundamental than the crop artifact being
responsible for the Qwen3-VL/Gemma-4-style method not transferring to the
LLaVA family — plausibly the same kind of architecture-specific
incompatibility already established for Gemma-4 (every combination of
corpus/prompt/selection strategy tried for Gemma-4 failed identically; see
above), rather than a fixable discovery-corpus artifact. Not yet root-caused
further (untested candidates: LLaVA's older/simpler vision-language fusion
relative to Qwen3-VL's, the `image_newline` tokens interspersed in the
patch-token stream possibly diluting attention mass, or the raw-mass
`constrained_head_selection` score simply not identifying causally-relevant
heads on this architecture at all, independent of discovery corpus).

### CoT-trace-style discovery on LLaVA-NeXT — also does not rescue it (2026-08-28)

One more lever tried: `collect_cot_trace_region_attention` (area-normalized
target-region attention mass, averaged across every decode step of a full
generation, rather than a single final-prompt-token snapshot — the fix
that rescued `qwen3_vl_thinking` from ATE=-0.13 to +0.43) applied to
LLaVA-NeXT's comics discovery (`max_new_tokens=40`, 300 strips,
`constrained_head_selection_cottrace_llavanext.ipynb`). LLaVA-NeXT is not
a reasoning/CoT-tuned checkpoint, so this was a generalization probe, not
a targeted fix for a known failure mode — but worth testing given every
other lever (crop-vs-anyres visibility, discovery corpus) had already
failed to move the needle.

**Result: still null, statistically unchanged from the final-query
baseline.** no_cue=0.25, steered=0.16, ATE=-0.09 (vs final-query's -0.12),
p_mcnemar=0.124 (n.s., vs final-query's 0.045), control=0.114±0.078, 7/19
controls beat it, perm_p=0.35 (vs final-query's 0.30 — essentially
identical). Averaging attention across the generation trace instead of a
single snapshot did not surface a better set of heads for this model.
Combined with the failed panel-visibility fix, this further supports the
Gemma-4-style "architecture-specific incompatibility" explanation over any
remaining discovery-corpus or discovery-timing artifact.

### Combined comics+ImageNet-grid discovery on LLaVA-NeXT — actively worse, not better (2026-08-28)

Third and final lever tried: combine two independent discovery signals —
comics (cross-domain, positional query) and the 2x2 ImageNet grid itself
(home-turf, `comics_style_ordinal_prompt`, 300 samples, reduced 336px
discovery canvas to avoid an `output_attentions=True` OOM at the full
672px/2928-token canvas) — by z-scoring each score matrix independently
and averaging, on the theory that a head flagged by BOTH an out-of-domain
and an in-domain corpus is a stronger candidate than either alone
(`constrained_head_selection_llavanext_combined.ipynb`).

**Result: markedly WORSE than either single-corpus variant, and now
significantly harmful vs. random controls.** no_cue=0.25, steered=0.05
(below chance), ATE=-0.20 (vs. final-query's -0.12 and cot-trace's -0.09),
p_mcnemar=1.9e-4 (highly significant, wrong direction), control=0.122±0.079,
**16/19 controls beat it** (perm_p=0.80 — the selected heads are now
significantly WORSE than random layer-matched heads, not just
indistinguishable from them). The combined top-96 heads only overlapped
42/96 with comics-only's own top set and 46/96 with grid-only's — i.e.
combining the two signals picked a genuinely different (and substantially
worse) head population, not a refinement of either.

**LLaVA-NeXT verdict, closing out this investigation arc**: three
independent discovery-signal variants were tried (final-query snapshot,
CoT-trace-style generation-averaged, combined comics+grid) on top of an
already-fixed panel-visibility artifact (LLaVA-1.5's crop vs. LLaVA-NeXT's
anyres tiling) — none produced a positive causal effect, and the most
aggressive variant (combining signals) made the result actively worse and
now significantly distinguishable from random controls in the wrong
direction. This is no longer explainable as a fixable discovery-corpus or
discovery-timing artifact; it now matches the shape of Gemma-4's
conclusive negative result (every combination tried fails, sometimes
harmfully) rather than a data problem waiting for the right fix. Treat
`comics/raw_mass/constrained_head_selection` as validated only for the
Qwen3-VL family (plus its CoT-trace variant for the thinking checkpoint)
going into any future work — LLaVA/LLaVA-NeXT and Gemma-4 are both
conclusive negatives for this specific method, for reasons not yet
root-caused.

### CoT-trace-style discovery generalization probe, closing result: Qwen3-VL-8B-Instruct (2026-08-28)

Companion to the two LLaVA-NeXT CoT-trace/combined runs above: does
`collect_cot_trace_region_attention` (attention averaged across every
decode step of a full generation, area-normalized) help even a plain
INSTRUCT checkpoint whose final-query discovery already works well
(comics + k=3: ATE=+0.33, perm_p=0.10, 2/19 controls beat it — the
best-known result all session)? Same comics corpus (300 strips,
`max_new_tokens=40` short "answer briefly" generations), same
`constrained_head_selection`(k_per_layer=3), same causal MCQ protocol.

**Result: still a real, significant positive effect, but weaker and less
clean than the final-query baseline — CoT-trace does not improve on it.**
no_cue=0.27, steered=0.54, ATE=+0.27 (vs. final-query's +0.33),
p_mcnemar=1.1e-4 (significant, same direction), control=0.287±0.202, 4/19
controls beat it (perm_p=0.20, vs. final-query's 0.10/2-of-19 — a weaker,
less clean separation from random controls). So for this model, averaging
attention across the (short) answer-generation trace instead of taking one
prompt-boundary snapshot does not add value; if anything it mildly dilutes
the signal, plausibly because a plain instruct model's short, immediate
answers don't carry the "attention shifts once real reasoning starts"
dynamic that made the CoT-trace fix necessary for the actual thinking
checkpoint. **Final-query discovery remains the best-known config for
Qwen3-VL-8B-Instruct.**

**Closing verdict on the whole CoT-trace generalization probe (both
models tested)**: the CoT-trace mechanism is a targeted fix for models
that visibly delay visual reasoning behind a long CoT trace (validated:
`qwen3_vl_thinking`, ATE -0.13 to +0.43) — it is not a general-purpose
discovery upgrade. Applied to a plain instruct model with short outputs
(Qwen3-VL-8B-Instruct) it is neutral-to-mildly-worse; applied to a model
already failing for other reasons (LLaVA-NeXT) it does not rescue
anything. Use it only when there's independent evidence the target model
defers real visual attention past the prompt boundary, not as a default
"try averaging over the response" upgrade.
