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

## Not yet done (flagged, not started)

- Re-scoring VQA/comics generations with a stricter judge prompt (to
  quantify how much of the 68-83% VQA accuracy is judge leniency vs. real
  signal).
- R_CTRL≥19 rerun for a sub-0.05 permutation p-value floor.
- Demo (`vis-head/demo/`) precomputed head rankings for Gemma-4-E4B-it,
  Gemma-3n (both sizes), Qwen3-VL-Thinking still use the old weak K=15
  ImageNet-grid-derived ranking — only `qwen3_vl_instruct.json` was
  upgraded to the real comics-based gaze-score K=100 ranking this session.
  Demo servers are currently stopped (killed to free the GPU for this
  reproduction work, not restarted).
