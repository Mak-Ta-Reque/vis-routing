# VisHead Project: Comprehensive Limitations Evaluation

**Date:** 2026-11-30  
**Scope:** Local workspace (`/mnt/abka03/Projects/vis-head`, `draft/`, `icml2027/`, `audit_2026-11-06/`, `rebuttal_runs/`, `reviews/round11/`) and ResearchFlow project `VisHead` (target venue: ICML 2027, abstract `2027-01-14`, full paper `2027-01-22` AoE).  
**Current Draft Evaluated:** `draft/main.pdf` (20 pages, ICML two-column plain-language rewrite of `2026-11-29`, working title *"Finding the Heads That Steer or Block What a Vision-Language Model Sees"*).

---

## 1. Executive Summary & Severity Matrix

The project has made major methodological strides since the original ICLR submission (replacing the leaky matched/mismatched NCS with region-contrast `RKC`, running `R=250` layer-matched controls + held-out confirmation, adding `E0` determinism, `E1` 12-setting strength sweep, `E2`/`E8` steering-edit decomposition, `E9` Gemma ImageNet replication, `E10` dense head-count ablation, and `E11` 7-benchmark grids).

However, **significant scientific, statistical, architectural, and submission-level limitations remain**. The table below summarizes them by severity and actionability.

| # | Category | Limitation | Severity | Currently in Draft Limitations? | Mitigation Type |
|---|---|---|---|---|---|
| L1 | Submission / Policy | ICLR 2027 active submission vs. ICML 2027 dual-submission rule + placeholder `icml2026.sty` | **Critical** | No (admin) | Policy decision (`W12`, `W1`) |
| L2 | Ecological Validity | Synthetic $2\times2$ grids + 4-letter forced-choice readout only; no free-form generation or natural cluttered scenes | **High** | Partial (1 sentence) | Text + scope framing (or small gen check) |
| L3 | Architecture | Hybrid / linear-attention VLMs (e.g., Qwen3.5-9B) excluded; Gemma-4 KV-sharing interaction with hooks unverified | **High** | No | Text (acknowledge explicitly) + hook check |
| L4 | Statistical Power | One-sided rank $p$ only; secondary experiments use small $R$ ($R\le 20$, no Holm); E11 has $R=0$ (no random controls) | **High** | Partial | Text (`W3`) + add controls to E11 if included |
| L5 | Discovery Design | `ordinal+output` omitted from noise-ceiling table; `cm`/`co` corpora overlap heavily (not independent replications) | **Med-High** | Partial (`app:noise-ceiling` only) | 50-min CPU/GPU fix or explicit caveat |
| L6 | Mechanistic Gaps | Single-model concentration (Qwen3-VL-8B only for patching, $W/V$, $k$-sweep, shared heads, E1); unexplained anomalies ($k=50$ dip, `cm-ord-last` steering, Gemma-4 text attention not measured) | **Med-High** | Partial | Acknowledge honestly; optional small checks |
| L7 | Data & Screen Bias | Model-specific leak screening selects only easy/confident items ($P\ge0.9$); severe attrition on reasoning benchmarks in E11 (SpatialRGPT `1/400`, MathVista `19/206`) | **Medium** | Partial (`app:leak-screen` only) | Surface in main Limitations |
| L8 | E11 Tension | On E11 non-ImageNet grids (CountBenchQA, MMStar, Spatial457), `ref-last` heads show nontrivial knockout (`RKC 0.14–0.31`, up to `25%` KO rate), softening the clean "last-token heads do not block" claim | **Medium** | E11 not yet in draft | Qualify claim before adding E11 |
| L9 | Controls & Baselines | No attention-mass-matched control over query rows; no any-layer random control; control-size capping at large $k$ (and `98/100` on `co-ord-qsp`) | **Medium** | Partial ($k\ge 320$ noted) | Clarify exact control scope |
| L10 | Reproducibility / Ops | Cross-hardware per-item variance up to `0.38` RKC (`E0`); `draft/` and `icml2027/` untracked in git; ResearchFlow/Overleaf drift; outdated `tab:protocol` & Figs. 2/7; unverified 2026 papers (`W13`) | **Medium** | Partial (`app:repeat`) | Housekeeping (`W6`, `W8`, `W10`, `W13`, git commit) |

---

## 2. Task, Evaluation & Ecological Validity Limitations

### 2.1 Synthetic $2\times2$ Grids vs. Natural Visual Grounding
- **What is tested:** All main and cross-model causal tests (`tab:grid-main`, `tab:xmodel`, `E8`, `E9`, `E10`, and `E11`) place four distinct images into a $2\times2$ grid with disjoint, clean rectangular token blocks ($7\times7$ tokens per cell on $448\times448$, or $100$ tokens per cell on $640\times640$ in E11).
- **What is missing:** Natural single images with overlapping/occluded objects, multi-scale bounding boxes, background context, and fine-grained spatial relations inside one scene. Steering or blocking an isolated grid quadrant is much cleaner—and structurally closer to the $1\times6$ strip discovery setup—than steering/blocking an arbitrary irregular object mask in a cluttered real photograph.
- **Reviewer risk:** Reviewers may argue the discovery geometry ($1\times6$ strips) and evaluation geometry ($2\times2$ grids) are both artificial multi-image collages, inflating effect sizes compared to single-scene grounding.

### 2.2 Forced-Choice Next-Token Letter Readout Only (No Free-Form Generation)
- **What is tested:** Every causal metric (`RSC` and `RKC`) reads single-forward-pass probabilities over four answer letters (`A/B/C/D`), renormalized to sum to 1 and averaged over 4 letter rotations (`sections/03_method.tex`).
- **What is missing:** Multi-token generative decoding (captioning, open-ended VQA, chain-of-thought reasoning), which is the primary real-world use case of visual steering (e.g., Gaze Heads, hallucination mitigation).
- **Known failure in legacy runs:** Earlier internal reviews (`reviews/round11/REVIEWS_round11.md`) noted that free-generation steering was *"null or harmful on Gemma, InternVL3.5, LLaVA and Qwen2.5-VL"*. Because the current ICML draft drops free generation entirely, it cannot claim that the recommended gentle/suppress-only steering works reliably during autoregressive multi-token generation.

### 2.3 Leak Screen Survivorship Bias & Model-Specific Test Sets
- **Selection onto "easy" items:** The 16-variant leak screen (`appendix/A_grid.tex`, Table `tab:leak-thresholds`) keeps only grids where unedited full-grid $P(\text{correct}) \ge 0.9$ and grayed-target / all-gray $P(\text{correct}) \le 0.4$. Thus all conclusions apply strictly to high-confidence items where the model already succeeds effortlessly.
- **Non-identical test sets across models:** Because screening uses the evaluated model itself, Qwen3-VL-8B (`199/248`), Qwen3-VL-4B (`211/248`), Gemma-4 (`50` held-out from `201`), and Gemma-3n (`50` held-out from `192`) are not evaluated on the exact same grids. Direct cross-model effect-size comparisons (e.g., Gemma-4 RKC `0.37–0.83` vs. Qwen-8B `0.18–0.47`) confound model architecture with item difficulty.
- **Severe attrition on complex benchmarks (`E11`):** In `icml2027/out/E11_screen.csv`, applying the same leak screen to real VLM benchmarks drops most items:
  - `SpatialRGPT`: **1 / 400** clean (completely untestable)
  - `MathVista`: **19 / 206** clean (9.2% pass rate — tiny sample, wide CIs)
  - `Spatial457`: **51 / 400** clean (12.8%)
  - `MMStar`: **84 / 400** clean (21.0%)
  - `VAW`: **93 / 400** clean (23.3%)
  - `CountBenchQA`: **73 / 300** clean (24.3%)
  - Only `ImageNet` (`256/400`) and `CV-Bench` (`190/400`) pass at high rates.
  This shows that the strict leak-free grid paradigm itself struggles to scale to harder reasoning and spatial benchmarks.
- **Unscreened `RSC` & baseline preference:** For `RSC`, all four options are correct, so the leak screen does not apply directly; the model exhibits strong baseline preference for one object per grid (mean top-option probability `0.69`), relying on symmetric contrast cancellation across all four cells (`appendix/A_grid.tex`).

### 2.4 Tension Between Main ImageNet Results and E11 Benchmark Results
- The current draft's headline states cleanly that **last-token head groups barely block the region** ($\le 2.4\%$ on Qwen-8B ImageNet, $\le 0.7\%$ on 4B, $\le 0.09$ on `tab:xmodel`).
- However, in `icml2027/out/E11_summary.csv` (Qwen3-VL-8B, $k=100$ on 7 benchmarks), the referring last-token groups (`cm-ref-last`, `co-ref-last`) show **substantial knockout** on non-ImageNet tasks:
  - `CountBenchQA`: `RKC = 0.31` / `0.27`, knockout rate `25.3%` / `21.0%` (other-cell control `0.56%`).
  - `MMStar`: `RKC = 0.14` / `0.18`, knockout rate `9.0%` / `11.5%`.
  - `Spatial457`: `RKC = 0.14` / `0.19`, knockout rate `9.5%` / `12.0%`.
- **Implication:** While last-token groups still rank last overall, the binary claim *"heads read at the last token do not block"* is **task-dependent** and overstates the separation once you move from ImageNet classification to counting or spatial/multimodal QA.

---

## 3. Discovery Methodology & Experimental Design Limitations

### 3.1 Incomplete Noise Ceiling (`ordinal + output` Omitted)
- In `appendix/B_discovery_overlap.tex` (Table `tab:noise-ceiling`), `cm-ord-out` and `co-ord-out` were never included in `discover_persample.py`, leaving only 10 of 12 settings in the split-half noise ceiling (5 corpus pairs, 4 query-type pairs, 8 reading-place pairs).
- The Nov 6 audit (`audit_2026-11-06/AUDIT_SUMMARY.md`, Finding #8 / Answer #23) estimated from the full score matrices that including `ord-out` would shift the **query-type median overlap from `55` up to `~71`**, while reading-place stays near `49–51`. Thus the main-text claim that query type (`55`) and reading place (`49`) are similar-sized levers is sensitive to this omission.

### 3.2 Narrow Discovery Design Space & Non-Independent Corpora
- **One score family only:** Discovery tests only raw mean attention weight (`Eq. 1`) on $1\times6$ horizontal strips with flat top-$k$ selection. It does not compare against gradient/attribution-based head finding (e.g., `kim2025interpreting`, AtP*), probe-based selection, or layer-wise quota selection.
- **Two discovery corpora are not independent replications:** Comics (`cm`) and COCO (`co`) head groups share `78–91/100` heads (`tab:noise-ceiling`) and are evaluated on the exact same test grids. Treating agreement between `cm-*` and `co-*` settings as independent replication overstates statistical support.
- **Top-20 vs. Top-100 mismatch in Crossover (`Table 2`):** The query $\times$ reading-place crossover (`tab:crossover-main`, `tab:crossover-discovery`) evaluates top-20 overlap on 200 COCO strips **without a top-20 split-half noise ceiling**, whereas the rest of the paper uses top-100 on 600 strips.

---

## 4. Intervention & Mechanistic Limitations

### 4.1 Attention Knockout Only (No Mean / Resample Ablation, No Row-Restricted Main Check)
- **Single knockout mechanism:** `RKC` exclusively uses attention-logit masking (`-1e4` on target-cell image keys). As noted in `sections/06_discussion.tex`, mean ablation and resample ablation are not tested. Because adding `-1e4` redistributes probability mass onto remaining tokens (text + other cells), it can behave differently from replacing a head's output with a mean activation.
- **All-query-rows broadcast:** Both `RSC` and `RKC` hooks broadcast the image-token logit bias across **all query rows** (`(1, H, 1, L)`). The main draft lacks a **position-restricted knockout** (masking image keys only at question-word rows vs. only at the final answer row) to directly test *where* in the sequence the necessary heads read the target cell.

### 4.2 Unexplained Mechanistic Anomalies
Several reproducible empirical anomalies remain unexplained in the current draft:
1. **Non-monotone $k$-sweep dip (`appendix/A_grid.tex`, lines 537–540):** On all 199 items, `RKC` drops sharply at $k=50$ relative to both $k=40$ and $k=62$ across all four question-word sets (e.g., `cm-ref-qsp`: `0.28 -> 0.16 -> 0.26`; `co-ref-qsp`: `0.22 -> 0.14 -> 0.21`). The draft explicitly states *"We do not know the cause of this dip."*
2. **The `cm-ord-last` steering exception:** Unlike the other three last-token settings, `cm-ord-last` reliably steers on Qwen3-VL-8B (`RSC = 0.31` main, `0.29` held-out, $p=0.004$) and Gemma-3n (`0.14`, above all 20) despite near-zero knockout (`RKC <= 0.01`). Meanwhile `co-ord-last` does neither. Why comics ordinal last-token heads steer while COCO ordinal last-token heads do not is not explained.
3. **Anti-steering (negative `RSC`) at $\beta=10^4$:** `cm-ref-last` and `co-ref-last` produce negative `RSC` at $\beta=10^4$ (`-0.04` / `-0.17` in `tab:e1`, `-0.30` / `-0.13` in legacy runs). Verified not to be a bug (`audit_2026-11-06`, Answer #18), but the mechanism is unknown.
4. **Cross-family difference in strong-steering failure (`E2` vs. `E8`):**
   - On Qwen3-VL-8B, $\beta=10^4$ removes prompt attention (`0.000` text mass) and equalizes random and discovered sets (`1/4` beats random).
   - On Gemma-4-E4B (`E8`, `icml2027/out/E8_summary.csv`), $\beta=10^4$ breaks the answer format on `88–100%` of readouts, **yet** both `ref-qsp` sets still beat all 10 random sets (`0/10` random $\ge S$). Thus the pre-registered prediction that $\beta=10^4$ equalizes random sets **failed on Gemma-4**, and Gemma-4's attention to prompt text was never measured (`appendix/A_grid.tex`, line 483).
   - The `bfloat16` rounding explanation (`+1e4 -> 9984`, spacing `64`) remains an untested synthetic-arithmetic hypothesis because task `E3` was skipped.

### 4.3 Activation Patching & $W$/$V$ Decomposition Caveats
- **Single-model, partial coverage:** Patching (`tab:mech-patch`, `N=199, R=30`) and the attention-weight vs. value ($W/V$) split (`N=100, R=20`) were run **only on Qwen3-VL-8B**.
- **Confounded upstream layers & all-image value patching:** As acknowledged in `appendix/A_grid.tex` (lines 629–645), patching values at the target cell alone failed the sanity check because visual tokens outside the target cell had already copied target information in earlier layers; hence values were patched across **all image tokens**, and patched weights/outputs reflect upstream layer changes rather than isolating the head's first read. Furthermore, the $W$ and $V$ contributions are non-additive (`0.86 + 0.29 > 0.99`).

### 4.4 Heavy Single-Model Concentration
All deep mechanistic analyses rest exclusively on **Qwen3-VL-8B-Instruct**:
- Split-half noise ceiling (`tab:noise-ceiling`)
- Query $\times$ reading-place crossover (`tab:crossover-main`)
- Full 12-setting $\beta$-sweep (`E1`) and 4-edit decomposition (`E2`, except `V0`/`V3` on Gemma-4 in `E8`)
- Dense head-count ablation (`E10`, `N=50`)
- Shared vs. setting-specific heads + random fill (`tab:mech-fill`, and only for 3 of 12 sets)
- Generic-damage head groups (`tab:damage-grid`)
- Output patching and $W/V$ decomposition (`tab:mech-patch`)
- Determinism / cross-hardware repeatability (`E0`)

---

## 5. Model & Architectural Coverage Limitations

### 5.1 Only Two Model Families in Causal Grid Tests
- Clean causal grid tests cover only **Qwen3-VL** (8B, 4B) and **Gemma** (Gemma-4-E4B, Gemma-3n-E4B). Major VLM families such as **LLaVA**, **InternVL3.5**, **Qwen2-VL / Qwen2.5-VL**, **Ovis**, and **closed/frontier VLMs** are absent from the main causal grid experiments (only discovery overlap appears in Appendix Fig. 7).
- Notably, in legacy runs (`reviews/round11/REVIEWS_round11.md`, W7), `Qwen2-VL-7B` showed a weakly necessary last-token set, suggesting the sharp Qwen3-VL/Gemma dichotomy may not be universal across all VLM families.

### 5.2 Hybrid Linear-Attention Architectures Excluded (`Qwen3.5-9B`)
- Modern hybrid VLMs like **Qwen3.5-9B** mix Gated-DeltaNet linear-attention layers (`24` layers, `384` heads) with only `8` full softmax-attention layers (`128` heads).
- Attention-logit steering and knockout hooks cannot operate on linear-attention layers (`vis_head/steering.py` is a no-op there), so visual information continues flowing through 75% of the layers unperturbed.
- Moreover, with only `128` hookable heads, flat top-100 leaves just `28` remaining heads, making disjoint size-matched controls impossible (`audit_2026-11-06`, Finding #1). Dropping `Qwen3.5-9B` (`E6` marked not needed) avoids a flawed table, **but leaves an important scope limitation unstated in the draft**: the paper's entire head-finding and attention-bias recipe assumes standard softmax attention layers.

### 5.3 Gemma-4 Sliding-Window & KV-Shared Layers Unchecked
- `Gemma-4-E4B` has `42 x 8 = 336` heads (`35` sliding-window + `7` full-attention layers, with `18` KV-shared layers). The Nov 6 audit (`audit_2026-11-06/AUDIT_SUMMARY.md`, Answer #5) flagged the exact interaction of KV-shared layers with the attention-bias hook as **UNKNOWN**—this has not been audited or documented in the paper.

---

## 6. Statistical & Control Limitations

### 6.1 One-Sided Tests Only & Holm Power Limits
- **One-sided rank $p$-values:** The main table (`R=250`) achieves Holm-adjusted $p < 0.05$ over 12 settings **only under a one-sided test** ($12 \times 1/251 = 0.0478$, sitting right at the $0.05$ boundary). A two-sided Holm test over 12 settings requires $R \ge 480$ (as noted in Limitations); if a reviewer considers the 24-test family (12 RSC + 12 RKC), even one-sided Holm at $R=250$ gives $24/251 = 0.096 > 0.05$.
- **Underpowered $R$ in all secondary experiments:**
  - Qwen3-VL-4B: $R=100$ (floor $p=0.0099$, cannot pass Holm over 12)
  - Gemma-4 / Gemma-3n / `app:xmodel`: $R=20$ (floor $p=0.048$, no Holm)
  - `E1` (12-setting $\beta$-sweep), `E2` (4 edits), `E8` (Gemma-4 V0 vs. V3): $R=10$ (floor $p=0.091$, no Holm)
  - `E10` ($k$-sweep): $N=50$, $R=20$ (merged across two hardware runs)
  - **`E11` (7-benchmark evaluation):** **$R=0$** — zero random controls were run (only bootstrap CIs over items and an "other-cell" knockout control). Without random head-group controls, `E11` violates the paper's own **Recommendation (3)** (*"Compare with many random groups from the same layers"*).

### 6.2 Control Construction & Missing Baseline Comparisons
- **Control size capping:** Disjoint layer-matched random controls cannot always match $|S|$ when a layer holds more than half its heads in $S$:
  - `co-ord-qsp` on Qwen3-VL-8B (`k=100`): layer 21 holds `17/32` heads in $S$, so random controls have **98 heads** instead of 100 (`rebuttal_runs/RESULTS.md`, Finding #3).
  - At $k=320$ and $k=512$ (`appendix/A_grid.tex`, line 536), random sets shrink to `85%` and `70%` of $k$.
- **No attention-mass-matched control over query rows:** Legacy Control B matched image-attention mass only at the last prompt row of a generic prompt and failed to match $S$'s mass (`43–65%` of $S$), so it was removed. The current draft tests one global "top-100 image-attending heads" set (`tab:damage-grid`), which scores low (`RKC = 0.028`), but does not test a region-free baseline ranked by *total image attention at the question-word rows* (recommended as Exp. 4 in `audit_2026-11-06`).
- **No any-layer (depth-unmatched) random control or per-layer profile:** The draft cannot isolate how much of the steering variance at $\beta=10^4$ (or $\beta=3$) is driven by layer depth versus specific head identity.
- **Anti-conservative paired $t$-tests:** Comparisons between reading places (`qsp` vs. `last`) use paired $t$-tests with items as the unit of replication, which treats the discovered head sets as fixed and ignores discovery-sample and head-set variance.

### 6.3 Cross-Hardware Per-Item Nondeterminism (`E0`)
- In `icml2027/out/E0/E0_summary.csv`, repeating the exact same run on the same machine is bit-identical (`max_abs_diff = 0.0`), and aggregate means across different GPUs agree tightly ($\le 0.003$ RSC, $\le 0.002$ RKC).
- However, **single-item letter probabilities differ by up to `0.851`**, and single-item `RKC` shifts by up to **`0.383`** across hardware (`comics_referring_qspan`), demonstrating high per-item numerical sensitivity near softmax saturation boundaries.

---

## 7. Drafting, Literature & Presentation Limitations

### 7.1 Outdated Tables, Figures & Incomplete Audits in `draft/`
- **Main Figure 2 (`fig_strength_sweep.pdf`)** in `sections/05_results.tex` still displays the older `N=80, R=5` pilot sweep rather than the full 12-setting `E1` sweep (`N=100, R=10`) or an `E2` steering-edit comparison figure (`W6` open).
- **Appendix Figure 7 (`fig_head_overlap_all_models.pdf`)** still shows `N/A` for Gemma-4 `ref-qsp`/`ref-out` because it reads the old unified-corpus discovery file instead of `n400_*_gemma4` (`audit_2026-11-06`, Answer #5).
- **Appendix Protocol Table (`tab:protocol` in `appendix/E_method_details.tex`)** is out of date: it omits `E0` (repeatability), `E1` (12-setting sweep), `E2`/`E8` (four steering edits + Gemma-4), `E9` (Gemma-4/Gemma-3n ImageNet), `E10` (dense $k$-sweep), and `app:xmodel` (4 models $\times$ 3 datasets).
- **Caption completeness (`W3` still `doing`):** Several appendix tables (`tab:clean-grid`, `tab:heldout`, `tab:grid-4b`, `tab:e1`, `tab:e2`) do not yet explicitly state *"one-sided"* rank $p$ and the Holm family in every caption.
- **Number audit (`W8`) not yet run** after the Nov 27–29 rewrites and new tables (`tab_e1`, `tab_e2`, `tab_e10`, `tab_xmodel`, updated `tab_grid_main`).
- **Gemma-3n ImageNet (`E9`)** is finished (`icml2027/out/E9_gemma3n_e4b_it.csv`) but not yet reported anywhere in the draft; `draft/README.md` still describes the old ICLR layout and `CERS/NCS`.

### 7.2 Unverified Recent Literature (`W13`)
- Several 2026 visual-head papers flagged in the agent log (`W13`) have not yet been read and verified before citing, including:
  - *"Retrieval Heads Meet Vision"* (`vrh2026`, cited under `arXiv:2608.27417` in `references.bib` vs. another ID in notebooks; Park's baseline random-control setup could not be verified locally).
  - *"Mechanisms of Object Localization in Vision-Language Models"* (`arXiv:2605.19792`).
  - NeurIPS 2026 localization-head work with Random/Bottom controls.

### 7.3 Terminology Trade-Off in the Plain-Language Rewrite
- The Nov 29 rewrite replaced standard mechanistic-interpretability terms with plain-English phrases (*attention source* $\rightarrow$ "reading place", *activation patching* $\rightarrow$ "output swap", *suppress-only* $\rightarrow$ "turn down the other cells", *ceiling* $\rightarrow$ "effect of editing the image").
- **Risk:** While clear for general readers, specialist ICML interpretability reviewers may find phrases like *"reading place"* or *"output swap"* imprecise or non-standard unless paired explicitly with the standard technical terms on first use (currently `sections/05_results.tex` mentions "activation patching" once in parentheses, but never defines "attention source" or "suppress-only" in the main text).

---

## 8. Project Governance, Reproducibility & Submission Risks

1. **Dual-Submission Policy Risk (`W12` — CRITICAL):**
   - The paper is currently under review at **ICLR 2027** (rebuttal completed Nov 2026) and public on arXiv (`2610.13111`). ICML strictly prohibits concurrent submission of papers under active review elsewhere. A firm decision (withdraw from ICLR prior to ICML submission, or wait for the ICLR decision) must be made well before **2027-01-14**, alongside checking the official ICML 2027 CFP, arXiv anonymity rules, and per-author submission caps.
2. **Placeholder LaTeX Template (`W1`):**
   - `draft/main.tex` currently compiles against `icml2026.sty` as a placeholder; must be verified and swapped once the official ICML 2027 style kit and page limit are released.
3. **Untracked Files & Workspace Drift:**
   - `draft/`, `icml2027/`, `rebuttal_runs/`, and `audit_2026-11-06/` are all **untracked in git** (`git status`), creating a serious risk of accidental loss or unrecoverable edits.
   - ResearchFlow and Overleaf are still synced to the pre-Nov-29 ICLR structure, missing `E11`/`E11G`, updated claims, 43 BibTeX references, the `demo/` app, and the Submission Plan tab.
4. **No Anonymized Artifact Release Yet (`W10`):**
   - `sections/08_statements.tex` promises *"We will release the code, the head rankings and the outputs for each example"*, which still requires an anonymized, self-contained release (`W10`) that reproduces `tab:grid-main` without legacy scripts or hardcoded paths.

---

## 9. Prioritized Recommendations

### A. Must-Do Before ICML Submission (No/Minimal GPU)
1. **Resolve ICLR vs. ICML dual-submission (`W12`)** and confirm official ICML 2027 CFP/template (`W1`).
2. **Expand the paper's `Limitations` paragraph (`sections/06_discussion.tex`)** to honestly cover:
   - Synthetic $2\times2$ grids and forced-choice letter readouts (no free-form generation);
   - Model-specific leak screening (high-confidence items only, non-identical grids per model);
   - Softmax-attention assumption (excluding hybrid linear-attention models like Qwen3.5-9B; Gemma-4 KV-sharing unchecked);
   - Single-model scope of patching, $k$-sweep, $W/V$, and full $\beta$-sweep;
   - Unexplained $k=50$ dip and `cm-ord-last` exception;
   - One-sided rank $p$ and small $R$ on secondary experiments.
3. **Fix stale draft artifacts (`W3`, `W6`, `W8`, `W13`):**
   - Update `tab:protocol` to cover E0, E1, E2, E8, E9, E10, and `app:xmodel`.
   - Regenerate Fig. 2 from `E1` (`N=100, R=10`) + add an `E2` figure, and fix Fig. 7 Gemma-4 bars.
   - Standardize one-sided $p$ + Holm family wording in every table caption (`W3`), pair plain terms with standard MI terms on first mention, verify 2026 references (`W13`), and run the final number audit (`W8`).
4. **Protect work in Git & sync ResearchFlow:** Commit `draft/` and `icml2027/` (or branch them cleanly) and sync ResearchFlow claims, tasks, references, and logs.

### B. High-Value Optional Experiments (If GPU Budget Allows)
1. **Add `R=20` random controls to `E11` (and `E11G`)** before putting E11 into the paper—otherwise E11 contradicts Recommendation (3). Also frame the non-zero `ref-last` knockout on CountBenchQA/MMStar honestly as task-dependent rather than claiming universal zero knockout.
2. **Compute `ordinal + output` per-sample discovery (~50 min total)** to complete `tab:noise-ceiling` (all 12 settings) and remove the Finding #8 critique.
3. **Quick Gemma-4 attention-mass & KV-sharing hook check (`~15 min`)** to verify whether Gemma-4 also drops prompt attention at $\beta=10^4$ and how hooks interact with its 18 KV-shared layers.
4. **Region-free query-row image-attention baseline (`~30 min`)** (top-100 heads by total image attention at question-word rows) to cleanly close the "image-heavy heads" alternative hypothesis.
