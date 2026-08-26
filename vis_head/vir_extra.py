"""Additional VIR scoring criteria.

Extends the scores in `vir.py` with measures that the existing set does
not cover: query-conditional routing (does the head follow *which* panel is
asked about, not just attend to the right one), query-agnostic baseline
correction, ablation ground truth, ranking-stability diagnostics, and direct
logit attribution.

Shape conventions match the existing module: per-head quantities are
(n_layers, n_heads); region-aggregated attention is (n_layers, n_heads,
n_regions) per sample, or (n_samples, n_layers, n_heads, n_regions) stacked.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1. Query-following score
# ---------------------------------------------------------------------------

def query_following_score(
    region_attn_by_query: np.ndarray,
    query_to_region: Sequence[int] | None = None,
) -> np.ndarray:
    """Diagonal-minus-off-diagonal score over the queried-region x
    attended-region matrix, for a FIXED image.

    The existing discovery score reads only the diagonal of that matrix: for
    each query it asks how much mass landed on the queried panel. That leaves
    a confound the grid was built to expose but the score never uses. A head
    whose attention matrix is column-constant -- always attends panel 3,
    whatever the question -- still scores on the diagonal whenever panel 3 is
    the target, and its diagonal entries are large precisely because the head
    attends there strongly. Subtracting the off-diagonal removes it: a
    column-constant head has equal diagonal and off-diagonal means and scores
    exactly zero.

    Because both terms come from the SAME image, every image-level confound
    cancels within the contrast -- object salience, panel content, absolute
    position bias, and the head's overall appetite for visual tokens. This is
    a strictly stronger control than `control_corrected` in
    `compute_visual_head_scores`, which subtracts other cells within a single
    query and therefore cannot see query-independence at all.

    Parameters
    ----------
    region_attn_by_query : (n_queries, n_layers, n_heads, n_regions)
        Region-aggregated attention for one image, one row per prompt that
        queries a different region. Stack `aggregate_region_attention` outputs
        along axis 0 in query order.
    query_to_region : optional (n_queries,) mapping from query index to the
        region that query refers to. Defaults to the identity, i.e. query k
        asks about region k.

    Returns
    -------
    (n_layers, n_heads) score. Positive means the head's attention tracks the
    query; zero means query-independent; negative means it attends away from
    whatever is asked about.
    """
    attn = np.asarray(region_attn_by_query, dtype=np.float64)
    n_queries, n_layers, n_heads, n_regions = attn.shape
    if query_to_region is None:
        query_to_region = np.arange(min(n_queries, n_regions))
    target = np.asarray(query_to_region, dtype=np.int64)

    q_idx = np.arange(len(target))
    on_target = attn[q_idx, :, :, target]                       # (n_q, L, H)

    total = attn[q_idx].sum(axis=-1)                            # (n_q, L, H)
    off_target_mean = (total - on_target) / max(n_regions - 1, 1)

    return (on_target - off_target_mean).mean(axis=0)


def query_independence(region_attn_by_query: np.ndarray) -> np.ndarray:
    """Fraction of a head's attention-matrix variance explained by a
    query-independent profile, for a fixed image.

    Diagnostic companion to `query_following_score`. Decomposes the
    queried x attended matrix into a query-independent mean profile (the
    column means) plus a query-dependent residual, and returns the share of
    total variance carried by the query-independent part. A value near 1.0
    means the head attends the same way regardless of what was asked -- a
    fixed spatial prior, not routing. Near 0 means the head's attention is
    almost entirely determined by the query.

    Report alongside the following score: a head can have a modest following
    score either because it weakly tracks the query, or because it strongly
    tracks it on top of a large fixed prior. These are different mechanisms
    and this separates them.
    """
    attn = np.asarray(region_attn_by_query, dtype=np.float64)
    grand_mean = attn.mean(axis=0, keepdims=True)               # (1, L, H, R)
    total_var = ((attn - attn.mean(axis=(0, 3), keepdims=True)) ** 2).sum(axis=(0, 3))
    indep_var = ((grand_mean - attn.mean(axis=(0, 3), keepdims=True)) ** 2).sum(axis=(0, 3))
    indep_var = indep_var * attn.shape[0]
    return np.divide(indep_var, total_var, out=np.zeros_like(total_var), where=total_var > 0)


# ---------------------------------------------------------------------------
# 2. Query-agnostic baseline correction
# ---------------------------------------------------------------------------

def query_agnostic_correction(
    region_attn_queried: np.ndarray,
    region_attn_neutral: np.ndarray,
    target_region: int,
) -> np.ndarray:
    """Target-region attention under a region-referring prompt, minus the same
    head's attention to that region under a neutral prompt on the same image.

    A neutral prompt ("describe this image", "what do you see?") references no
    region, so whatever attention a head places on the target under it is the
    head's default spatial prior for that image -- driven by salience,
    centre bias, or object size, none of which is routing. Subtracting it
    leaves only the question-conditional component.

    Costs one extra prefill per image, and unlike `query_following_score` it
    does not require the image to be re-queried once per region, so it is the
    cheaper of the two query-conditional controls. Use the following score
    when the grid gives you all P queries anyway; use this one on
    natural-image data where each image has a single annotated region.

    Both inputs are (n_layers, n_heads, n_regions) from
    `aggregate_region_attention`.
    """
    queried = np.asarray(region_attn_queried, dtype=np.float64)[:, :, target_region]
    neutral = np.asarray(region_attn_neutral, dtype=np.float64)[:, :, target_region]
    return queried - neutral


# ---------------------------------------------------------------------------
# 3. Ablation ground truth
# ---------------------------------------------------------------------------

def ablation_effect(
    model: Any,
    inputs: Any,
    heads: Sequence[tuple[int, int]],
    answer_token_id: int,
    mode: str = "zero",
) -> dict[tuple[int, int], float]:
    """Change in log-probability of `answer_token_id` when each head is
    ablated individually. Positive means ablating the head HURT the answer,
    i.e. the head was contributing.

    This is the ground truth that `collect_attribution_scores` approximates.
    Attribution patching is a first-order estimate and is used because
    exhaustive per-head ablation over ~900 heads is expensive -- but running
    true ablation on the top-K only is cheap, and the correlation between the
    two over those K heads is what licenses the approximation elsewhere.
    Report that correlation; a reviewer will otherwise ask whether the cheap
    proxy tracks the expensive quantity on your models.

    `mode="zero"` writes zeros into the head's slice of the attention output
    before `o_proj`. `mode="mean"` writes the head's own mean over sequence
    positions, which removes position-specific information while preserving
    the head's average contribution to the residual stream -- generally the
    better-behaved ablation, since zeroing moves the residual stream far
    off-distribution.

    Requires `vis_head.modeling.language_model_layers`. One forward pass per
    head plus one baseline pass.
    """
    from vis_head.modeling import language_model_layers

    layers = language_model_layers(model)
    text_config = getattr(model.config, "text_config", None) or model.config
    n_heads = int(getattr(text_config, "num_attention_heads"))

    def _answer_logprob() -> float:
        with torch.no_grad():
            out = model(**inputs, use_cache=False)
        logits = out.logits[0, -1].float()
        return float(torch.log_softmax(logits, dim=-1)[answer_token_id].item())

    baseline = _answer_logprob()

    results: dict[tuple[int, int], float] = {}
    for layer_idx, head_idx in heads:
        layer = layers[layer_idx]
        o_proj = layer.self_attn.o_proj
        head_dim = int(o_proj.in_features // n_heads)
        lo, hi = head_idx * head_dim, (head_idx + 1) * head_dim

        def hook(_module, args, kwargs, lo=lo, hi=hi):
            x = args[0] if args else kwargs.get("input")
            x = x.clone()
            if mode == "mean":
                x[..., lo:hi] = x[..., lo:hi].mean(dim=-2, keepdim=True)
            else:
                x[..., lo:hi] = 0.0
            if args:
                return (x,) + tuple(args[1:]), kwargs
            kwargs["input"] = x
            return args, kwargs

        handle = o_proj.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            results[(layer_idx, head_idx)] = baseline - _answer_logprob()
        finally:
            handle.remove()
    return results


# ---------------------------------------------------------------------------
# 4. Ranking stability
# ---------------------------------------------------------------------------

def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average-rank transform, ties shared. Avoids a scipy dependency."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inverse, ranks)
    return (sums / counts)[inverse]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation between two flattened score matrices."""
    ra, rb = _rankdata(np.asarray(a).ravel()), _rankdata(np.asarray(b).ravel())
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def top_k_overlap(scores_a: np.ndarray, scores_b: np.ndarray, k: int) -> float:
    """Fraction of the top-k heads shared between two score matrices."""
    flat_a = np.asarray(scores_a).ravel()
    flat_b = np.asarray(scores_b).ravel()
    top_a = set(np.argsort(flat_a)[::-1][:k].tolist())
    top_b = set(np.argsort(flat_b)[::-1][:k].tolist())
    return len(top_a & top_b) / max(k, 1)


def split_half_stability(
    per_sample_scores: np.ndarray,
    k: int,
    n_splits: int = 20,
    rng: np.random.RandomState | None = None,
) -> dict[str, float]:
    """Repeatedly split the discovery samples in half, score each half, and
    compare the two rankings. Returns mean and std of Spearman correlation and
    of top-k overlap.

    This is the reference point that makes every other overlap number in the
    paper interpretable. Cross-phrasing overlap of 0.85 sounds high, but the
    question is high relative to what -- and the answer is the overlap two
    halves of the SAME condition achieve, which is bounded well below 1.0 by
    sampling noise. Without this number, a reader cannot tell whether 0.85
    means "framing barely matters" or "the score is simply noisy".

    `per_sample_scores` is (n_samples, n_layers, n_heads); note the existing
    discovery loops accumulate a running sum and discard per-sample values, so
    they must be stacked first (same requirement as `score_variance_stats`).
    """
    rng = rng or np.random.RandomState(0)
    scores = np.asarray(per_sample_scores, dtype=np.float64)
    n = scores.shape[0]

    rhos, overlaps = [], []
    for _ in range(n_splits):
        perm = rng.permutation(n)
        first, second = perm[: n // 2], perm[n // 2:]
        a = scores[first].mean(axis=0)
        b = scores[second].mean(axis=0)
        rhos.append(spearman(a, b))
        overlaps.append(top_k_overlap(a, b, k))
    return {
        "spearman_mean": float(np.mean(rhos)),
        "spearman_std": float(np.std(rhos)),
        "top_k_overlap_mean": float(np.mean(overlaps)),
        "top_k_overlap_std": float(np.std(overlaps)),
    }


def rank_mean_score(per_sample_scores: np.ndarray) -> np.ndarray:
    """Mean rank of each head across discovery samples, sign-flipped so that
    higher is better and the result drops into `rank_heads_by_score`.

    Robust alternative to mean scoring: a head whose average is carried by a
    handful of high-magnitude samples ranks poorly here, because rank is
    bounded per sample. Cheaper conceptually than `snr_score` -- no variance
    estimate -- and insensitive to the heavy right tail that raw attention
    mass tends to have.
    """
    scores = np.asarray(per_sample_scores, dtype=np.float64)
    n_samples, n_layers, n_heads = scores.shape
    ranks = np.stack(
        [_rankdata(scores[i].ravel()).reshape(n_layers, n_heads) for i in range(n_samples)]
    )
    return ranks.mean(axis=0)


# ---------------------------------------------------------------------------
# 5. Attention entropy
# ---------------------------------------------------------------------------

def visual_attention_entropy(
    attn_at_query: np.ndarray,
    img_start: int,
    img_end: int,
    normalized: bool = True,
) -> np.ndarray:
    """Entropy of each head's attention distribution restricted to image
    tokens, renormalized to sum to 1 over that range.

    Two uses. As a diagnostic, low entropy means the head concentrates
    somewhere in the image -- but entropy is target-agnostic and cannot tell
    concentration on the queried object from concentration on a fixed corner,
    so it should never be the primary selection criterion. As a control, it is
    required to justify a fixed additive intervention strength: the same
    logit offset produces different post-softmax shifts depending on where a
    head's distribution sits, so VIR and matched-random head sets must be
    shown to have comparable baseline entropy.

    `normalized=True` divides by log(n_image_tokens), putting the result on
    [0, 1] and making it comparable across models with different visual token
    counts.
    """
    block = np.asarray(attn_at_query, dtype=np.float64)[:, :, img_start:img_end]
    total = block.sum(axis=-1, keepdims=True)
    probs = np.divide(block, total, out=np.zeros_like(block), where=total > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(probs > 0, np.log(probs), 0.0)
    entropy = -(probs * logp).sum(axis=-1)
    if normalized:
        n_tokens = max(img_end - img_start, 2)
        entropy = entropy / np.log(n_tokens)
    return entropy


# ---------------------------------------------------------------------------
# 6. Direct logit attribution
# ---------------------------------------------------------------------------

def direct_logit_attribution(
    model: Any,
    inputs: Any,
    answer_token_id: int,
) -> np.ndarray:
    """Each head's direct contribution to the answer token's logit, obtained by
    projecting the head's output slice through its `o_proj` columns and then
    through the unembedding.

    Complements `collect_attribution_scores` rather than duplicating it.
    Attribution patching is a first-order estimate of the head's TOTAL effect
    including paths through later layers; this is the EXACT contribution along
    the direct path only. Read together they separate heads that write the
    answer directly from heads that act by shaping later computation -- a
    distinction that matters for a routing claim, since a routing head is
    expected to be the second kind.

    The final norm is handled by folding in the scale computed from the full
    final residual stream and treating it as a constant, the standard
    linearization; it is exact for the ratio between heads at a given position
    and approximate in absolute magnitude.

    Returns (n_layers, n_heads) at the final sequence position.
    """
    from vis_head.modeling import language_model_layers

    layers = language_model_layers(model)
    n_layers = len(layers)
    text_config = getattr(model.config, "text_config", None) or model.config
    n_heads = int(getattr(text_config, "num_attention_heads"))

    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module, args, kwargs):
            x = args[0] if args else kwargs.get("input")
            captured[layer_idx] = x.detach()
        return hook

    for i, layer in enumerate(layers):
        handles.append(
            layer.self_attn.o_proj.register_forward_pre_hook(make_hook(i), with_kwargs=True)
        )

    norm_input: dict[str, torch.Tensor] = {}
    norm_module = None
    for attr in ("norm", "final_layernorm", "ln_f"):
        candidate = getattr(getattr(model, "language_model", model), attr, None)
        if candidate is not None:
            norm_module = candidate
            break
    if norm_module is not None:
        def norm_hook(_module, args, kwargs):
            x = args[0] if args else kwargs.get("input")
            norm_input["x"] = x.detach()
        handles.append(norm_module.register_forward_pre_hook(norm_hook, with_kwargs=True))

    try:
        with torch.no_grad():
            model(**inputs, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    unembed = model.get_output_embeddings().weight[answer_token_id].detach().float()

    scale = 1.0
    if "x" in norm_input:
        resid = norm_input["x"][0, -1].float()
        rms = torch.sqrt(resid.pow(2).mean() + 1e-6)
        scale = float(1.0 / rms)

    out = np.zeros((n_layers, n_heads), dtype=np.float64)
    for i, layer in enumerate(layers):
        x = captured.get(i)
        if x is None:
            continue
        w_o = layer.self_attn.o_proj.weight.detach().float()      # (d_model, d_in)
        head_dim = w_o.shape[1] // n_heads
        z = x[0, -1].float()
        for h in range(n_heads):
            lo, hi = h * head_dim, (h + 1) * head_dim
            contrib = w_o[:, lo:hi] @ z[lo:hi]
            out[i, h] = float((contrib * unembed).sum().item() * scale)
    return out
