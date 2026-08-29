"""Attention-mask steering hooks and decode-time attention tracking.

Steering works by registering a forward pre-hook on selected LM self-attention
modules that adds a per-head additive bias to the `attention_mask` kwarg
before softmax: +bias on the target region's image tokens and/or -bias on
everything else, depending on the intervention mode (see common.py). Only the
chosen heads are touched; all other heads in the same layer see the original
mask.

Tracking works by registering forward hooks that record each decode step's
post-softmax attention row, which is later aggregated into per-panel
trajectories (optionally weighted by per-token value norms, following
Kobayashi et al. 2020).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from vis_head.common import DEFAULT_INTERVENTION, DEFAULT_SWAP_BIAS, INTERVENTION_MODES
from vis_head.regions import region_attention_sums


def _lm_layers(model):
    from vis_head.modeling import language_model_layers
    return language_model_layers(model)


@dataclass
class DecodeStepCounter:
    step: int = 0


def group_heads_by_layer(head_specs: Sequence[tuple[int, int]]) -> dict[int, list[int]]:
    grouped: dict[int, list[int]] = {}
    for layer_idx, head_idx in head_specs:
        grouped.setdefault(int(layer_idx), []).append(int(head_idx))
    return grouped


def layer_matched_random_controls(
    selected_heads: Sequence[tuple[int, int]],
    n_layers: int,
    n_heads: int,
    n_controls: int,
    rng: np.random.RandomState,
    cap_to_available: bool = False,
) -> list[list[tuple[int, int]]]:
    """Draw `n_controls` control head sets that each match `selected_heads`'
    per-layer histogram exactly (same count of heads sampled from each layer,
    uniformly among that layer's OTHER heads) -- a uniformly-random set over
    all (layer, head) pairs differs systematically in depth from a real VIR
    selection (which is rarely uniform across layers), and depth alone
    modulates how strongly an attention perturbation propagates to the
    output. Comparing against a uniformly-random baseline confounds "the
    selected heads are causally special" with "the selected heads happen to
    sit deeper" -- layer-matching removes that confound.

    An exact per-layer match is only feasible when a layer has at least as
    many non-selected heads as it has selected heads (i.e. selected count <=
    n_heads/2 in that layer). At high K_FRACTION on models with few heads
    per layer, VIR selection can concentrate more than half of a layer's
    heads there, making an exact match mathematically impossible. By
    default (`cap_to_available=False`) this raises -- the caller must treat
    it as a hard stop, not silently drop the checkpoint's control. Passing
    `cap_to_available=True` instead caps that layer's draw (both for VIR's
    own comparison and every control draw) at the number of available
    non-selected heads, so the run stays feasible for every checkpoint; the
    returned `capped_layers` dict records exactly which layers were capped
    and by how much, for honest reporting -- this is a per-layer relaxation
    of the match, not silently pretending it's still exact.

    Controls are disjoint from `selected_heads` (a head can appear in more
    than one control draw, but never in the same set as its VIR counterpart
    at the same layer being double-counted). Draw all `n_controls` sets once
    up front; the caller applies each identically across all evaluation
    samples, never resampling per sample.
    """
    layer_histogram: dict[int, int] = {}
    for layer_idx, _ in selected_heads:
        layer_histogram[int(layer_idx)] = layer_histogram.get(int(layer_idx), 0) + 1

    selected_set = set((int(l), int(h)) for l, h in selected_heads)

    target_count: dict[int, int] = {}
    capped_layers: dict[int, tuple[int, int]] = {}
    for layer_idx, count in layer_histogram.items():
        n_candidates = n_heads - count
        if count > n_candidates:
            if not cap_to_available:
                raise ValueError(
                    f"Layer {layer_idx} has only {n_candidates} non-selected heads "
                    f"but {count} are needed to match the VIR histogram."
                )
            capped_layers[layer_idx] = (count, n_candidates)
            target_count[layer_idx] = n_candidates
        else:
            target_count[layer_idx] = count

    controls = []
    for _ in range(n_controls):
        draw = []
        for layer_idx, count in target_count.items():
            candidates = [h for h in range(n_heads) if (layer_idx, h) not in selected_set]
            chosen = rng.choice(len(candidates), size=count, replace=False)
            draw.extend((layer_idx, candidates[i]) for i in chosen)
        controls.append(draw)

    if cap_to_available:
        return controls, capped_layers
    return controls


def assert_layer_histogram_matches(
    selected_heads: Sequence[tuple[int, int]],
    control_heads: Sequence[tuple[int, int]],
    capped_layers: dict[int, tuple[int, int]] | None = None,
) -> None:
    """Hard assertion (not a soft check) that a control draw's per-layer
    histogram exactly equals the VIR selection's -- per the brief, a failed
    match must halt the run, not be silently tolerated.

    Pass `capped_layers` (as returned by `layer_matched_random_controls(...,
    cap_to_available=True)`) when some layers' exact match was infeasible and
    deliberately capped -- for those specific layers only, the expected
    count becomes the capped (available) count instead of the raw VIR count;
    every other layer must still match exactly."""
    def _histogram(heads):
        hist: dict[int, int] = {}
        for l, _ in heads:
            hist[int(l)] = hist.get(int(l), 0) + 1
        return hist

    sel_hist = _histogram(selected_heads)
    ctrl_hist = _histogram(control_heads)
    expected_hist = dict(sel_hist)
    if capped_layers:
        for layer_idx, (_, n_candidates) in capped_layers.items():
            expected_hist[layer_idx] = n_candidates
    # A layer capped to 0 available heads contributes no (layer, head) pairs
    # to the draw at all, so it's absent from ctrl_hist rather than present
    # with value 0 -- drop zero-value entries before comparing so that
    # "absent" and "explicitly zero" compare equal.
    expected_hist = {l: c for l, c in expected_hist.items() if c > 0}
    ctrl_hist = {l: c for l, c in ctrl_hist.items() if c > 0}
    assert ctrl_hist == expected_hist, (
        f"Layer-matched control histogram mismatch: expected={expected_hist} control={ctrl_hist}"
    )


def permutation_pvalue_floor(n_controls: int) -> float:
    """The minimum reportable p-value for a permutation test with
    `n_controls` draws is 1/(n_controls+1) -- a p-value below this floor must
    never be quoted (there is no statistical resolution finer than that)."""
    return 1.0 / (n_controls + 1)


def intervention_positions(
    mode: str,
    target_positions: Sequence[int],
    other_image_positions: Sequence[int],
    img_start: int,
    img_end: int,
    prompt_length: int,
) -> tuple[list[int], list[int], bool]:
    """Compute (suppress_positions, boost_positions, pad_with_suppress) for a mode.

    Modes:
        - "boost_suppress": +bias on target image tokens, -bias on non-target
          image tokens. Text attention untouched. (paper recipe)
        - "suppress_image": -bias on non-target image tokens only.
        - "suppress_all": -bias on non-target image tokens AND non-image
          prompt text. Decoded tokens still natural.
        - "max_suppress_all": same as "suppress_all" plus -bias on every
          decoded token too (grows with kv length).
        - "ablate_target": -bias on the TARGET's own image tokens, nothing
          else touched. The inverse of "boost_suppress": instead of steering
          attention toward the answer, it severs the selected heads' access
          to the region that contains it. This is the mode to use when the
          no-intervention baseline is near ceiling -- boosting toward an
          answer the model already gets right has no headroom to reveal an
          effect, whereas ablation does (a head set that genuinely routes
          the target region should degrade accuracy more than a
          layer-matched random set).
    """
    target = list(target_positions)
    other = list(other_image_positions)
    if mode == "boost_suppress":
        return other, target, False
    if mode == "ablate_target":
        return target, [], False
    if mode == "suppress_image":
        return other, [], False
    if mode in ("suppress_all", "max_suppress_all"):
        non_image_prompt = list(range(0, img_start)) + list(range(img_end, prompt_length))
        pad_with_suppress = mode == "max_suppress_all"
        return other + non_image_prompt, [], pad_with_suppress
    raise ValueError(
        f"Unknown intervention mode: {mode!r}. Valid modes: {INTERVENTION_MODES}"
    )


def make_static_attention_mask_hook(
    head_indices: Sequence[int],
    suppress_positions: Sequence[int],
    boost_positions: Sequence[int],
    n_query_heads: int,
    device: str,
    swap_bias: float = DEFAULT_SWAP_BIAS,
    decode_only: bool = True,
    pad_with_suppress: bool = False,
):
    """Hook that biases attention toward a fixed target for the whole generation."""
    all_positions = list(suppress_positions) + list(boost_positions)
    if not all_positions or not head_indices:
        def hook(_module, args, kwargs):
            return
        return hook

    base_len = max(all_positions) + 1
    base_bias = torch.zeros((1, n_query_heads, 1, base_len), dtype=torch.float32, device=device)
    h_idx = list(head_indices)
    if suppress_positions:
        s_idx = torch.tensor(list(suppress_positions), dtype=torch.long, device=device)
        for h in h_idx:
            base_bias[0, h, 0, s_idx] = -float(swap_bias)
    if boost_positions:
        b_idx = torch.tensor(list(boost_positions), dtype=torch.long, device=device)
        for h in h_idx:
            base_bias[0, h, 0, b_idx] = float(swap_bias)

    # Caches: dtype conversions of the base bias, and suppression tails for
    # positions past base_len (so we don't reallocate every decode step).
    dtype_cache: dict[torch.dtype, torch.Tensor] = {}
    tail_cache: dict[tuple[int, torch.dtype], torch.Tensor] = {}
    head_tensor = (
        torch.tensor(h_idx, dtype=torch.long, device=device)
        if pad_with_suppress and h_idx
        else None
    )

    def hook(_module, args, kwargs):
        mask = kwargs.get("attention_mask")
        if mask is None:
            return
        if decode_only and mask.shape[-2] > 1:
            return

        if mask.dtype not in dtype_cache:
            dtype_cache[mask.dtype] = base_bias.to(mask.dtype)
        bias = dtype_cache[mask.dtype]

        kv_len = int(mask.shape[-1])
        if kv_len <= base_len:
            padded = bias[:, :, :, :kv_len]
        else:
            pad_len = kv_len - base_len
            if head_tensor is not None:
                tail_key = (pad_len, mask.dtype)
                if tail_key not in tail_cache:
                    tail = torch.zeros(
                        (1, n_query_heads, 1, pad_len),
                        dtype=mask.dtype,
                        device=device,
                    )
                    tail.index_fill_(1, head_tensor, -float(swap_bias))
                    tail_cache[tail_key] = tail
                padded = torch.cat([bias, tail_cache[tail_key]], dim=-1)
            else:
                padded = torch.nn.functional.pad(bias, (0, pad_len))

        new_kwargs = dict(kwargs)
        new_kwargs["attention_mask"] = mask + padded
        return args, new_kwargs

    return hook


def make_dynamic_attention_mask_hook(
    head_indices: Sequence[int],
    region_positions: dict[int, list[int]],
    schedule: Sequence[tuple[int, int]],
    step_counter: DecodeStepCounter,
    n_query_heads: int,
    device: str,
    swap_bias: float = DEFAULT_SWAP_BIAS,
    decode_only: bool = True,
    intervention: str = DEFAULT_INTERVENTION,
    img_start: int = 0,
    img_end: int = 0,
    prompt_length: int = 0,
):
    """Hook that re-targets the bias mid-generation following `schedule`,
    a sequence of (start_decode_step, target_region) pairs. The shared
    `step_counter` is advanced by a decode-counter hook (see
    register_decode_counter)."""
    if not head_indices:
        def hook(_module, args, kwargs):
            return
        return hook

    h_idx = list(head_indices)
    region_indices = sorted(region_positions.keys())

    # Non-image prompt positions are the same regardless of target region.
    if intervention in ("suppress_all", "max_suppress_all"):
        non_image_prompt_positions = (
            list(range(0, img_start)) + list(range(img_end, prompt_length))
        )
    else:
        non_image_prompt_positions = []
    pad_with_suppress = intervention == "max_suppress_all"

    # base_len must cover every position any target could touch.
    all_touched: list[int] = list(non_image_prompt_positions)
    for positions in region_positions.values():
        all_touched.extend(positions)
    if not all_touched:
        def hook(_module, args, kwargs):
            return
        return hook
    base_len = max(all_touched) + 1

    # Build one bias tensor per target region.
    per_target_bias: dict[int, torch.Tensor] = {}
    for target_region in region_indices:
        target_positions = region_positions[target_region]
        other_image_positions: list[int] = []
        for region_idx in region_indices:
            if region_idx != target_region:
                other_image_positions.extend(region_positions[region_idx])

        suppress_positions, boost_positions, _ = intervention_positions(
            mode=intervention,
            target_positions=target_positions,
            other_image_positions=other_image_positions,
            img_start=img_start,
            img_end=img_end,
            prompt_length=prompt_length,
        )

        bias = torch.zeros((1, n_query_heads, 1, base_len), dtype=torch.float32, device=device)
        if suppress_positions:
            s_idx = torch.tensor(list(suppress_positions), dtype=torch.long, device=device)
            for h in h_idx:
                bias[0, h, 0, s_idx] = -float(swap_bias)
        if boost_positions:
            b_idx = torch.tensor(list(boost_positions), dtype=torch.long, device=device)
            for h in h_idx:
                bias[0, h, 0, b_idx] = float(swap_bias)
        per_target_bias[target_region] = bias

    dtype_cache: dict[tuple[int, torch.dtype], torch.Tensor] = {}
    tail_cache: dict[tuple[int, torch.dtype], torch.Tensor] = {}
    head_tensor = (
        torch.tensor(h_idx, dtype=torch.long, device=device)
        if pad_with_suppress
        else None
    )

    def current_target(step: int) -> int:
        target_region = int(schedule[0][1])
        for start_step, region_idx in schedule:
            if step >= int(start_step):
                target_region = int(region_idx)
            else:
                break
        return target_region

    def hook(_module, args, kwargs):
        mask = kwargs.get("attention_mask")
        if mask is None:
            return
        if decode_only and mask.shape[-2] > 1:
            return

        target_region = current_target(step_counter.step)
        key = (target_region, mask.dtype)
        if key not in dtype_cache:
            dtype_cache[key] = per_target_bias[target_region].to(mask.dtype)
        bias = dtype_cache[key]

        kv_len = int(mask.shape[-1])
        if kv_len <= base_len:
            padded = bias[:, :, :, :kv_len]
        else:
            pad_len = kv_len - base_len
            if head_tensor is not None:
                tail_key = (pad_len, mask.dtype)
                if tail_key not in tail_cache:
                    tail = torch.zeros(
                        (1, n_query_heads, 1, pad_len),
                        dtype=mask.dtype,
                        device=device,
                    )
                    tail.index_fill_(1, head_tensor, -float(swap_bias))
                    tail_cache[tail_key] = tail
                padded = torch.cat([bias, tail_cache[tail_key]], dim=-1)
            else:
                padded = torch.nn.functional.pad(bias, (0, pad_len))

        new_kwargs = dict(kwargs)
        new_kwargs["attention_mask"] = mask + padded
        return args, new_kwargs

    return hook


def make_decode_step_counter_hook(step_counter: DecodeStepCounter):
    def hook(_module, _inputs, output):
        attn_weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
        if attn_weights is not None and attn_weights.shape[2] == 1:
            step_counter.step += 1
        return output

    return hook


def register_attention_trackers(model, layers: Sequence[int], records: list[tuple[int, np.ndarray]]):
    """Record each decode step's attention row (n_heads, kv_len) per layer."""
    handles = []
    for layer_idx in layers:
        def make_hook(current_layer: int):
            def hook(_module, _inputs, output):
                attn_weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
                if attn_weights is not None and attn_weights.shape[2] == 1:
                    records.append(
                        (
                            current_layer,
                            attn_weights[0, :, 0, :].detach().float().cpu().numpy(),
                        )
                    )
                return output

            return hook

        handle = _lm_layers(model)[int(layer_idx)].self_attn.register_forward_hook(
            make_hook(int(layer_idx))
        )
        handles.append(handle)
    return handles


def register_prefill_value_norm_trackers(
    model,
    layers: Sequence[int],
    img_start: int,
    img_end: int,
    storage: dict[int, np.ndarray],
):
    """Capture per-head value-vector norms of the image tokens at prefill,
    used to value-weight raw attention (Kobayashi et al. 2020). GQA value
    heads are repeated to match the query-head count."""
    handles = []
    for layer_idx in layers:
        def make_hook(current_layer: int):
            def hook(module, args, kwargs):
                hidden_states = kwargs.get("hidden_states")
                if hidden_states is None:
                    if len(args) == 0:
                        return
                    hidden_states = args[0]
                if hidden_states.shape[1] <= 1:
                    return
                v_proj = getattr(module, "v_proj", None)
                if v_proj is None:
                    # Some architectures (e.g. Gemma-3n) share KV projections
                    # across layers to save memory -- those layers have no
                    # v_proj of their own. Leave this layer's storage unset;
                    # the caller treats a missing entry as "unweighted" (falls
                    # back to raw attention for that layer only).
                    return

                value_states = v_proj(hidden_states)
                bsz, seq_len, packed_dim = value_states.shape
                # NOTE: getattr's default argument is evaluated eagerly, not
                # lazily -- `getattr(module, "head_dim", getattr(module.config,
                # "head_dim", 0))` used to always evaluate the config fallback
                # even when module.head_dim already existed. Some
                # architectures (e.g. Gemma-4, whose head_dim is a per-layer
                # config field) raise on that global config access, crashing
                # every layer instead of only the ones actually missing
                # module.head_dim. Look up module.head_dim first and only
                # touch module.config.head_dim (inside a try/except) if that
                # fails.
                head_dim = getattr(module, "head_dim", None)
                if head_dim is None:
                    cfg = getattr(module, "config", None)
                    try:
                        head_dim = getattr(cfg, "head_dim", None) if cfg is not None else None
                    except Exception:
                        head_dim = None
                head_dim = int(head_dim or 0)
                if head_dim <= 0:
                    raise ValueError("Could not infer head_dim for value-weighted attention.")

                num_query_heads = getattr(module, "num_heads", None)
                if num_query_heads is None:
                    num_query_heads = getattr(getattr(module, "config", None), "num_attention_heads", None)
                if num_query_heads is None and hasattr(module, "q_proj"):
                    num_query_heads = int(module.q_proj.out_features // head_dim)
                if num_query_heads is None:
                    raise ValueError("Could not infer query head count for value-weighted attention.")
                num_query_heads = int(num_query_heads)

                num_key_value_heads = getattr(module, "num_key_value_heads", None)
                if num_key_value_heads is None:
                    num_key_value_heads = getattr(getattr(module, "config", None), "num_key_value_heads", None)
                if num_key_value_heads is None:
                    num_key_value_heads = int(packed_dim // head_dim)
                num_key_value_heads = int(num_key_value_heads)

                value_states = value_states.view(bsz, seq_len, num_key_value_heads, head_dim)
                value_states = value_states.permute(0, 2, 1, 3)
                value_norms = torch.linalg.vector_norm(value_states[0], dim=-1)

                if value_norms.shape[0] != num_query_heads:
                    groups = max(1, num_query_heads // max(1, value_norms.shape[0]))
                    value_norms = value_norms.repeat_interleave(groups, dim=0)
                    value_norms = value_norms[:num_query_heads]

                storage[current_layer] = (
                    value_norms[:, img_start:img_end].detach().float().cpu().numpy()
                )
                return

            return hook

        handle = _lm_layers(model)[int(layer_idx)].self_attn.register_forward_pre_hook(
            make_hook(int(layer_idx)),
            with_kwargs=True,
        )
        handles.append(handle)
    return handles


def register_mask_hooks(model, hook_by_layer: dict[int, object]):
    handles = []
    for layer_idx, hook_fn in hook_by_layer.items():
        handle = _lm_layers(model)[int(layer_idx)].self_attn.register_forward_pre_hook(
            hook_fn,
            with_kwargs=True,
        )
        handles.append(handle)
    return handles


def register_decode_counter(model, layer_idx: int, step_counter: DecodeStepCounter):
    return _lm_layers(model)[int(layer_idx)].self_attn.register_forward_hook(
        make_decode_step_counter_hook(step_counter)
    )


def remove_handles(handles: Sequence[object]) -> None:
    for handle in handles:
        handle.remove()


def compute_region_trajectory(
    records: Sequence[tuple[int, np.ndarray]],
    heads_by_layer: dict[int, list[int]],
    img_start: int,
    img_end: int,
    region_ids: np.ndarray,
    n_regions: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate tracked raw attention into (normalized, raw) per-step
    per-region trajectories of shape (n_steps, n_regions)."""
    if not heads_by_layer:
        return np.zeros((0, n_regions)), np.zeros((0, n_regions))

    layers = sorted(heads_by_layer.keys())
    n_layers = len(layers)
    n_steps = len(records) // n_layers
    traj_raw = np.zeros((n_steps, n_regions), dtype=np.float64)
    traj_norm = np.zeros((n_steps, n_regions), dtype=np.float64)
    usable = min(max(0, int(img_end - img_start)), int(region_ids.shape[0]))
    region_ids = region_ids[:usable]

    for step_idx in range(n_steps):
        region_scores = np.zeros((n_regions,), dtype=np.float64)
        for offset, layer_idx in enumerate(layers):
            record_idx = step_idx * n_layers + offset
            if record_idx >= len(records):
                break
            stored_layer, attn_values = records[record_idx]
            if int(stored_layer) != int(layer_idx):
                continue
            for head_idx in heads_by_layer[layer_idx]:
                if int(head_idx) >= attn_values.shape[0]:
                    continue
                image_attention = attn_values[int(head_idx), img_start : img_start + usable]
                region_scores += region_attention_sums(image_attention, region_ids, n_regions)

        traj_raw[step_idx] = region_scores
        denom = float(region_scores.sum())
        if denom > 0:
            traj_norm[step_idx] = region_scores / denom

    return traj_norm, traj_raw


def aggregate_step_token_attention_to_regions(
    step_token_attention: np.ndarray,
    region_ids: np.ndarray,
    n_regions: int,
) -> tuple[np.ndarray, np.ndarray]:
    if step_token_attention.size == 0:
        return np.zeros((0, n_regions), dtype=np.float64), np.zeros((0, n_regions), dtype=np.float64)

    usable = min(step_token_attention.shape[1], int(region_ids.shape[0]))
    region_ids = region_ids[:usable]
    step_token_attention = step_token_attention[:, :usable]

    n_steps = step_token_attention.shape[0]
    traj_raw = np.zeros((n_steps, n_regions), dtype=np.float64)
    traj_norm = np.zeros((n_steps, n_regions), dtype=np.float64)

    for step_idx in range(n_steps):
        region_scores = region_attention_sums(step_token_attention[step_idx], region_ids, n_regions)
        traj_raw[step_idx] = region_scores
        denom = float(region_scores.sum())
        if denom > 0:
            traj_norm[step_idx] = region_scores / denom

    return traj_norm, traj_raw


def compute_mean_token_attention(
    records: Sequence[tuple[int, np.ndarray]],
    heads_by_layer: dict[int, list[int]],
    img_start: int,
    img_end: int,
) -> np.ndarray:
    """Mean raw attention per image token over all tracked heads and steps."""
    n_image_tokens = max(0, int(img_end - img_start))
    token_sum = np.zeros((n_image_tokens,), dtype=np.float64)
    count = 0

    for layer_idx, attn_values in records:
        if int(layer_idx) not in heads_by_layer:
            continue
        for head_idx in heads_by_layer[int(layer_idx)]:
            if int(head_idx) >= attn_values.shape[0]:
                continue
            token_sum += attn_values[int(head_idx), img_start:img_end]
            count += 1

    if count == 0:
        return token_sum
    return token_sum / float(count)


def compute_step_value_weighted_token_attention(
    records: Sequence[tuple[int, np.ndarray]],
    heads_by_layer: dict[int, list[int]],
    img_start: int,
    img_end: int,
    value_norms_by_layer: dict[int, np.ndarray],
) -> np.ndarray:
    """Per-step per-image-token attention, weighting each token's attention
    by its prefill value norm. Shape (n_steps, n_image_tokens)."""
    if not heads_by_layer:
        return np.zeros((0, max(0, int(img_end - img_start))), dtype=np.float64)

    layers = sorted(heads_by_layer.keys())
    n_layers = len(layers)
    n_steps = len(records) // n_layers
    n_image_tokens = max(0, int(img_end - img_start))
    step_attn = np.zeros((n_steps, n_image_tokens), dtype=np.float64)
    step_counts = np.zeros((n_steps,), dtype=np.float64)

    for step_idx in range(n_steps):
        for offset, layer_idx in enumerate(layers):
            record_idx = step_idx * n_layers + offset
            if record_idx >= len(records):
                break
            stored_layer, attn_values = records[record_idx]
            if int(stored_layer) != int(layer_idx):
                continue
            if int(layer_idx) not in value_norms_by_layer:
                continue
            layer_value_norms = value_norms_by_layer[int(layer_idx)]
            for head_idx in heads_by_layer[layer_idx]:
                if int(head_idx) >= attn_values.shape[0]:
                    continue
                if int(head_idx) >= layer_value_norms.shape[0]:
                    continue
                token_slice = attn_values[int(head_idx), img_start:img_end]
                value_slice = layer_value_norms[int(head_idx)]
                usable = min(token_slice.shape[0], n_image_tokens, value_slice.shape[0])
                step_attn[step_idx, :usable] += token_slice[:usable] * value_slice[:usable]
                step_counts[step_idx] += 1.0

    for step_idx in range(n_steps):
        if step_counts[step_idx] > 0:
            step_attn[step_idx] /= float(step_counts[step_idx])

    return step_attn


def wait_for_gpu_memory(
    required_gb: float,
    device: int = 0,
    timeout_s: float = 600.0,
    poll_interval_s: float = 15.0,
    verbose: bool = True,
) -> None:
    """Block until at least `required_gb` GiB is free on `device`, polling
    every `poll_interval_s` seconds. This project's GPU has repeatedly ended
    up with a large chunk of memory held by an unrelated process (e.g. the
    demo backend keeping a model loaded via `/api/load`) -- rather than let
    a long discovery/eval run crash deep into `from_pretrained` with a
    confusing OOM, check up front and wait (with visible progress) for
    enough memory to free up, or raise a clear, actionable error after
    `timeout_s`.

    Raises `RuntimeError` (not a bare CUDA OOM) if memory is still
    insufficient after the timeout, naming the offending processes via
    `nvidia-smi` so they can be identified and stopped.
    """
    import subprocess
    import time

    import torch

    if not torch.cuda.is_available():
        return

    deadline = time.monotonic() + timeout_s
    last_free_gb = None
    while True:
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
        free_gb = free_bytes / (1024 ** 3)
        last_free_gb = free_gb
        if free_gb >= required_gb:
            if verbose:
                print(f"GPU {device}: {free_gb:.1f} GiB free (need {required_gb:.1f} GiB) -- proceeding.")
            return
        if time.monotonic() >= deadline:
            break
        if verbose:
            print(f"GPU {device}: only {free_gb:.1f} GiB free, need {required_gb:.1f} GiB -- "
                  f"waiting ({poll_interval_s:.0f}s poll, {deadline - time.monotonic():.0f}s left)...")
        time.sleep(poll_interval_s)

    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except Exception:
        smi = "(nvidia-smi query failed)"
    raise RuntimeError(
        f"GPU {device} still only has {last_free_gb:.1f} GiB free after waiting {timeout_s:.0f}s "
        f"(need {required_gb:.1f} GiB). Processes currently holding GPU memory:\n{smi}\n"
        "Free up memory (e.g. stop another notebook/the demo backend) and retry."
    )


def release_model_gpu_memory(*objects, verbose: bool = True) -> None:
    """Drop references to `objects` (typically a loaded model, and anything
    holding tensors on GPU) and force CUDA to release the memory back to the
    driver. Call at the end of a notebook run so a long session doesn't
    leave the GPU pinned for whoever runs next."""
    import gc

    import torch

    if not torch.cuda.is_available():
        return
    before_free, total = torch.cuda.mem_get_info()
    del objects
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after_free, _ = torch.cuda.mem_get_info()
    if verbose:
        print(f"GPU memory freed: {(after_free - before_free) / (1024 ** 3):+.2f} GiB "
              f"({after_free / (1024 ** 3):.1f} / {total / (1024 ** 3):.1f} GiB free now).")
