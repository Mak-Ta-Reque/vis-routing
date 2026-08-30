"""Multi-model-family dispatch for the general-purpose head-finding notebook.

Wraps this project's existing per-family loading/adapter code (mostly
`vis_head.modeling`, `vis_head.regions`, and this session's LLaVA/LLaVA-NeXT
region-mapping work) behind one small registry and a handful of
family-dispatching functions, so a notebook can select a model by a short
key string instead of hand-wiring per-family branches.

Region-based tasks (comics panel discovery, ImageNet-grid MCQ) are fully
supported for "qwen", "llava", and "llava_next". "gemma4"/"gemma3n" are
registered (so `MODEL_REGISTRY` lists them and `load_model` works) but their
region-assignment functions intentionally raise `NotImplementedError` --
building a verified panel/grid token-to-region mapping for their vision
pooling scheme is future work, not something to guess at silently.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "qwen3_vl_instruct": {"model_id": "Qwen/Qwen3-VL-8B-Instruct", "family": "qwen"},
    "qwen3_vl_thinking": {"model_id": "Qwen/Qwen3-VL-8B-Thinking", "family": "qwen"},
    "gemma4_e4b_it": {"model_id": "google/gemma-4-E4B-it", "family": "gemma4"},
    "gemma3n_e4b_it": {"model_id": "google/gemma-3n-E4B-it", "family": "gemma3n"},
    "gemma3n_e2b_it": {"model_id": "google/gemma-3n-E2B-it", "family": "gemma3n"},
    "llava_1_5_7b": {"model_id": "llava-hf/llava-1.5-7b-hf", "family": "llava"},
    "llava_next_vicuna_7b": {"model_id": "llava-hf/llava-v1.6-vicuna-7b-hf", "family": "llava_next"},
    "qwen3_5_9b": {"model_id": "Qwen/Qwen3.5-9B", "family": "qwen3_5"},
}

_UNSUPPORTED_REGION_FAMILIES = {"gemma4", "gemma3n"}

LLAVA_IMAGE_TOKEN_ID = 32000
LLAVA_VISION_TILE_SIZE = 336
LLAVA_GRID_SIDE = 24  # 336 / 14


def _qwen_spatial_merge(model) -> int:
    from vis_head.modeling import model_dims
    _n_layers, _n_heads, spatial_merge = model_dims(model)
    return spatial_merge


def full_attention_layer_indices(model) -> list[int]:
    """Qwen3.5 ('qwen3_5' family) is a hybrid linear-attention / full-attention
    text backbone (same family as Qwen3-Next -- most layers are a
    Gated-DeltaNet-style linear/recurrent mixer with no softmax attention
    weights at all; only a minority of layers, marked "full_attention" in
    `config.text_config.layer_types`, have conventional multi-head softmax
    attention). This project's discovery (`collect_last_query_attentions`,
    `register_attention_trackers`) and steering (`register_mask_hooks`,
    which reads `.self_attn`) machinery only has something to act on for
    those full-attention layers -- linear-attention layers have a
    `.linear_attn` submodule instead, no `.self_attn`, and no attention
    matrix to extract or bias.

    Returns the REAL model layer indices (e.g. [3, 7, 11, ..., 31] for
    Qwen3.5-9B's 32-layer/8-full-attention-layer stack), in order. For
    Qwen3.5, `model_dims`'s `n_layers` is set to `len(this list)` (the
    LOGICAL layer count used by `constrained_head_selection` etc.) -- heads
    selected as (logical_layer, head) must be translated back to real model
    layer indices via this list before registering any hook."""
    layer_types = model.config.text_config.layer_types
    return [i for i, t in enumerate(layer_types) if t == "full_attention"]


def remap_heads_to_real_layers(family: str, model, heads: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Translate (logical_layer, head) pairs -- as produced by
    `constrained_head_selection` etc., where "layer" indexes only the
    layers this family's discovery/steering machinery can see -- into REAL
    model layer indices, for passing to `group_heads_by_layer` immediately
    before `register_mask_hooks`/`register_attention_trackers`. Identity
    for every family except 'qwen3_5', where logical layer i means real
    layer `full_attention_layer_indices(model)[i]`."""
    if family != "qwen3_5":
        return list(heads)
    real_idx = full_attention_layer_indices(model)
    return [(real_idx[l], h) for (l, h) in heads]


def resolve(model_key: str) -> dict[str, str]:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_key {model_key!r}; choose one of {sorted(MODEL_REGISTRY)}.")
    return MODEL_REGISTRY[model_key]


def load_model(model_key: str, device: str = "cuda:0"):
    """Returns (model, processor, family, n_layers, n_heads)."""
    entry = resolve(model_key)
    model_id, family = entry["model_id"], entry["family"]

    if family == "qwen":
        from vis_head.modeling import load_model_and_processor, model_dims
        model, processor = load_model_and_processor(model_id=model_id, device=device)
        n_layers, n_heads, _ = model_dims(model)
        return model, processor, family, n_layers, n_heads

    if family in ("gemma4", "gemma3n"):
        from vis_head.demo_adapters import load_model as _demo_load, model_dims as _demo_dims
        model, processor = _demo_load(model_id, device=device)
        n_layers, n_heads = _demo_dims(family, model)
        return model, processor, family, n_layers, n_heads

    if family == "llava":
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        processor = AutoProcessor.from_pretrained(model_id)
        model = LlavaForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="eager"
        ).to(device)
        model.eval()
        n_layers = model.config.text_config.num_hidden_layers
        n_heads = model.config.text_config.num_attention_heads
        return model, processor, family, n_layers, n_heads

    if family == "llava_next":
        from transformers import AutoProcessor, LlavaNextForConditionalGeneration
        processor = AutoProcessor.from_pretrained(model_id)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="eager"
        ).to(device)
        model.eval()
        n_layers = model.config.text_config.num_hidden_layers
        n_heads = model.config.text_config.num_attention_heads
        return model, processor, family, n_layers, n_heads

    if family == "qwen3_5":
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        processor = AutoProcessor.from_pretrained(model_id)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="eager"
        ).to(device)
        model.eval()
        # n_layers is the LOGICAL count (full-attention layers only) -- see
        # full_attention_layer_indices()'s docstring. Confirmed empirically:
        # a forward pass with output_attentions=True returns exactly this
        # many entries (HF only appends attention for full_attention layers,
        # not None placeholders for the linear-attention ones).
        n_layers = len(full_attention_layer_indices(model))
        n_heads = model.config.text_config.num_attention_heads
        return model, processor, family, n_layers, n_heads

    raise ValueError(f"Unsupported family {family!r}.")


def prepare_inputs(family: str, processor, image, prompt: str, device: str, enable_thinking: bool | None = None):
    """`enable_thinking` only matters for family=='qwen3_5' (its chat
    template supports the toggle; confirmed empirically it reasons before
    answering by default). Leave it None (family default = thinking ON,
    matching real usage) for causal-eval generation; pass False explicitly
    for DISCOVERY, where only a single forward pass happens (no real
    generation) and disabling thinking just keeps the prompt structure
    clean for reading last-token attention, rather than positioned to
    start a reasoning block."""
    if family == "qwen":
        from vis_head.modeling import prepare_inputs as _qwen_prepare
        return _qwen_prepare(processor, image, prompt, device)
    if family == "qwen3_5":
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        kwargs = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        inputs = processor.apply_chat_template(
            [messages], tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt", **kwargs,
        )
        return inputs.to(device)
    if family in ("gemma4", "gemma3n"):
        from vis_head.demo_adapters import prepare_inputs as _demo_prepare
        return _demo_prepare(family, processor, image, prompt, device)
    if family in ("llava", "llava_next"):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
        text = text[0] if isinstance(text, list) else text
        inputs = processor(text=text, images=[image], return_tensors="pt")
        return inputs.to(device)
    raise ValueError(f"Unsupported family {family!r}.")


def find_image_token_range(family: str, inputs, processor=None) -> tuple[int, int]:
    if family in ("qwen", "qwen3_5"):
        # Confirmed empirically: Qwen3.5's <|image_pad|> resolves to the
        # same token id (248056) via the same tokenizer-vocab lookup.
        from vis_head.modeling import find_image_token_range as _qwen_range
        return _qwen_range(inputs, processor)
    if family in ("gemma4", "gemma3n"):
        from vis_head.demo_adapters import image_token_range as _demo_range
        return _demo_range(family, inputs, processor)
    if family in ("llava", "llava_next"):
        ids = inputs["input_ids"][0].tolist()
        positions = [i for i, t in enumerate(ids) if t == LLAVA_IMAGE_TOKEN_ID]
        if not positions:
            raise ValueError("No image tokens found.")
        return positions[0], positions[-1] + 1
    raise ValueError(f"Unsupported family {family!r}.")


def _llava_crop_col_to_panel(panel_widths, target_height, grid_side=LLAVA_GRID_SIDE, out_size=LLAVA_VISION_TILE_SIZE):
    """LLaVA-1.5 (and LLaVA-NeXT's low-res 'base' view) preprocess with a
    plain shortest-edge-resize + center-crop -- for an N-panel horizontal
    strip this keeps only 1/N of the width. Returns, per output column, the
    (0-indexed) panel it falls in (or None if outside every panel)."""
    total_width = sum(panel_widths)
    scale = out_size / target_height
    resized_width = total_width * scale
    crop_offset_x = (resized_width - out_size) / 2.0
    bounds = np.cumsum([0] + list(panel_widths))
    col_to_panel = []
    for j in range(grid_side):
        cropped_center = (j + 0.5) * (out_size / grid_side)
        resized_x = cropped_center + crop_offset_x
        original_x = resized_x / scale
        panel_idx = None
        for p in range(len(panel_widths)):
            if bounds[p] <= original_x < bounds[p + 1]:
                panel_idx = p
                break
        col_to_panel.append(panel_idx)
    return col_to_panel


def region_ids_for_comics_strip(family: str, model, strip_h: int, strip_w: int, panel_widths: Sequence[int],
                                 target_height: int, inputs=None, processor=None) -> np.ndarray:
    """One region-id per LM image token (row-major), region = 0-indexed
    panel index, or -1 for a token with no real panel content (e.g. an
    `image_newline` separator in LLaVA-NeXT's anyres tiling). Length always
    matches the model's actual image-token count for this input.

    - "qwen": native dynamic-resolution grid, proportional column mapping,
      full visibility (reuses `vis_head.regions.assign_panels_to_tokens`).
    - "llava": plain center-crop, only ~1/n_panels of the strip is visible
      (see `_llava_crop_col_to_panel`).
    - "llava_next": `anyres` tiling -- the low-res "base" view is still
      center-cropped, but the high-res tile-grid tokens (after
      `unpad_image` removes only letterboxing) proportionally cover the
      FULL uncropped width, so all panels get real signal there.
    """
    if family in ("qwen", "qwen3_5"):
        from vis_head.regions import assign_panels_to_tokens
        region_ids, _grid_shape, _panel_ranges = assign_panels_to_tokens(
            image_grid_thw=inputs["image_grid_thw"], panel_widths=panel_widths, spatial_merge=_qwen_spatial_merge(model)
        )
        return region_ids
    if family in _UNSUPPORTED_REGION_FAMILIES:
        raise NotImplementedError(
            f"Panel-region assignment for family={family!r} is not implemented yet "
            "(needs a verified token-to-panel mapping for its vision pooling scheme)."
        )
    if family == "llava":
        col_to_panel = _llava_crop_col_to_panel(panel_widths, target_height)
        return np.array(
            [col_to_panel[c] if col_to_panel[c] is not None else -1
             for _r in range(LLAVA_GRID_SIDE) for c in range(LLAVA_GRID_SIDE)],
            dtype=np.int64,
        )
    if family == "llava_next":
        from transformers.models.llava_next.modeling_llava_next import get_anyres_image_grid_shape, unpad_image
        base_col_to_panel = _llava_crop_col_to_panel(panel_widths, target_height)
        base_ids = np.array(
            [base_col_to_panel[c] if base_col_to_panel[c] is not None else -1
             for _r in range(LLAVA_GRID_SIDE) for c in range(LLAVA_GRID_SIDE)],
            dtype=np.int64,
        )
        pinpoints = model.config.image_grid_pinpoints
        n_patch_h, n_patch_w = get_anyres_image_grid_shape((strip_h, strip_w), pinpoints, LLAVA_VISION_TILE_SIZE)
        H_total, W_total = n_patch_h * LLAVA_GRID_SIDE, n_patch_w * LLAVA_GRID_SIDE
        dummy = torch.zeros(1, H_total, W_total)
        unpadded = unpad_image(dummy, (strip_h, strip_w))
        rows_u, cols_u = unpadded.shape[1], unpadded.shape[2]

        n_panels = len(panel_widths)
        bounds = np.cumsum([0] + list(panel_widths))
        total_width = bounds[-1]
        col_to_panel_patch = []
        for c in range(cols_u):
            x_center = (c + 0.5) / cols_u * total_width
            panel_idx = int(np.searchsorted(bounds, x_center, side="right") - 1)
            panel_idx = min(max(panel_idx, 0), n_panels - 1)
            col_to_panel_patch.append(panel_idx)

        patch_ids = []
        for _r in range(rows_u):
            patch_ids.extend(col_to_panel_patch)
            patch_ids.append(-1)
        return np.concatenate([base_ids, np.array(patch_ids, dtype=np.int64)])
    raise ValueError(f"Unsupported family {family!r}.")


def region_ids_for_square_grid(family: str, model, canvas_size: int, rows: int, cols: int,
                                inputs=None, processor=None) -> np.ndarray:
    """One region-id per LM image token (row-major), region = row-major
    grid-cell index `row*cols+col` for a SQUARE `canvas_size`x`canvas_size`
    input image (e.g. the ImageNet-grid MCQ task) -- always full visibility
    since a square input needs no cropping under any of these families'
    preprocessing (shortest-edge resize of a square image is a no-op)."""
    if family in ("qwen", "qwen3_5"):
        from vis_head.regions import assign_grid_cells_to_tokens
        region_ids, _grid_shape = assign_grid_cells_to_tokens(
            image_grid_thw=inputs["image_grid_thw"], rows=rows, cols=cols, spatial_merge=_qwen_spatial_merge(model)
        )
        return region_ids
    if family in _UNSUPPORTED_REGION_FAMILIES:
        raise NotImplementedError(
            f"Grid-cell region assignment for family={family!r} is not implemented yet "
            "(needs a verified token-to-cell mapping for its vision pooling scheme)."
        )

    def cell_id(row, col, n_rows_grid, n_cols_grid):
        r_bin = min(row * rows // n_rows_grid, rows - 1)
        c_bin = min(col * cols // n_cols_grid, cols - 1)
        return r_bin * cols + c_bin

    if family == "llava":
        return np.array([cell_id(r, c, LLAVA_GRID_SIDE, LLAVA_GRID_SIDE)
                          for r in range(LLAVA_GRID_SIDE) for c in range(LLAVA_GRID_SIDE)], dtype=np.int64)
    if family == "llava_next":
        from transformers.models.llava_next.modeling_llava_next import get_anyres_image_grid_shape, unpad_image
        base_ids = np.array([cell_id(r, c, LLAVA_GRID_SIDE, LLAVA_GRID_SIDE)
                              for r in range(LLAVA_GRID_SIDE) for c in range(LLAVA_GRID_SIDE)], dtype=np.int64)
        pinpoints = model.config.image_grid_pinpoints
        n_patch_h, n_patch_w = get_anyres_image_grid_shape((canvas_size, canvas_size), pinpoints, LLAVA_VISION_TILE_SIZE)
        H_total, W_total = n_patch_h * LLAVA_GRID_SIDE, n_patch_w * LLAVA_GRID_SIDE
        dummy = torch.zeros(1, H_total, W_total)
        unpadded = unpad_image(dummy, (canvas_size, canvas_size))
        rows_u, cols_u = unpadded.shape[1], unpadded.shape[2]
        patch_ids = []
        for r in range(rows_u):
            for c in range(cols_u):
                patch_ids.append(cell_id(r, c, rows_u, cols_u))
            patch_ids.append(-1)
        return np.concatenate([base_ids, np.array(patch_ids, dtype=np.int64)])
    raise ValueError(f"Unsupported family {family!r}.")


def region_supported(family: str) -> bool:
    return family not in _UNSUPPORTED_REGION_FAMILIES
