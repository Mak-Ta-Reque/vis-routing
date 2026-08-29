"""Interactive attention-steering demo backend.

FastAPI server: load a model (Qwen3-VL or Gemma-4 family), send it an image
+ prompt + a mouse-drawn bounding box, and get back baseline vs. attention-
steered generations. Reuses vis_head's existing discovery/steering machinery
(vis_head.vir, vis_head.steering, vis_head.demo_adapters) -- no new model
logic beyond the family adapters in demo_adapters.py.

Run: uvicorn main:app --host 0.0.0.0 --port 8000  (from demo/backend/, with
the virheads conda env active and the repo root importable).
"""
from __future__ import annotations

import asyncio
import base64
import gc
import io
import sys
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from vis_head.demo_adapters import (
    bbox_to_token_positions, gemma_family, image_token_range, load_model,
    model_dims, prepare_inputs,
)
from vis_head.vir import collect_last_query_attentions, rank_heads_by_score
from vis_head.modeling import language_model_layers
from vis_head.steering import (
    group_heads_by_layer, intervention_positions, make_static_attention_mask_hook,
    register_mask_hooks, remove_handles,
)

DEVICE = "cuda:0"

MODELS = {
    "qwen3_vl_instruct": {"label": "Qwen3-VL-8B-Instruct", "model_id": "Qwen/Qwen3-VL-8B-Instruct"},
    "qwen3_vl_thinking": {"label": "Qwen3-VL-8B-Thinking", "model_id": "Qwen/Qwen3-VL-8B-Thinking"},
    # Gemma-4-E4B-it, Gemma-3n-E4B-it, Gemma-3n-E2B-it removed from the demo
    # (2026-08-27): constrained_k1 steering is causally harmful on Gemma-4
    # (ATE=-0.170, significantly worse than every layer-matched random
    # control) and a flat null on both Gemma-3n checkpoints -- see
    # GAZE_HEAD_REPRODUCTION_NOTES.md. Their precomputed_heads JSON files
    # are left on disk (not deleted), so re-adding them here is a one-line
    # revert if a working steering config is found later.
}

PRECOMPUTED_HEADS_DIR = REPO_ROOT / "demo" / "backend" / "precomputed_heads"

app = FastAPI(title="Vis-Head Interactive Steering Demo")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


@app.exception_handler(Exception)
async def _json_error_handler(request, exc):
    # Any uncaught exception would otherwise fall through to FastAPI/Starlette's
    # default HTML error page, which the frontend's `res.json()` can't parse
    # (surfaces there as "Unexpected token '<'..." or similar). Always return
    # JSON with the actual error message instead.
    import traceback
    traceback.print_exc()
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})

EXAMPLES_DIR = REPO_ROOT / "demo" / "examples"
EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/examples", StaticFiles(directory=str(EXAMPLES_DIR)), name="examples")


class _Session:
    def __init__(self):
        self.model_key = None
        self.model = None
        self.processor = None
        self.family = None
        self.n_layers = 0
        self.n_heads = 0

    def unload(self):
        if self.model is not None:
            del self.model
            del self.processor
            gc.collect()
            torch.cuda.empty_cache()
        self.model_key = self.model = self.processor = self.family = None
        self.n_layers = self.n_heads = 0


SESSION = _Session()


def _decode_image(image_b64: str) -> Image.Image:
    raw = base64.b64decode(image_b64.split(",")[-1])
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _get_letter_token_ids(tokenizer, letters):
    ids = {}
    for letter in letters:
        candidates = set()
        for cand in (letter, f" {letter}"):
            enc = tokenizer.encode(cand, add_special_tokens=False)
            if len(enc) == 1:
                candidates.add(enc[0])
        ids[letter] = sorted(candidates)
    return ids


class LoadRequest(BaseModel):
    model_key: str


class DiscoverRequest(BaseModel):
    image: str          # base64 data URL
    prompt: str
    bbox: list[float]   # [x0, y0, x1, y1] normalized to the ORIGINAL image
    top_k: int = 15


class GenerateRequest(BaseModel):
    image: str
    prompt: str
    bbox: list[float]
    heads: list[list[int]]   # [[layer, head], ...]
    max_new_tokens: int = 80
    mode: str = "boost_suppress"   # "boost_suppress" | "suppress_image" | "suppress_all" | "max_suppress_all"


class McqRequest(BaseModel):
    image: str
    bbox: list[float]
    heads: list[list[int]]
    options: list[str]       # candidate object names, e.g. cell_names from example metadata
    correct_index: int       # which option is ground truth for this bbox
    mode: str = "boost_suppress"
    max_new_tokens: int = 6  # instant-answer models; "thinking"/CoT checkpoints need far more




@app.get("/api/models")
def list_models():
    out = []
    for k, v in MODELS.items():
        has_precomputed = (PRECOMPUTED_HEADS_DIR / f"{k}.json").exists()
        out.append({"key": k, "label": v["label"], "has_precomputed_heads": has_precomputed})
    return out


@app.get("/api/precomputed_heads/{model_key}")
def get_precomputed_heads(model_key: str):
    """Real head rankings averaged over N=300 discovery samples (or N=300 x
    150-token CoT traces for reasoning models), computed offline via
    dump_precomputed_heads.py -- NOT the noisy single-sample live discovery
    that /api/discover does. Use these as the "validated preset" instead of
    (or as a sanity check against) a fresh live discovery call."""
    path = PRECOMPUTED_HEADS_DIR / f"{model_key}.json"
    if not path.exists():
        raise HTTPException(404, f"No precomputed heads for {model_key!r}.")
    import json as _json
    return _json.loads(path.read_text())


@app.get("/api/examples")
def list_examples():
    import json as _json
    files = sorted(p.name for p in EXAMPLES_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    out = []
    for f in files:
        entry = {"name": f, "url": f"/examples/{f}"}
        meta_path = EXAMPLES_DIR / f"{f}.meta.json"
        if meta_path.exists():
            entry["mcq"] = _json.loads(meta_path.read_text())
        out.append(entry)
    return out


@app.post("/api/load")
def load(req: LoadRequest):
    if req.model_key not in MODELS:
        raise HTTPException(404, f"Unknown model_key {req.model_key!r}")
    if SESSION.model_key == req.model_key:
        return {"status": "already_loaded", "n_layers": SESSION.n_layers, "n_heads": SESSION.n_heads}
    SESSION.unload()
    model_id = MODELS[req.model_key]["model_id"]
    family = gemma_family(model_id)
    model, processor = load_model(model_id, device=DEVICE)
    n_layers, n_heads = model_dims(family, model)
    SESSION.model_key, SESSION.model, SESSION.processor, SESSION.family = req.model_key, model, processor, family
    SESSION.n_layers, SESSION.n_heads = n_layers, n_heads
    return {"status": "loaded", "n_layers": n_layers, "n_heads": n_heads, "family": family}


@app.post("/api/discover")
def discover(req: DiscoverRequest):
    if SESSION.model is None:
        raise HTTPException(400, "No model loaded. Call /api/load first.")
    image = _decode_image(req.image)
    inputs = prepare_inputs(SESSION.family, SESSION.processor, image, req.prompt, DEVICE)
    img_start, img_end = image_token_range(SESSION.family, inputs, SESSION.processor)
    target, _ = bbox_to_token_positions(SESSION.family, inputs, SESSION.model, img_start, img_end, tuple(req.bbox))
    if not target:
        raise HTTPException(400, "Selected region contains no image tokens.")

    attn = collect_last_query_attentions(SESSION.model, inputs)  # (L, H, T)
    target_rel = np.array(target) - img_start
    # aggregate_region_attention needs find_image_token_range internally
    # (architecture-specific); img_start/img_end are already known here, so
    # sum the raw target-token attention directly instead.
    image_attn = attn[:, :, img_start:img_end]
    scores = image_attn[:, :, target_rel].sum(axis=-1)  # (L, H)

    ranked = rank_heads_by_score(scores)
    top = ranked[: req.top_k]
    return {"heads": [{"layer": r["layer"], "head": r["head"], "score": r["score"]} for r in top]}


def _run_generate(inputs, prompt_length, heads_by_layer, max_new_tokens):
    handles = []
    if heads_by_layer:
        hook_by_layer = {
            l: make_static_attention_mask_hook(
                head_indices=hh, suppress_positions=_CURRENT_SUPPRESS, boost_positions=_CURRENT_BOOST,
                n_query_heads=SESSION.n_heads, device=DEVICE, decode_only=False, pad_with_suppress=_CURRENT_PAD,
            )
            for l, hh in heads_by_layer.items()
        }
        handles = register_mask_hooks(SESSION.model, hook_by_layer)
    try:
        with torch.no_grad():
            out = SESSION.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    finally:
        remove_handles(handles)
    text = SESSION.processor.tokenizer.decode(out[0, prompt_length:], skip_special_tokens=True)
    return text.strip()


_CURRENT_SUPPRESS: list[int] = []
_CURRENT_BOOST: list[int] = []
_CURRENT_PAD: bool = False


@app.post("/api/generate")
def generate(req: GenerateRequest):
    global _CURRENT_SUPPRESS, _CURRENT_BOOST, _CURRENT_PAD
    if SESSION.model is None:
        raise HTTPException(400, "No model loaded. Call /api/load first.")
    image = _decode_image(req.image)
    inputs = prepare_inputs(SESSION.family, SESSION.processor, image, req.prompt, DEVICE)
    prompt_length = int(inputs["input_ids"].shape[1])
    img_start, img_end = image_token_range(SESSION.family, inputs, SESSION.processor)
    target, other = bbox_to_token_positions(SESSION.family, inputs, SESSION.model, img_start, img_end, tuple(req.bbox))
    if not target:
        raise HTTPException(400, "Selected region contains no image tokens.")

    suppress_positions, boost_positions, pad_with_suppress = intervention_positions(
        mode=req.mode, target_positions=target, other_image_positions=other,
        img_start=img_start, img_end=img_end, prompt_length=prompt_length,
    )
    _CURRENT_SUPPRESS, _CURRENT_BOOST, _CURRENT_PAD = suppress_positions, boost_positions, pad_with_suppress

    baseline_text = _run_generate(inputs, prompt_length, None, req.max_new_tokens)

    heads_by_layer = group_heads_by_layer([(l, h) for l, h in req.heads])
    steered_text = _run_generate(inputs, prompt_length, heads_by_layer, req.max_new_tokens)

    return {
        "baseline": baseline_text,
        "steered": steered_text,
        "n_target_tokens": len(target),
        "n_other_tokens": len(other),
    }


CHUNK_SIZE = 8   # decode steps generated per hover-position sample -- matches the
                 # published gaze.baulab.info demo's continuous hover-to-steer UX
                 # (there implemented via true per-token WebGPU streaming; here,
                 # re-running generate() in small chunks re-targeted to whatever
                 # cell is currently hovered is the robust equivalent for a
                 # server-side multi-family model without risky manual per-family
                 # KV-cache/position_id bookkeeping).


class _LiveTarget:
    __slots__ = ("cell",)

    def __init__(self, initial: int):
        self.cell = initial


def _extend_inputs(base_inputs: dict, new_ids: torch.Tensor) -> dict:
    ext = dict(base_inputs)
    if new_ids.numel():
        ext["input_ids"] = torch.cat([base_inputs["input_ids"], new_ids.unsqueeze(0)], dim=1)
        # Qwen3-VL's M-RoPE needs mm_token_type_ids the same length as input_ids
        # (text=0, image=1, video=2) to know which positions are which modality --
        # every appended token is generated text, so pad with zeros. Other
        # families don't have this key; only touch it if the processor gave us one.
        if "mm_token_type_ids" in base_inputs:
            text_pad = torch.zeros((1, new_ids.numel()), dtype=base_inputs["mm_token_type_ids"].dtype,
                                    device=base_inputs["mm_token_type_ids"].device)
            ext["mm_token_type_ids"] = torch.cat([base_inputs["mm_token_type_ids"], text_pad], dim=1)
    ext["attention_mask"] = torch.ones_like(ext["input_ids"])
    return ext


@app.websocket("/api/ws/generate_live")
async def generate_live(ws: WebSocket):
    """Continuous hover-to-steer, matching gaze.baulab.info's published demo:
    the client streams which grid cell the cursor is currently over; this
    generates a few tokens at a time with attention boosted toward whatever
    cell was hovered most recently, and streams each chunk back tagged with
    the cell that produced it, so the frontend can tint text by region live."""
    await ws.accept()
    if SESSION.model is None:
        await ws.send_json({"type": "error", "message": "No model loaded. Call /api/load first."})
        await ws.close()
        return

    try:
        init = await ws.receive_json()
    except WebSocketDisconnect:
        return

    try:
        image = _decode_image(init["image"])
        prompt = init["prompt"]
        heads = init["heads"]
        grid_rows = int(init.get("grid_rows", 4))
        grid_cols = int(init.get("grid_cols", 4))
        max_new_tokens = int(init.get("max_new_tokens", 200))
        if not heads:
            await ws.send_json({"type": "error", "message": "No heads provided."})
            await ws.close()
            return
        bad = [(l, h) for l, h in heads if not (0 <= l < SESSION.n_layers and 0 <= h < SESSION.n_heads)]
        if bad:
            await ws.send_json({"type": "error", "message": (
                f"{len(bad)} of {len(heads)} head(s) are out of range for the currently loaded "
                f"model ({SESSION.n_layers} layers x {SESSION.n_heads} heads) -- e.g. {bad[0]}. "
                f"Heads were likely fetched for a different model; reload the model or refetch heads."
            )})
            await ws.close()
            return

        base_inputs = prepare_inputs(SESSION.family, SESSION.processor, image, prompt, DEVICE)
        prompt_length = int(base_inputs["input_ids"].shape[1])
        img_start, img_end = image_token_range(SESSION.family, base_inputs, SESSION.processor)

        region_positions: dict[int, list[int]] = {}
        for row in range(grid_rows):
            for col in range(grid_cols):
                bbox = (col / grid_cols, row / grid_rows, (col + 1) / grid_cols, (row + 1) / grid_rows)
                target, _ = bbox_to_token_positions(SESSION.family, base_inputs, SESSION.model, img_start, img_end, bbox)
                region_positions[row * grid_cols + col] = target

        live_target = _LiveTarget(initial=0)
        heads_by_layer = group_heads_by_layer([(l, h) for l, h in heads])

        stop_flag = threading.Event()
        loop = asyncio.get_event_loop()
        chunk_queue: asyncio.Queue = asyncio.Queue()

        def gen_worker():
            generated = torch.empty((0,), dtype=torch.long, device=DEVICE)
            n_generated = 0
            eos_id = SESSION.processor.tokenizer.eos_token_id
            try:
                while n_generated < max_new_tokens and not stop_flag.is_set():
                    cell = live_target.cell
                    target = region_positions.get(cell, [])
                    other = [p for r in region_positions.values() for p in r if p not in target]
                    suppress_positions, boost_positions, pad = intervention_positions(
                        mode="boost_suppress", target_positions=target, other_image_positions=other,
                        img_start=img_start, img_end=img_end, prompt_length=prompt_length,
                    )
                    hook_by_layer = {
                        l: make_static_attention_mask_hook(
                            head_indices=hh, suppress_positions=suppress_positions, boost_positions=boost_positions,
                            n_query_heads=SESSION.n_heads, device=DEVICE, decode_only=False, pad_with_suppress=pad,
                        )
                        for l, hh in heads_by_layer.items()
                    }
                    handles = register_mask_hooks(SESSION.model, hook_by_layer)
                    try:
                        cur_inputs = _extend_inputs(base_inputs, generated)
                        chunk_n = min(CHUNK_SIZE, max_new_tokens - n_generated)
                        # Qwen3-VL's M-RoPE caches rope_deltas on the model instance
                        # after each generate() call and reuses it whenever
                        # past_length > 0 -- correct for a single continuous
                        # generate() call, but stale here since every chunk is an
                        # independent generate() over a re-submitted, longer
                        # sequence. Must reset before each chunk so get_rope_index
                        # recomputes fresh instead of applying a mismatched delta.
                        inner_model = getattr(SESSION.model, "model", None)
                        if inner_model is not None and hasattr(inner_model, "rope_deltas"):
                            inner_model.rope_deltas = None
                        with torch.no_grad():
                            out = SESSION.model.generate(**cur_inputs, max_new_tokens=chunk_n, do_sample=False)
                    finally:
                        remove_handles(handles)

                    new_ids = out[0, cur_inputs["input_ids"].shape[1]:]
                    generated = torch.cat([generated, new_ids])
                    n_generated = int(generated.numel())
                    chunk_text = SESSION.processor.tokenizer.decode(new_ids, skip_special_tokens=True)
                    loop.call_soon_threadsafe(chunk_queue.put_nowait, {"text": chunk_text, "region": cell})

                    if eos_id is not None and eos_id in new_ids.tolist():
                        break
            finally:
                loop.call_soon_threadsafe(chunk_queue.put_nowait, None)

        worker = threading.Thread(target=gen_worker, daemon=True)
        worker.start()

        async def receive_hover():
            try:
                while True:
                    msg = await ws.receive_json()
                    if msg.get("type") == "hover":
                        row, col = int(msg["row"]), int(msg["col"])
                        live_target.cell = max(0, min(grid_rows * grid_cols - 1, row * grid_cols + col))
                    elif msg.get("type") == "stop":
                        stop_flag.set()
                        break
            except WebSocketDisconnect:
                stop_flag.set()

        receive_task = asyncio.create_task(receive_hover())
        try:
            while True:
                item = await chunk_queue.get()
                if item is None:
                    break
                await ws.send_json({"type": "chunk", **item})
            await ws.send_json({"type": "done"})
        finally:
            stop_flag.set()
            receive_task.cancel()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


def _make_ablation_prehook(head_indices: list[int], n_heads: int):
    """Zeroes the given heads' slice of the o_proj input on every call -- the
    head's write to the residual stream is removed entirely (not just its
    attention pattern redirected), same mechanism as vis_head.vir_extra's
    ablation_effect, but registered as a standing hook for a whole generate()
    call instead of one-shot."""
    def hook(module, args, kwargs):
        x = args[0] if args else kwargs.get("input")
        head_dim = int(module.in_features // n_heads)
        x = x.clone()
        for h in head_indices:
            lo, hi = h * head_dim, (h + 1) * head_dim
            x[..., lo:hi] = 0.0
        if args:
            return (x,) + tuple(args[1:]), kwargs
        kwargs["input"] = x
        return args, kwargs
    return hook


@app.websocket("/api/ws/circuit")
async def circuit(ws: WebSocket):
    """Live 'circuit board' view: streams generated text alongside each
    selected head's REAL per-step attention mass on the image (not steered --
    natural, unmodified attention), so the frontend can light up each head's
    node token by token. Heads the client has toggled off are ablated
    (zeroed at the residual-stream write, via o_proj pre-hooks) for the
    whole generation, demonstrating necessity: watch image-grounded content
    disappear from the output as more heads are switched off."""
    await ws.accept()
    if SESSION.model is None:
        await ws.send_json({"type": "error", "message": "No model loaded. Call /api/load first."})
        await ws.close()
        return

    try:
        init = await ws.receive_json()
    except WebSocketDisconnect:
        return

    try:
        image = _decode_image(init["image"])
        prompt = init["prompt"]
        heads = [(int(l), int(h)) for l, h in init["heads"]]
        max_new_tokens = int(init.get("max_new_tokens", 200))
        if not heads:
            await ws.send_json({"type": "error", "message": "No heads provided."})
            await ws.close()
            return
        bad = [(l, h) for l, h in heads if not (0 <= l < SESSION.n_layers and 0 <= h < SESSION.n_heads)]
        if bad:
            await ws.send_json({"type": "error", "message": (
                f"{len(bad)} of {len(heads)} head(s) are out of range for the currently loaded "
                f"model ({SESSION.n_layers} layers x {SESSION.n_heads} heads) -- e.g. {bad[0]}. "
                f"Heads were likely fetched for a different model; reload the model or refetch heads."
            )})
            await ws.close()
            return

        base_inputs = prepare_inputs(SESSION.family, SESSION.processor, image, prompt, DEVICE)
        img_start, img_end = image_token_range(SESSION.family, base_inputs, SESSION.processor)

        heads_by_layer = group_heads_by_layer(heads)
        await ws.send_json({
            "type": "meta",
            "n_heads": SESSION.n_heads,
            "layers": sorted(heads_by_layer.keys()),
            "selected": [[l, h] for l, h in heads],
        })
        disabled: set[tuple[int, int]] = set()
        disabled_lock = threading.Lock()

        stop_flag = threading.Event()
        loop = asyncio.get_event_loop()
        chunk_queue: asyncio.Queue = asyncio.Queue()
        layers_module = language_model_layers(SESSION.model)

        def gen_worker():
            generated = torch.empty((0,), dtype=torch.long, device=DEVICE)
            n_generated = 0
            eos_id = SESSION.processor.tokenizer.eos_token_id
            try:
                while n_generated < max_new_tokens and not stop_flag.is_set():
                    with disabled_lock:
                        currently_disabled = set(disabled)

                    ablation_handles = []
                    # Ablation candidates are every head in a TRACKED layer (any
                    # layer containing a selected head), not just the selected
                    # heads themselves -- the client can toggle off "redundant"
                    # (non-selected) heads too, to demonstrate that they also
                    # carry real image-grounding signal.
                    for layer_idx in heads_by_layer.keys():
                        off_heads = [h for h in range(SESSION.n_heads) if (layer_idx, h) in currently_disabled]
                        if off_heads:
                            o_proj = layers_module[layer_idx].self_attn.o_proj
                            ablation_handles.append(
                                o_proj.register_forward_pre_hook(_make_ablation_prehook(off_heads, SESSION.n_heads), with_kwargs=True)
                            )

                    inner_model = getattr(SESSION.model, "model", None)
                    if inner_model is not None and hasattr(inner_model, "rope_deltas"):
                        inner_model.rope_deltas = None

                    cur_inputs = _extend_inputs(base_inputs, generated)
                    chunk_n = min(CHUNK_SIZE, max_new_tokens - n_generated)
                    try:
                        with torch.no_grad():
                            out = SESSION.model.generate(
                                **cur_inputs, max_new_tokens=chunk_n, do_sample=False,
                                output_attentions=True, return_dict_in_generate=True,
                            )
                    finally:
                        remove_handles(ablation_handles)

                    new_ids = out.sequences[0, cur_inputs["input_ids"].shape[1]:]
                    generated = torch.cat([generated, new_ids])
                    n_generated = int(generated.numel())

                    # out.attentions: tuple of `chunk_n` steps, each a tuple of
                    # n_layers tensors (1, n_heads, 1, kv_len) -- one decode
                    # step per generated token in this chunk.
                    step_activity = []
                    for step_idx in range(len(out.attentions)):
                        step_vals = {}
                        for layer_idx in heads_by_layer.keys():
                            layer_attn = out.attentions[step_idx][layer_idx]  # (1, n_heads, 1, kv_len)
                            kv_len = layer_attn.shape[-1]
                            hi = min(img_end, kv_len)
                            # Report EVERY head in this layer, not just the selected
                            # ones -- output_attentions already computed the full
                            # (n_heads) tensor, so reading every head here costs
                            # nothing extra, and it's what lets the frontend show
                            # the non-selected "redundant" heads that also carry
                            # real image attention (making visible why ablating
                            # only the selected subset doesn't fully block
                            # image-grounded generation).
                            for h in range(SESSION.n_heads):
                                # -1, not 0: only the FIRST step of each chunk has query_len
                                # > 1 (it's the full prefill over the growing sequence so
                                # far, not a single decode step) -- the last query position
                                # is always the one that corresponds to the newly generated
                                # token, for every step in the chunk.
                                mass = float(layer_attn[0, h, -1, img_start:hi].sum().item()) if hi > img_start else 0.0
                                step_vals[f"{layer_idx}_{h}"] = mass
                        step_activity.append(step_vals)

                    for step_idx, new_id in enumerate(new_ids.tolist()):
                        token_text = SESSION.processor.tokenizer.decode([new_id], skip_special_tokens=True)
                        loop.call_soon_threadsafe(
                            chunk_queue.put_nowait,
                            {"text": token_text, "activity": step_activity[step_idx] if step_idx < len(step_activity) else {}},
                        )

                    if eos_id is not None and eos_id in new_ids.tolist():
                        break
            finally:
                loop.call_soon_threadsafe(chunk_queue.put_nowait, None)

        worker = threading.Thread(target=gen_worker, daemon=True)
        worker.start()

        async def receive_control():
            try:
                while True:
                    msg = await ws.receive_json()
                    if msg.get("type") == "toggle":
                        key = (int(msg["layer"]), int(msg["head"]))
                        with disabled_lock:
                            if msg.get("enabled", True):
                                disabled.discard(key)
                            else:
                                disabled.add(key)
                    elif msg.get("type") == "stop":
                        stop_flag.set()
                        break
            except WebSocketDisconnect:
                stop_flag.set()

        control_task = asyncio.create_task(receive_control())
        try:
            while True:
                item = await chunk_queue.get()
                if item is None:
                    break
                await ws.send_json({"type": "chunk", **item})
            await ws.send_json({"type": "done"})
        finally:
            stop_flag.set()
            control_task.cancel()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


OPTION_LETTERS = ["A", "B", "C", "D", "E", "F"]


def _run_mcq_generate(inputs, prompt_length, heads_by_layer, letter_token_ids, all_letter_ids_flat, id_to_letter,
                       max_new_tokens=6):
    """Same pattern used throughout this project's notebooks: greedy generate,
    scan generated tokens for the LAST one naming an option letter (handles
    both instant-answer and reasoning models), read real logits at that step
    for a genuine probability vector over options."""
    handles = []
    if heads_by_layer:
        hook_by_layer = {
            l: make_static_attention_mask_hook(
                head_indices=hh, suppress_positions=_CURRENT_SUPPRESS, boost_positions=_CURRENT_BOOST,
                n_query_heads=SESSION.n_heads, device=DEVICE, decode_only=False, pad_with_suppress=_CURRENT_PAD,
            )
            for l, hh in heads_by_layer.items()
        }
        handles = register_mask_hooks(SESSION.model, hook_by_layer)
    try:
        with torch.no_grad():
            out = SESSION.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                output_scores=True, return_dict_in_generate=True,
            )
    finally:
        remove_handles(handles)
    gen_ids = out.sequences[0, prompt_length:].tolist()
    answer_step = None
    for step in range(len(gen_ids) - 1, -1, -1):
        if gen_ids[step] in all_letter_ids_flat:
            answer_step = step
            break
    if answer_step is None:
        return None, None
    predicted = id_to_letter[gen_ids[answer_step]]
    step_logits = out.scores[answer_step][0].float()
    letter_logits = [step_logits[letter_token_ids[l]].max().item() for l in letter_token_ids]
    probs = torch.softmax(torch.tensor(letter_logits), dim=0).tolist()
    return predicted, probs


@app.post("/api/generate_mcq")
def generate_mcq(req: McqRequest):
    """MCQ mode: matches the paradigm this project's rigorous experiments use
    to demonstrate large, unambiguous steering effects (forced choice among
    real candidate object names, single-token answer) -- much stronger signal
    than free-form description, at the cost of needing known candidate names
    for the image (only available for the example composite-grid images,
    which carry per-region ground truth)."""
    global _CURRENT_SUPPRESS, _CURRENT_BOOST, _CURRENT_PAD
    if SESSION.model is None:
        raise HTTPException(400, "No model loaded. Call /api/load first.")
    if not (0 <= req.correct_index < len(req.options)):
        raise HTTPException(400, "correct_index out of range for options.")
    letters = OPTION_LETTERS[: len(req.options)]
    option_lines = "  ".join(f"{l}) {name}" for l, name in zip(letters, req.options))
    prompt = f"Which of the following is shown in this image? {option_lines}. Answer with only the letter."
    correct_letter = letters[req.correct_index]

    image = _decode_image(req.image)
    inputs = prepare_inputs(SESSION.family, SESSION.processor, image, prompt, DEVICE)
    prompt_length = int(inputs["input_ids"].shape[1])
    img_start, img_end = image_token_range(SESSION.family, inputs, SESSION.processor)
    target, other = bbox_to_token_positions(SESSION.family, inputs, SESSION.model, img_start, img_end, tuple(req.bbox))
    if not target:
        raise HTTPException(400, "Selected region contains no image tokens.")

    suppress_positions, boost_positions, pad_with_suppress = intervention_positions(
        mode=req.mode, target_positions=target, other_image_positions=other,
        img_start=img_start, img_end=img_end, prompt_length=prompt_length,
    )
    _CURRENT_SUPPRESS, _CURRENT_BOOST, _CURRENT_PAD = suppress_positions, boost_positions, pad_with_suppress

    letter_token_ids = _get_letter_token_ids(SESSION.processor.tokenizer, letters)
    all_letter_ids_flat = set(i for ids in letter_token_ids.values() for i in ids)
    id_to_letter = {i: l for l, ids in letter_token_ids.items() for i in ids}

    # "Thinking"/CoT checkpoints emit a long reasoning trace before committing
    # to the answer letter -- the default budget (tuned for instant-answer
    # models) isn't enough to ever reach it. Auto-bump unless the caller
    # explicitly asked for something other than the field default.
    effective_max_new_tokens = req.max_new_tokens
    if req.max_new_tokens == 6 and "thinking" in (SESSION.model_key or "").lower():
        effective_max_new_tokens = 400

    baseline_letter, baseline_probs = _run_mcq_generate(
        inputs, prompt_length, None, letter_token_ids, all_letter_ids_flat, id_to_letter,
        max_new_tokens=effective_max_new_tokens)

    heads_by_layer = group_heads_by_layer([(l, h) for l, h in req.heads])
    steered_letter, steered_probs = _run_mcq_generate(
        inputs, prompt_length, heads_by_layer, letter_token_ids, all_letter_ids_flat, id_to_letter,
        max_new_tokens=effective_max_new_tokens)

    return {
        "prompt": prompt,
        "options": dict(zip(letters, req.options)),
        "correct_letter": correct_letter,
        "baseline_letter": baseline_letter,
        "baseline_probs": dict(zip(letters, baseline_probs)) if baseline_probs else None,
        "steered_letter": steered_letter,
        "steered_probs": dict(zip(letters, steered_probs)) if steered_probs else None,
        "n_target_tokens": len(target),
        "n_other_tokens": len(other),
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "loaded_model": SESSION.model_key, "gpu": torch.cuda.is_available()}
