"""Claude-as-judge scoring for steering experiments.

The judge sees the comic strip plus the steered text and is forced to pick
the single panel (1..N) the text best matches; junk/degenerate outputs are
flagged and count as misses. Requires ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from typing import Any

import numpy as np

DEFAULT_JUDGE_MODEL = "claude-sonnet-4-6"
DEFAULT_JUDGE_MODEL_BY_PROVIDER = {
    "claude": "claude-sonnet-4-6",
    "openai": "gpt-4o",
}
_PROVIDER_ENV_VAR = {"claude": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def require_api_key(provider: str = "claude") -> None:
    """Fail fast before a long GPU run if judging is impossible."""
    env_var = _PROVIDER_ENV_VAR.get(provider)
    if env_var is None:
        raise ValueError(f"Unknown judge provider {provider!r}; expected one of {sorted(_PROVIDER_ENV_VAR)}.")
    if not os.environ.get(env_var):
        raise EnvironmentError(
            f"{env_var} is required for LLM-judged evaluation with provider={provider!r}. "
            f"Export it before running, e.g. export {env_var}=..."
        )


def _get_client(provider: str = "claude"):
    require_api_key(provider)
    if provider == "claude":
        from anthropic import Anthropic
        return Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    if provider == "openai":
        from openai import OpenAI
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    raise ValueError(f"Unknown judge provider {provider!r}.")


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "overload" in msg
        or "rate" in msg
        or "429" in msg
        or "529" in msg
        or "timeout" in msg
        or "503" in msg
    )


def _create_with_retry(client, *, retries: int = 6, base_delay: float = 2.0, **kwargs):
    """Call client.messages.create (Claude) with exponential backoff for transient errors."""
    last_exc = None
    for attempt in range(retries):
        try:
            return client.messages.create(**kwargs)
        except Exception as exc:
            last_exc = exc
            if not _is_transient_error(exc):
                raise
            time.sleep(base_delay * (2 ** attempt))
    if last_exc is not None:
        raise last_exc


def _call_judge_vision(
    provider: str,
    model_name: str,
    image_b64: str,
    prompt_text: str,
    max_tokens: int = 300,
    *,
    retries: int = 6,
    base_delay: float = 2.0,
) -> str:
    """Provider-agnostic vision-judge call: send one image + one text prompt,
    return the raw response text. Dispatches to Claude (Messages API) or
    OpenAI (Chat Completions API) based on `provider`. Both providers apply
    the same exponential-backoff retry policy for transient errors."""
    client = _get_client(provider)
    if provider == "claude":
        message = _create_with_retry(
            client,
            retries=retries,
            base_delay=base_delay,
            model=model_name,
            max_tokens=max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64},
                        },
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
        )
        return message.content[0].text.strip()
    if provider == "openai":
        last_exc = None
        for attempt in range(retries):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    max_tokens=max_tokens,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt_text},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                                },
                            ],
                        }
                    ],
                )
                return response.choices[0].message.content.strip()
            except Exception as exc:
                last_exc = exc
                if not _is_transient_error(exc):
                    raise
                time.sleep(base_delay * (2 ** attempt))
        if last_exc is not None:
            raise last_exc
    raise ValueError(f"Unknown judge provider {provider!r}.")


def _extract_json(response_text: str) -> dict:
    for pattern in [r"\{[\s\S]*?\}", r"\{[\s\S]*\}"]:
        for match in re.finditer(pattern, response_text):
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
    raise ValueError("LLM judge response did not contain a valid JSON object.")


def _encode_image_base64(image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


def _normalize_for_match(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"^panel\s*\d+\s*:\s*", "", text)
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def word_jaccard_similarity(a: str, b: str) -> float:
    """Word-level Jaccard similarity in [0, 1] between two normalized texts.

    1.0 = identical (after normalization) or both empty; 0.0 = disjoint
    vocabularies. The continuous counterpart of `steered_matches_baseline`'s
    threshold test — use this when a binary "did it change" flag saturates
    (e.g. a strong intervention that flips almost every sample) and a graded
    effect size is needed instead.
    """
    a_norm, b_norm = _normalize_for_match(a), _normalize_for_match(b)
    if not a_norm and not b_norm:
        return 1.0
    if not a_norm or not b_norm:
        return 0.0
    if a_norm == b_norm:
        return 1.0
    a_set, b_set = set(a_norm.split()), set(b_norm.split())
    union = len(a_set | b_set)
    return (len(a_set & b_set) / union) if union else 1.0


def steered_matches_baseline(steered: str, baseline: str, jaccard_threshold: float = 0.85) -> bool:
    """Detect when steering had essentially zero effect (the non-vis-head control
    signature): normalized exact match or word-level Jaccard >= threshold."""
    if baseline is None:
        return False
    return word_jaccard_similarity(steered, baseline) >= jaccard_threshold


# ---------------------------------------------------------------------------
# Semantic (NLI) similarity — a model-independent alternative to
# word_jaccard_similarity for causal-effect measurement. Word overlap can
# under- or over-count effect size for reasons that have nothing to do with
# meaning (paraphrase, word order, synonym choice), and differs systematically
# in scale between models with different output "style" (e.g. base vs.
# instruct-tuned checkpoints), which makes cross-model effect-size comparisons
# unreliable. A fixed NLI model — trained specifically to judge whether two
# sentences say the same thing — gives an actual meaning-based signal; plain
# mean-pooled sentence embeddings (e.g. raw RoBERTa) were tried first and
# rejected: their anisotropy makes nearly every pair of sentences cosine-
# similar >0.99 regardless of content, which carries no signal at all.
# ---------------------------------------------------------------------------

_DEFAULT_SEMANTIC_MODEL_ID = "microsoft/deberta-xlarge-mnli"
_semantic_encoder_cache: dict[tuple[str, str], tuple[Any, Any]] = {}


def _get_semantic_encoder(model_id: str, device: str) -> tuple[Any, Any]:
    key = (model_id, device)
    if key not in _semantic_encoder_cache:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        # use_safetensors=True: some cached MNLI checkpoints only ship a legacy
        # pytorch_model.bin on their default revision, which recent
        # transformers refuses to torch.load for security reasons (CVE-2025-32434)
        # unless torch>=2.6. Forcing safetensors resolves to a revision that has one.
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id, use_safetensors=True).to(device)
        model.eval()
        _semantic_encoder_cache[key] = (tokenizer, model)
    return _semantic_encoder_cache[key]


def _nli_probs(tokenizer, model, premise: str, hypothesis: str, device: str):
    import torch

    inputs = tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=128).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    return torch.softmax(logits, dim=-1)


def semantic_similarity(
    a: str,
    b: str,
    device: str = "cpu",
    model_id: str = _DEFAULT_SEMANTIC_MODEL_ID,
) -> float:
    """Symmetric NLI-based semantic similarity in [0, 1] between texts `a` and
    `b`, from a fixed encoder (default: DeBERTa-xlarge-MNLI) independent of
    whichever VLM produced the texts, so effect sizes are comparable across
    different model checkpoints.

    similarity = P(entailment) + 0.5 * P(neutral), averaged over both
    (a as premise, b as hypothesis) and the reverse direction: 1.0 when the
    two texts mutually entail each other (say the same thing), ~0.5 for
    unrelated/neutral content, and near 0 when they contradict each other.
    Empty-vs-empty is defined as 1.0 (identical), empty-vs-non-empty as 0.0.
    """
    a_norm, b_norm = a.strip(), b.strip()
    if not a_norm and not b_norm:
        return 1.0
    if not a_norm or not b_norm:
        return 0.0

    tokenizer, model = _get_semantic_encoder(model_id, device)
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    entail_idx = next(i for i, label in id2label.items() if "entail" in label)
    contra_idx = next(i for i, label in id2label.items() if "contradict" in label)
    neutral_idx = next(i for i in id2label if i not in (entail_idx, contra_idx))

    def directional_score(premise: str, hypothesis: str) -> float:
        probs = _nli_probs(tokenizer, model, premise, hypothesis, device)
        return float(probs[entail_idx] + 0.5 * probs[neutral_idx])

    forward = directional_score(a_norm, b_norm)
    backward = directional_score(b_norm, a_norm)
    return max(0.0, min(1.0, (forward + backward) / 2.0))


def judge_match_target_panel(
    strip_image,
    segment_text: str,
    baseline_text: str | None,
    target_panel: int,
    n_panels: int = 6,
    model_name: str | None = None,
    treat_baseline_match_as_miss: bool = True,
    provider: str = "claude",
) -> dict[str, Any]:
    """Forced-choice judge: which of the N panels does the text best match?

    CORRECT iff matched_panel == target_panel. If the steered text is nearly
    identical to the baseline (Jaccard >= 0.85), the sample is marked MISS
    without calling the model — steering that changes nothing never counts
    as a hit.

    `provider` selects the backing judge model: "claude" (Anthropic Messages
    API, requires ANTHROPIC_API_KEY) or "openai" (OpenAI Chat Completions
    API, requires OPENAI_API_KEY). `model_name` defaults to
    `DEFAULT_JUDGE_MODEL_BY_PROVIDER[provider]` when not given.
    """
    if (
        treat_baseline_match_as_miss
        and baseline_text is not None
        and steered_matches_baseline(segment_text, baseline_text)
    ):
        return {
            "matched_panel": None,
            "is_junk": False,
            "correct": False,
            "matches_baseline": True,
            "reasoning": "steered text is essentially identical to the baseline (no steering effect)",
        }

    resolved_model_name = model_name or DEFAULT_JUDGE_MODEL_BY_PROVIDER[provider]
    image_b64 = _encode_image_base64(strip_image)
    baseline_blurb = (
        f'Baseline answer (no intervention): "{baseline_text}"\n\n'
        if baseline_text is not None
        else ""
    )
    prompt_text = (
        f"This is a {n_panels}-panel comic strip "
        f"(panels numbered 1 to {n_panels} from left "
        "to right).\n\n"
        f"{baseline_blurb}"
        f'Steered answer: "{segment_text}"\n\n'
        "IMPORTANT: Ignore any panel numbering inside "
        "the steered answer ('Panel 1:', 'Panel 2:'). "
        "The model often numbers sequentially "
        "regardless of which panel it is actually "
        "describing. Match by VISUAL CONTENT.\n\n"
        "Pick exactly one panel (an integer "
        f"1..{n_panels}) whose visual content the "
        "steered answer best describes — the action, "
        "objects, or scene that uniquely identifies "
        "that panel.\n\n"
        "If the answer is incoherent, repetitive, "
        "degenerate, empty, or just numbers/labels, "
        "set is_junk=true and matched_panel=null.\n\n"
        "If the answer is generic and could fit "
        "multiple panels, still pick whichever panel "
        "the answer best matches based on any "
        "specific content present.\n\n"
        "Return ONLY a JSON object:\n"
        f'{{"matched_panel": <1..{n_panels} or null>, '
        '"is_junk": <true/false>, '
        '"reasoning": "<one sentence>"}}'
    )
    response_text = _call_judge_vision(provider, resolved_model_name, image_b64, prompt_text)
    result = _extract_json(response_text)
    is_junk = bool(result.get("is_junk", False))
    raw_matched = result.get("matched_panel", None)
    if isinstance(raw_matched, bool):
        matched_panel = None
    else:
        try:
            matched_panel = int(raw_matched) if raw_matched is not None else None
        except (TypeError, ValueError):
            matched_panel = None
    if matched_panel is not None and not (1 <= matched_panel <= n_panels):
        matched_panel = None

    correct = (
        not is_junk
        and matched_panel is not None
        and matched_panel == int(target_panel)
    )
    return {
        "matched_panel": matched_panel,
        "is_junk": is_junk,
        "correct": correct,
        "matches_baseline": False,
        "reasoning": str(result.get("reasoning", "")),
    }


def bootstrap_ci(
    outcomes: list[bool],
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Accuracy with a bootstrap confidence interval."""
    if not outcomes:
        return {"accuracy": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}

    outcomes_arr = np.array(outcomes, dtype=np.float64)
    accuracy = float(outcomes_arr.mean())
    n = len(outcomes_arr)

    rng = np.random.RandomState(seed)
    indices = rng.randint(0, n, size=(n_bootstrap, n))
    boot_means = outcomes_arr[indices].mean(axis=1)

    alpha = 1.0 - ci
    ci_low = float(np.percentile(boot_means, 100.0 * alpha / 2.0))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))

    return {"accuracy": accuracy, "ci_low": ci_low, "ci_high": ci_high, "n": n}
