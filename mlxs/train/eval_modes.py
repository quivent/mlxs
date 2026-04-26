"""Pluggable eval signals.

  bigram      bigram-Jaccard against held-out target text  (default; cheap)
  marker      synthesis-marker density (counts of {"strange loop", "fugue", ...} per response)
  embedding   mean-pooled post-norm residual cosine distance (uses the same loaded model
              as the embedder — no new dep)
  composite   normalized average of all available

Each returns a SHIFT — adapter_score - base_score, where positive means
the LoRA pushed responses TOWARD the target / synthesis space.

The classic problem: bigram-Jaccard is keyword-gameable. Marker is
domain-specific. Embedding requires a model load. Composite averages
their normalized z-scores so a single number captures all available
signal. None of them is the "true" voice metric — they're triangulation.
"""
from __future__ import annotations

import re
import statistics
from typing import Any

import mlx.core as mx


_WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")


# ─── Bigram (existing — re-exported) ──────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def _bigrams(text: str) -> set[str]:
    words = _tokenize(text)
    return {f"{a} {b}" for a, b in zip(words, words[1:])}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def bigram_score(response: str, target_text: str) -> float:
    return jaccard(_bigrams(response), _bigrams(target_text))


# ─── Marker (synthesis vocabulary density) ────────────────────────────────

# Vocabulary biased toward the v3/v13 structured-discourse work — words that
# appear in synthesis-style answers. Tunable per project; this is the v0 set.
SYNTHESIS_MARKERS = (
    "strange loop", "fugue", "synthesis", "centroid", "self-reference",
    "tangled hierarchy", "compression", "predictive", "frame", "lens",
    "hold", "silence", "resonance", "standing wave", "oscillation",
    "metacognition", "incompleteness", "godel", "gödel", "hofstadter",
    "shannon", "feynman", "turing", "einstein", "pattern-making",
    "emerge", "emergent", "recursion", "self-model",
)


def marker_score(response: str, target_text: str | None = None) -> float:
    """Marker density per kilochar (target_text is ignored — marker score is absolute)."""
    if not response:
        return 0.0
    low = response.lower()
    n_hits = sum(1 for m in SYNTHESIS_MARKERS if m in low)
    return n_hits / max(1, len(response) / 1000.0)


# ─── Embedding (in-process, uses the loaded model) ────────────────────────

def _mean_pool_residual(model, input_ids: mx.array) -> mx.array:
    """Mean of the post-norm residual stream over all positions."""
    from .hooks import post_norm_residual_compat
    h = post_norm_residual_compat(model, input_ids)   # [1, T, H]
    pooled = mx.mean(h, axis=1)                        # [1, H]
    return pooled[0]                                    # [H]


def _cosine(a: mx.array, b: mx.array) -> float:
    dot = float(mx.sum(a * b))
    na = float(mx.linalg.norm(a))
    nb = float(mx.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def embedding_score(response: str, target_text: str, *, model, tokenizer,
                    max_len: int = 512) -> float:
    """Mean-pooled cosine similarity. Uses the same loaded model as embedder."""
    if not response or not target_text:
        return 0.0
    r_tokens = tokenizer.encode(response, add_special_tokens=True)[:max_len]
    t_tokens = tokenizer.encode(target_text, add_special_tokens=True)[:max_len]
    r_emb = _mean_pool_residual(model, mx.array(r_tokens))
    t_emb = _mean_pool_residual(model, mx.array(t_tokens))
    return _cosine(r_emb, t_emb)


# ─── Composite ────────────────────────────────────────────────────────────

def _zscore(values: list[float]) -> list[float]:
    if len(values) < 2:
        return [0.0] * len(values)
    mu = statistics.mean(values)
    sd = statistics.stdev(values) or 1.0
    return [(v - mu) / sd for v in values]


def composite_score(response: str, target_text: str, *, model=None, tokenizer=None,
                    available_modes: list[str] | None = None) -> float:
    """Average of bigram + marker + (embedding if model provided), in z-score space.

    Composite is a single response's score; comparing to base requires
    calling this on each side and diffing the means.
    """
    modes = available_modes or (
        ["bigram", "marker"] + (["embedding"] if model is not None else [])
    )
    parts: list[float] = []
    if "bigram" in modes:
        parts.append(bigram_score(response, target_text))
    if "marker" in modes:
        parts.append(marker_score(response, target_text))
    if "embedding" in modes and model is not None and tokenizer is not None:
        parts.append(embedding_score(response, target_text, model=model, tokenizer=tokenizer))
    if not parts:
        return 0.0
    # No reference for z-scoring within one call; just mean.
    return sum(parts) / len(parts)


# ─── Score-many helpers ───────────────────────────────────────────────────

def score_many(responses: list[str], target_text: str, *,
               mode: str = "bigram", model=None, tokenizer=None) -> dict:
    """Score every response, return mean / max / min / per-response list."""
    if not responses:
        return {"mean": 0.0, "max": 0.0, "min": 0.0, "n": 0, "scores": []}
    scores: list[float] = []
    for r in responses:
        if mode == "bigram":
            scores.append(bigram_score(r, target_text))
        elif mode == "marker":
            scores.append(marker_score(r, target_text))
        elif mode == "embedding":
            if model is None or tokenizer is None:
                raise RuntimeError("embedding mode requires --model + tokenizer in scope")
            scores.append(embedding_score(r, target_text, model=model, tokenizer=tokenizer))
        elif mode == "composite":
            scores.append(composite_score(
                r, target_text, model=model, tokenizer=tokenizer,
            ))
        else:
            raise ValueError(f"unknown eval mode: {mode!r}")
    return {
        "mean": sum(scores) / len(scores),
        "max": max(scores),
        "min": min(scores),
        "n": len(scores),
        "scores": scores,
        "mode": mode,
    }


AVAILABLE_MODES = ("bigram", "marker", "embedding", "composite")
