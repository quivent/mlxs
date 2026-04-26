"""Signal collection for one in-process turn.

Per-turn the suite captures:
  - response text + token sequence
  - per-token entropy / top-prob (confidence)
  - the live KV cache (mx.array objects, not summaries)
  - lightweight metacog markers (content-based, like socratic_reverse_map.py)
  - elapsed_s, n_response_tokens, tps

Heavier signals (per-layer residual / rmsnorm / logit-lens stats) are
what the patched socratic server emits over HTTP. We don't reproduce the
full patch set in-process for v0 — methods that need those can compute
them directly from the live cache, since they have it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Content markers indicating the model just produced a metacognitive turn.
# Same list socratic_reverse_map.py uses — keep them in sync if you edit one.
META_MARKERS = (
    "i was generating", "i was trying", "i didn't actually",
    "i didn't realize", "i was unable to tell", "i may have",
    "i'm not sure", "i was relying on", "i was drawing on",
    "in fact, i", "until you pointed", "without realizing",
    "i did repeat", "i did quote", "plausible-sounding",
    "linguistic trick", "i confabulated", "noticed that",
    "i recognized", "rather than", "instead of",
)


def metacog_score(text: str) -> tuple[int, list[str]]:
    t = text.lower()
    hits = [m for m in META_MARKERS if m in t]
    return (len(hits), hits)


@dataclass
class TurnSignals:
    # Inputs / outputs
    prompt: str
    response_text: str
    response_tokens: list[int]                  # generated token ids
    n_response_tokens: int
    elapsed_s: float
    tps: float

    # The live KV cache after generation finished. Methods that need K/V
    # similarity, distance decay, or any wave-prop variant read this.
    cache: Any                                  # mlx-lm prompt_cache (list[KVCache])

    # Per-token telemetry
    entropies: list[float] = field(default_factory=list)     # one per generated token
    confidences: list[float] = field(default_factory=list)   # top-token prob

    # Content-derived
    metacog_n: int = 0
    metacog_hits: list[str] = field(default_factory=list)

    # Headroom for method-specific extras (e.g. zone_summary if a method
    # computes it during apply()).
    extras: dict = field(default_factory=dict)
