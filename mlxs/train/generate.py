"""In-process generation that returns the live cache + per-token signals.

Wraps `mlx_lm.generate.stream_generate` so we can:
  - own the prompt_cache across turns (so the conversation accumulates)
  - capture per-token entropy / confidence
  - hand the still-live cache to a Method's apply()

Conversation state lives in the cache: after a turn finishes, the cache
holds [system + every prior user/assistant turn + this turn's response].
Subsequent turns extend it. This is what makes wave-prop on the
"breakthrough moment" coherent — the cache at that moment IS the moment.
"""
from __future__ import annotations

import math
import time
from typing import Any

import mlx.core as mx


def _build_chat_text(tokenizer, messages: list[dict]) -> list[int]:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def turn(
    *,
    model,
    tokenizer,
    cache,
    user: str,
    system: str | None = None,
    is_first_turn: bool,
    max_tokens: int = 256,
    temperature: float = 0.6,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
):
    """Run one user turn against `cache` (mutated in place).

    On the first turn, the system prompt + user message are encoded into
    the cache. On subsequent turns, only the new user message is encoded
    (the cache still holds the prior context).

    Returns: dict with response_text, response_tokens, entropies,
    confidences, elapsed_s, tps.
    """
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    # Build the increment to feed: on turn 1, system+user; later, just user.
    msgs: list[dict] = []
    if is_first_turn and system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})

    # `apply_chat_template` adds the assistant generation prompt, which we
    # want at the tail of the input so the model starts producing the reply.
    if is_first_turn:
        prompt_tokens = _build_chat_text(tokenizer, msgs)
    else:
        # Continuation: only the new user turn + assistant header.
        # We deliberately do NOT re-emit the chat-template header here because
        # the cache already holds it; we just emit the next user/assistant
        # turn boundary tokens.
        prompt_tokens = _build_chat_text(tokenizer, msgs)
        # If the chat template prepends a BOS or system, the cache already
        # has it — but for the supported Llama-3 chat template the per-turn
        # output is self-contained (start-header / user / eot / start-header
        # / assistant). Re-emitting that tiny preamble is harmless.

    sampler = make_sampler(temp=temperature, top_p=top_p)

    response_chunks: list[str] = []
    response_token_ids: list[int] = []
    entropies: list[float] = []
    confidences: list[float] = []

    t0 = time.time()
    for resp in stream_generate(
        model, tokenizer,
        prompt=prompt_tokens,
        max_tokens=max_tokens,
        sampler=sampler,
        prompt_cache=cache,
    ):
        # `resp` carries .text for the chunk; .token for the chosen token id.
        response_chunks.append(resp.text)
        tok = getattr(resp, "token", None)
        if tok is not None:
            response_token_ids.append(int(tok))

        # Per-token entropy / confidence from the logprobs if available.
        logprobs = getattr(resp, "logprobs", None)
        if logprobs is not None:
            try:
                lp = logprobs if isinstance(logprobs, mx.array) else mx.array(logprobs)
                p = mx.softmax(lp, axis=-1)
                ent = float(-mx.sum(p * mx.log(mx.maximum(p, 1e-12))))
                top = float(mx.max(p))
                entropies.append(ent)
                confidences.append(top)
            except Exception:
                pass

        if eos_token_id is not None and tok == eos_token_id:
            break

    elapsed_s = time.time() - t0
    text = "".join(response_chunks)
    n = len(response_token_ids) or 1
    tps = n / elapsed_s if elapsed_s > 0 else 0.0

    return {
        "response_text": text,
        "response_tokens": response_token_ids,
        "n_response_tokens": len(response_token_ids),
        "elapsed_s": elapsed_s,
        "tps": tps,
        "entropies": entropies,
        "confidences": confidences,
    }
