"""In-process forward-pass hooks.

The patched socratic server returns per-layer residual / rmsnorm /
logit-lens stats over HTTP. To do *training* with those signals we need
them in-process — and the model-layer __call__ on mlx Modules is on the
class, not the instance, so naive instance-level monkey-patching doesn't
intercept call syntax.

The approach taken here is the cleanest one for our purposes: we run a
*manual* forward pass that walks `model.model.layers` ourselves, capturing
each layer's residual stream output (`h`) and (optionally) the lm_head
view of that residual (the logit-lens distribution). The captured tensors
are summarized into per-layer stats so we don't carry full activations.

Two captures supported:

    capture_residual(model, input_ids)
        runs forward, returns dict per layer with mean_abs / max_abs /
        std / norm of the residual stream after that layer

    capture_logit_lens(model, input_ids, *, last_n=8, top_k=8)
        runs forward, returns per layer: top-k token ids and their probs
        on the LAST `last_n` positions (we only need the breakthrough
        moment, not every position) — and the KL divergence to the final
        layer's distribution

Both walk the same forward exactly once when called together via
`capture_both`.

This is heavier than reading the live KV cache (which BiologicalPropagator
uses) — we re-encode the prompt+response — but it's unambiguous and
matches what the server emits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np


@dataclass
class LayerCapture:
    layer_idx: int
    # Residual stats
    residual_mean_abs: float = 0.0
    residual_max_abs: float = 0.0
    residual_std: float = 0.0
    residual_norm: float = 0.0
    # Logit-lens stats (None if not requested)
    top_token_ids: list[int] = field(default_factory=list)
    top_token_probs: list[float] = field(default_factory=list)
    kl_to_final: float | None = None
    entropy: float | None = None


def _stats_of(h: mx.array) -> tuple[float, float, float, float]:
    """(mean_abs, max_abs, std, norm) of a [batch, seq, dim] tensor."""
    abs_h = mx.abs(h)
    return (
        float(mx.mean(abs_h)),
        float(mx.max(abs_h)),
        float(mx.std(h)),
        float(mx.linalg.norm(h.flatten())),
    )


def manual_forward(
    model,
    input_ids: list[int] | mx.array,
    *,
    capture_residual: bool = True,
    capture_logit_lens: bool = False,
    last_n: int = 8,
    top_k: int = 8,
) -> tuple[mx.array, list[LayerCapture]]:
    """Run a forward pass on `input_ids`, capturing per-layer stats.

    Returns (final_logits, [LayerCapture per layer]).

    NOTE: this does NOT use the kv-cache — it re-encodes the full input.
    For long prompts on 70B that's expensive. It IS the right thing for
    capturing per-layer signals that the LIVE cache hides.
    """
    if not isinstance(input_ids, mx.array):
        input_ids = mx.array(input_ids)
    if input_ids.ndim == 1:
        input_ids = input_ids[None]  # add batch dim

    # 1. Embedding
    h = model.model.embed_tokens(input_ids)

    # 2. Walk the layers, capture
    layers = model.model.layers
    n_layers = len(layers)
    captures: list[LayerCapture] = [LayerCapture(layer_idx=i) for i in range(n_layers)]

    # If logit-lens is requested, we need the lm_head and a final reference.
    # We compute the FINAL layer's distribution first by running the whole pass,
    # then do a second pass capturing per-layer logit-lens vs that final.
    # Simpler: do ONE pass, save residuals, then post-hoc compute lens.

    # Forward — without cache, no mask building (greedy non-causal would be wrong;
    # we DO need the causal mask).
    seq_len = h.shape[1]
    mask = _causal_mask(seq_len, h.dtype)

    layer_outputs: list[mx.array] = []
    for i, layer in enumerate(layers):
        h = layer(h, mask=mask, cache=None)
        if capture_residual:
            ma, mx_, sd, nm = _stats_of(h)
            captures[i].residual_mean_abs = ma
            captures[i].residual_max_abs = mx_
            captures[i].residual_std = sd
            captures[i].residual_norm = nm
        if capture_logit_lens:
            layer_outputs.append(h)

    # 3. Final norm + lm_head
    final = model.model.norm(h)
    final_logits = model.lm_head(final) if hasattr(model, "lm_head") else model.model.embed_tokens.as_linear(final)
    mx.eval(final_logits)

    # 4. Logit-lens post-hoc
    if capture_logit_lens and layer_outputs:
        lm_head = (model.lm_head if hasattr(model, "lm_head")
                   else model.model.embed_tokens.as_linear)
        # Only the last `last_n` positions matter — that's the breakthrough window.
        slice_lo = max(0, seq_len - last_n)
        final_slice = final_logits[:, slice_lo:, :]
        final_probs = mx.softmax(final_slice, axis=-1)
        final_log = mx.log(mx.maximum(final_probs, 1e-12))

        for i, h_i in enumerate(layer_outputs):
            try:
                # Skip the norm — classic logit-lens does NOT renormalize.
                logits_i = lm_head(h_i)
                logits_slice = logits_i[:, slice_lo:, :]
                probs = mx.softmax(logits_slice, axis=-1)
                # Top-k on the last position
                last_pos = probs[0, -1, :]
                k = min(int(top_k), int(last_pos.shape[0]))
                top_idx = mx.argsort(last_pos)[-k:][::-1]
                top_probs = mx.take(last_pos, top_idx)
                captures[i].top_token_ids = [int(t) for t in np.array(top_idx)]
                captures[i].top_token_probs = [float(p) for p in np.array(top_probs)]
                # KL to final, averaged over last_n positions
                # KL(P_layer || P_final) = sum P_layer * (log P_layer - log P_final)
                log_layer = mx.log(mx.maximum(probs, 1e-12))
                kl = mx.mean(mx.sum(probs * (log_layer - final_log), axis=-1))
                captures[i].kl_to_final = float(kl)
                # Entropy of layer i's last-pos distribution
                ent = float(-mx.sum(last_pos * mx.log(mx.maximum(last_pos, 1e-12))))
                captures[i].entropy = ent
            except Exception:
                pass

    return final_logits, captures


def _causal_mask(seq_len: int, dtype) -> mx.array:
    """Standard upper-triangular causal mask."""
    if seq_len <= 1:
        return None  # no mask needed
    inds = mx.arange(seq_len)
    mask = inds[:, None] < inds[None, :]
    return mask.astype(dtype) * -1e9


def post_norm_residual_compat(model, input_ids) -> mx.array:
    """Forward pass to the post-norm residual stream. Compatible alias used
    by `eval_modes` so it doesn't have to know about manual_forward's
    full signature (we only want the residual)."""
    if not isinstance(input_ids, mx.array):
        input_ids = mx.array(input_ids)
    if input_ids.ndim == 1:
        input_ids = input_ids[None]
    h = model.model.embed_tokens(input_ids)
    seq_len = h.shape[1]
    mask = _causal_mask(seq_len, h.dtype)
    for layer in model.model.layers:
        h = layer(h, mask=mask, cache=None)
    h = model.model.norm(h)
    return h


def encode_chat(tokenizer, *, system: str | None, prompt: str, response: str) -> list[int]:
    """Build (system?+user+assistant) tokens from a chat-template tokenizer."""
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs += [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    return tokenizer.encode(text, add_special_tokens=False)
