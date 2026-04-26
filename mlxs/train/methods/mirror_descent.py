"""MirrorDescent — Adagrad-style per-weight adaptive LR. The principled fix
to wave's LR-window collapse.

The original collapse: a single scalar `d` was broadcast across the whole
LoRA tensor. There was no signal-to-weight alignment, so the LR that was
"right" for the median weight was either too small for sparse important
weights or destroyed everything. Mirror descent fixes this by giving each
weight its own effective LR proportional to its own gradient history:

    g[w]  = ∂loss/∂w                      (response cross-entropy gradient)
    G[w] += g[w]^2                         (running sum of squared gradients)
    eff_lr[w] = base_lr / sqrt(G[w] + eps)
    w ← w - eff_lr[w] · sign(g[w])

The sign of the gradient supplies direction; the magnitude is decided by
how confident we are in this weight (Adagrad: weights with consistent
gradient signal get smaller LR over time, dithery weights get larger).

This is the right rule when you want to commit to a direction but not
overcommit on any one weight — exactly the "what does normalized look
like?" question the user asked.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


class MirrorDescentMethod(Method):
    name = "mirror_descent"
    description = "Adagrad-style sign(grad) step with per-weight adaptive LR (THE LR-window fix)"
    status = "working"
    defaults: dict = {
        "lr": 1e-3,           # base lr — bigger than wave's because adaptive
        "eps": 1e-8,
        "max_seq_len": 1024,
        "use_sign": True,     # if False, use raw gradient magnitude instead of sign
    }

    def __init__(self) -> None:
        super().__init__()
        # Per-parameter running sum of g^2.
        self._grad_sq: dict[str, mx.array] = {}

    def _build_io(self, session: TrainSession, signals: TurnSignals):
        tok = session.tokenizer
        full_msgs = [
            {"role": "user", "content": signals.prompt},
            {"role": "assistant", "content": signals.response_text},
        ]
        full_text = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        full_tokens = tok.encode(full_text, add_special_tokens=False)
        prompt_msgs = [{"role": "user", "content": signals.prompt}]
        prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        prompt_tokens = tok.encode(prompt_text, add_special_tokens=False)
        n_prompt = len(prompt_tokens)
        n_full = len(full_tokens)
        max_seq = int(self.hp["max_seq_len"])
        if n_full > max_seq:
            drop = n_full - max_seq
            full_tokens = full_tokens[drop:]
            n_prompt = max(1, n_prompt - drop)
            n_full = len(full_tokens)
        if n_prompt >= n_full:
            return None
        inputs = mx.array(full_tokens[:-1])[None]
        targets = mx.array(full_tokens[1:])[None]
        seq = n_full - 1
        n_resp_pos = seq - (n_prompt - 1)
        mask = mx.concatenate([
            mx.zeros(max(0, n_prompt - 1)),
            mx.ones(n_resp_pos),
        ])
        return inputs, targets, mask, n_resp_pos

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        if not signals.response_text.strip():
            return {"applied": False, "skipped_reason": "empty response", "extra": {}}
        io = self._build_io(session, signals)
        if io is None:
            return {"applied": False, "skipped_reason": "no response tokens", "extra": {}}
        inputs, targets, mask, n_resp_pos = io

        def loss_fn(model, inp, tgt, m):
            logits = model(inp)
            ce = nn.losses.cross_entropy(logits[0], tgt[0], reduction="none")
            return mx.sum(ce * m) / mx.maximum(mx.sum(m), 1e-8)

        loss_and_grad = nn.value_and_grad(session.model, loss_fn)
        loss, grads = loss_and_grad(session.model, inputs, targets, mask)
        mx.eval(loss, grads)

        # Walk the grad tree and apply Adagrad-style update directly to
        # session.model's trainable params.
        from mlx.utils import tree_flatten
        flat_grads = dict(tree_flatten(grads))
        lr = float(self.hp["lr"])
        eps = float(self.hp["eps"])
        use_sign = bool(self.hp["use_sign"])

        n_updated = 0
        max_step = 0.0
        # Walk model params in sync with grads — the keys match.
        for name, g in flat_grads.items():
            if g is None:
                continue
            # Update running G
            g_sq = self._grad_sq.get(name)
            self._grad_sq[name] = g * g if g_sq is None else g_sq + g * g
            G = self._grad_sq[name]
            # Effective per-weight step
            step_dir = mx.sign(g) if use_sign else g
            step = lr * step_dir / mx.sqrt(G + eps)
            # Walk to the param and subtract.
            param = _resolve_param(session.model, name)
            if param is None:
                continue
            new = param - step
            _set_param(session.model, name, new)
            n_updated += 1
            try:
                m = float(mx.max(mx.abs(step)))
                if m > max_step:
                    max_step = m
            except Exception:
                pass
        mx.eval(session.model.parameters())

        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "loss": float(loss),
                "n_response_tokens_loss": int(n_resp_pos),
                "n_params_updated": n_updated,
                "max_step": max_step,
                "use_sign": use_sign,
            },
        }


def _resolve_param(model, dotted_name: str):
    """Walk model.<dotted_name> and return the leaf array, or None."""
    obj = model
    parts = dotted_name.split(".")
    for p in parts:
        if hasattr(obj, p):
            obj = getattr(obj, p)
        elif isinstance(obj, list) or isinstance(obj, tuple):
            try:
                obj = obj[int(p)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return obj if isinstance(obj, mx.array) else None


def _set_param(model, dotted_name: str, value: mx.array) -> None:
    """Walk to the parent and setattr the leaf."""
    parts = dotted_name.split(".")
    obj = model
    for p in parts[:-1]:
        if hasattr(obj, p):
            obj = getattr(obj, p)
        elif isinstance(obj, (list, tuple)):
            try:
                obj = obj[int(p)]
            except (ValueError, IndexError):
                return
        else:
            return
    leaf = parts[-1]
    if hasattr(obj, leaf):
        setattr(obj, leaf, value)
