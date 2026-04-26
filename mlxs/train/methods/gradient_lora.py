"""GradientLoRA — proper next-token cross-entropy gradient on the response.

The *standard* you compare wave/hebbian against. Without this baseline the
"non-standard methods are doing something" claim has no contrast point.

What it does, per turn:
  1. Re-encode (prompt + response) as one sequence using the chat template.
  2. Forward pass on inputs[:-1], targets shifted by 1.
  3. Cross-entropy loss masked to the response tokens only (mask_prompt-style).
  4. AdamW step on the LoRA params with current `lr`.

The optimizer is created on first apply and reused across turns (so AdamW
moments accumulate — that's a feature, not a bug; turn-to-turn it
converges, exactly like a normal training loop).
"""
from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


class GradientLoRAMethod(Method):
    name = "gradient_lora"
    description = "AdamW step on response cross-entropy (the baseline)"
    status = "working"
    defaults: dict = {
        "lr": 1e-4,
        "weight_decay": 0.0,
        "beta1": 0.9,
        "beta2": 0.999,
        "max_seq_len": 1024,     # truncate (prompt+response) longer than this
    }

    def __init__(self) -> None:
        super().__init__()
        self._optimizer = None
        self._optimizer_built_for_lr: float | None = None

    def _ensure_optimizer(self):
        import mlx.optimizers as optim
        # Rebuild if lr changed since last build.
        if self._optimizer is None or self._optimizer_built_for_lr != self.hp["lr"]:
            self._optimizer = optim.AdamW(
                learning_rate=self.hp["lr"],
                betas=(self.hp["beta1"], self.hp["beta2"]),
                weight_decay=self.hp["weight_decay"],
            )
            self._optimizer_built_for_lr = self.hp["lr"]

    def _build_io(self, session: TrainSession, signals: TurnSignals):
        tok = session.tokenizer
        # Full sequence: user prompt + assistant response (no generation prompt).
        full_msgs = [
            {"role": "user", "content": signals.prompt},
            {"role": "assistant", "content": signals.response_text},
        ]
        full_text = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        full_tokens = tok.encode(full_text, add_special_tokens=False)

        # Prompt-only sequence: user prompt + (empty assistant header).
        # This tells us where the response begins in the full sequence.
        prompt_msgs = [{"role": "user", "content": signals.prompt}]
        prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        prompt_tokens = tok.encode(prompt_text, add_special_tokens=False)

        n_prompt = len(prompt_tokens)
        n_full = len(full_tokens)

        # Truncate from the LEFT if too long — keep the response intact.
        max_seq = int(self.hp["max_seq_len"])
        if n_full > max_seq:
            drop = n_full - max_seq
            full_tokens = full_tokens[drop:]
            n_prompt = max(1, n_prompt - drop)
            n_full = len(full_tokens)

        if n_prompt >= n_full:
            return None  # no response tokens to learn from

        inputs = mx.array(full_tokens[:-1])[None]            # [1, n_full-1]
        targets = mx.array(full_tokens[1:])[None]            # [1, n_full-1]
        # Loss mask: 0 on prompt positions, 1 on response positions.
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
        self._ensure_optimizer()

        def loss_fn(model, inp, tgt, m):
            logits = model(inp)
            ce = nn.losses.cross_entropy(logits[0], tgt[0], reduction="none")
            denom = mx.maximum(mx.sum(m), 1e-8)
            return mx.sum(ce * m) / denom

        loss_and_grad = nn.value_and_grad(session.model, loss_fn)
        loss, grads = loss_and_grad(session.model, inputs, targets, mask)
        self._optimizer.update(session.model, grads)
        mx.eval(session.model.parameters(), self._optimizer.state)

        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "loss": float(loss),
                "n_response_tokens_loss": int(n_resp_pos),
                "lr": self.hp["lr"],
            },
        }
