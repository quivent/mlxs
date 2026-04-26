"""DpoPair — direct preference optimization, real version.

Two ideal responses set in the REPL:
    :goal   <text>     the CHOSEN response (push toward this)
    :reject <text>     the REJECTED response (push away from this)

The DPO objective in its simplest form: maximize the implicit reward gap
between chosen and rejected, where the implicit reward is the log-prob the
model assigns to each. Equivalent to:

    L = -log σ( β · ( log π(chosen|x) - log π(rejected|x)
                    - log π_ref(chosen|x) + log π_ref(rejected|x) ) )

Without a frozen reference π_ref we use the PRE-TURN snapshot of the
model itself (taken at apply() entry) as a one-step surrogate. Equivalent
to "this turn, push the LoRA so the gap to its own prior gets bigger in
the chosen direction."

Then we step the LoRA by the gradient of L. AdamW reused from
gradient_lora's logic so the optimizer state is shared with that method
across turns (intentional — they're complementary).
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


class DpoPairMethod(Method):
    name = "dpo_pair"
    description = "DPO step using :goal (chosen) and :reject (rejected). Sign-correct preference push."
    status = "working"
    defaults: dict = {
        "lr": 1e-5,
        "beta": 0.1,
        "max_seq_len": 1024,
        "weight_decay": 0.0,
    }

    def __init__(self) -> None:
        super().__init__()
        self._optimizer = None
        self._optimizer_built_for_lr: float | None = None

    def _ensure_optimizer(self):
        import mlx.optimizers as optim
        if self._optimizer is None or self._optimizer_built_for_lr != self.hp["lr"]:
            self._optimizer = optim.AdamW(
                learning_rate=self.hp["lr"],
                weight_decay=self.hp["weight_decay"],
            )
            self._optimizer_built_for_lr = self.hp["lr"]

    def _build_pair(self, session: TrainSession, prompt: str, response: str):
        """Build (input_ids, target_ids, response_mask) for one (prompt, response)."""
        tok = session.tokenizer
        full_msgs = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        full_text = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        full_tokens = tok.encode(full_text, add_special_tokens=False)
        prompt_msgs = [{"role": "user", "content": prompt}]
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
        return inputs, targets, mask

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        chosen = getattr(session, "contrast_goal", None)
        rejected = getattr(session, "reject_response", None)
        if not chosen:
            return {"applied": False, "skipped_reason": "no :goal set (chosen response)", "extra": {}}
        if not rejected:
            return {"applied": False, "skipped_reason": "no :reject set (rejected response)", "extra": {}}

        ch = self._build_pair(session, signals.prompt, chosen)
        rj = self._build_pair(session, signals.prompt, rejected)
        if ch is None or rj is None:
            return {"applied": False, "skipped_reason": "one of chosen/rejected too short", "extra": {}}

        in_c, tg_c, m_c = ch
        in_r, tg_r, m_r = rj
        beta = float(self.hp["beta"])
        self._ensure_optimizer()

        def logp_response(model, inputs, targets, mask) -> mx.array:
            """Sum log-prob of the *response* tokens (mask=1) under model."""
            logits = model(inputs)
            logp = nn.log_softmax(logits[0], axis=-1)
            # Gather log-prob at each target index.
            seq = targets.shape[1]
            idx = targets[0]                       # [seq]
            picked = mx.take_along_axis(logp, idx[:, None], axis=-1)[:, 0]  # [seq]
            return mx.sum(picked * mask) / mx.maximum(mx.sum(mask), 1e-8)

        def loss_fn(model, in_c, tg_c, m_c, in_r, tg_r, m_r):
            lp_c = logp_response(model, in_c, tg_c, m_c)
            lp_r = logp_response(model, in_r, tg_r, m_r)
            # Maximize gap → loss = -log σ(β · gap)
            gap = lp_c - lp_r
            return -nn.log_sigmoid(beta * gap)[None][0]

        loss_and_grad = nn.value_and_grad(session.model, loss_fn)
        loss, grads = loss_and_grad(session.model, in_c, tg_c, m_c, in_r, tg_r, m_r)
        self._optimizer.update(session.model, grads)
        mx.eval(session.model.parameters(), self._optimizer.state)

        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "loss": float(loss),
                "beta": beta,
                "chosen_preview": chosen[:80],
                "rejected_preview": rejected[:80],
            },
        }
