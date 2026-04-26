"""LogitLensAlign — push LoRA toward making per-layer logit-lens distributions
agree with the FINAL layer earlier in the stack.

Now WORKING (was a stub) — uses the in-process forward-pass hooks in
`mlxs.train.hooks` to capture per-layer logit-lens distributions. The
classic logit-lens result: deep models converge their next-token
distribution gradually layer-by-layer; the *layer at which they converge*
is a measure of how "decided" the model is. Pushing the LoRA so layers
converge EARLIER means the model commits to its answer sooner.

For each layer L:
    kl[L] = KL(P_L || P_final)        # captured by hooks
We push every LoRA layer with a magnitude proportional to its kl, in the
*direction* that makes the layer's lora_a/lora_b sign-aligned with itself
(i.e. weight_aligned mode by default).

This is a heuristic — convergence is a property of the residual stream,
not directly of attention weights. But it's the tractable surrogate, and
the ablation (compare with `noop` or `wave`) tells us how much it matters.
"""
from __future__ import annotations

import mlx.core as mx

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals
from .. import hooks


_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


class LogitLensAlignMethod(Method):
    name = "logit_lens_align"
    description = "push LoRA proportional to per-layer KL(P_layer || P_final)"
    status = "working"
    defaults: dict = {
        "lr": 1e-4,
        "last_n_positions": 8,           # last N tokens are the breakthrough window
        "top_k": 8,                       # not load-bearing for KL but kept for telemetry
        "apply_mode": "weight_aligned",  # "weight_aligned" | "relative"
        "kl_floor": 0.0,                 # don't push if KL is below this
        "update_q": True,
        "update_k": True,
        "update_v": True,
        "update_o": True,
    }

    def _capture(self, session: TrainSession, signals: TurnSignals):
        toks = hooks.encode_chat(
            session.tokenizer,
            system=session.system,
            prompt=signals.prompt,
            response=signals.response_text,
        )
        if len(toks) > 1024:
            toks = toks[-1024:]
        _, captures = hooks.manual_forward(
            session.model, toks,
            capture_residual=False,
            capture_logit_lens=True,
            last_n=int(self.hp["last_n_positions"]),
            top_k=int(self.hp["top_k"]),
        )
        return captures

    def _apply_layer(self, layer, d: float, mode: str) -> None:
        for proj_name in _PROJ_NAMES:
            if not self.hp.get(f"update_{proj_name[0]}", True):
                continue
            proj = getattr(layer.self_attn, proj_name, None)
            if proj is None:
                continue
            for attr in ("lora_a", "lora_b"):
                w = getattr(proj, attr, None)
                if w is None:
                    continue
                if mode == "weight_aligned":
                    new = w + d * mx.sign(w)
                elif mode == "relative":
                    new = w * (1.0 + d)
                else:
                    new = w + d
                setattr(proj, attr, new)

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        try:
            captures = self._capture(session, signals)
        except Exception as e:
            return {
                "applied": False,
                "skipped_reason": f"forward-pass capture failed: {type(e).__name__}: {e}",
                "extra": {},
            }

        kls = [c.kl_to_final for c in captures]
        if not any(k is not None for k in kls):
            return {
                "applied": False,
                "skipped_reason": "no logit-lens KL captured",
                "extra": {},
            }

        layers = session.model.model.layers
        lora_layers = set(session.lora_layer_indices())
        lr = float(self.hp["lr"])
        mode = str(self.hp["apply_mode"])
        floor = float(self.hp["kl_floor"])

        max_kl = max((k for k in kls if k is not None), default=0.0) or 1.0
        per_d: dict[int, float] = {}
        for idx in range(min(len(layers), len(kls))):
            if idx not in lora_layers:
                continue
            kl = kls[idx]
            if kl is None or kl < floor:
                continue
            # Normalize by max so lr scales the strongest layer to ±lr.
            d = lr * (kl / max_kl)
            if d == 0.0:
                continue
            per_d[idx] = d
            self._apply_layer(layers[idx], d, mode)
        mx.eval(session.model.parameters())

        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "max_kl": float(max_kl),
                "n_layers_pushed": len(per_d),
                "last_layer_entropy": (
                    captures[-1].entropy if captures and captures[-1].entropy is not None else None
                ),
            },
        }
