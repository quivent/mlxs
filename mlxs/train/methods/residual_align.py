"""ResidualAlign — push LoRA toward making per-layer residuals match a goal.

Now WORKING (was a stub) — uses the in-process forward-pass hooks in
`mlxs.train.hooks` to capture residual stats per layer on the
(prompt+response) sequence. Compares each layer's residual norm against
a moving "goal" (EMA of past *high-quality* turns' residual norms — see
the gating logic) and pushes the layer's LoRA proportional to the
difference.

Quality-gate: by default we update the EMA only when this turn was
itself a "good" turn (metacog_n ≥ 2). That stops bad turns from poisoning
the goal. The actual update on the LoRA happens every turn — only the
TARGET drifts based on success.

Update rule:
    diff[L]    = goal_norm[L] - current_norm[L]
    push[L]    = lr * sign(diff[L])      (apply_mode = "weight_aligned")

The sign-of-difference push is the safest variant: we know the *direction*
the layer needs to move (toward the goal norm), and let `lr` size the step.
"""
from __future__ import annotations

import mlx.core as mx

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals
from .. import hooks


_ZONE_NAMES = ("GLU", "GABA", "ACh", "NE", "DA")
_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


# Per-method state on the session (so the EMA persists across turns).
_EMA_KEY = "_residual_align_ema"


def _ema_state(session: TrainSession) -> dict:
    state = getattr(session, _EMA_KEY, None)
    if state is None:
        state = {"goal_norm": None, "n_updates": 0}
        setattr(session, _EMA_KEY, state)
    return state


class ResidualAlignMethod(Method):
    name = "residual_align"
    description = "push LoRA toward EMA-of-good-turns per-layer residual norm"
    status = "working"
    defaults: dict = {
        "lr": 1e-4,
        "ema_decay": 0.9,
        "good_turn_metacog_min": 2,    # below this, don't refresh the goal
        "apply_mode": "weight_aligned", # "weight_aligned" | "relative"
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
        # 70B forward over hundreds of tokens is heavy — clamp.
        if len(toks) > 1024:
            toks = toks[-1024:]
        _, captures = hooks.manual_forward(
            session.model, toks,
            capture_residual=True, capture_logit_lens=False,
        )
        return captures

    def _update_goal(self, state: dict, captures: list, n_total: int) -> None:
        norms = [c.residual_norm for c in captures]
        # Pad/truncate to n_total just in case.
        if len(norms) < n_total:
            norms = norms + [0.0] * (n_total - len(norms))
        norms = norms[:n_total]
        if state["goal_norm"] is None:
            state["goal_norm"] = norms
        else:
            decay = float(self.hp["ema_decay"])
            state["goal_norm"] = [
                decay * g + (1 - decay) * n
                for g, n in zip(state["goal_norm"], norms)
            ]
        state["n_updates"] += 1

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

        state = _ema_state(session)

        # Refresh goal only on good turns.
        good_min = int(self.hp["good_turn_metacog_min"])
        was_good = signals.metacog_n >= good_min
        if was_good:
            self._update_goal(state, captures, session.n_total_layers)

        if state["goal_norm"] is None:
            return {
                "applied": False,
                "skipped_reason": "no goal yet — need at least one 'good' turn (metacog_n ≥ "
                                  f"{good_min}) to seed EMA",
                "extra": {"this_turn_norms": [c.residual_norm for c in captures]},
            }

        # Compute push: sign(goal - current) per layer
        layers = session.model.model.layers
        lora_layers = set(session.lora_layer_indices())
        lr = float(self.hp["lr"])
        mode = str(self.hp["apply_mode"])

        per_diff: dict[int, float] = {}
        for idx in range(min(len(layers), len(captures), len(state["goal_norm"]))):
            if idx not in lora_layers:
                continue
            cur = captures[idx].residual_norm
            goal = state["goal_norm"][idx]
            diff = goal - cur
            d = lr * (1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0))
            if d == 0.0:
                continue
            per_diff[idx] = d
            self._apply_layer(layers[idx], d, mode)
        mx.eval(session.model.parameters())

        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "good_turn": was_good,
                "ema_n_updates": state["n_updates"],
                "n_layers_pushed": len(per_diff),
                "max_diff": max((abs(state["goal_norm"][i] - captures[i].residual_norm)
                                 for i in range(min(len(captures), len(state["goal_norm"])))), default=0.0),
            },
        }
