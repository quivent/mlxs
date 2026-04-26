"""ContrastPair — train toward a user-supplied IDEAL response.

Per-turn:
  1. The user has set an ideal response via `:goal <text>` in the REPL
     (stored on `session.contrast_goal`).
  2. Encode (prompt + goal) into a fresh cache.
  3. Run wave-prop on that cache.

Why this is "contrast pair" rather than just "imitation":
  - The model produced its actual response (in `signals.response_text`).
  - The user's `:goal` is the contrast point.
  - Pushing the LoRA toward the goal-response cache, with the actual-
    response in plain view, IS the pair: human-readable A/B, no DPO
    machinery needed for v0.

A future "true DPO" variant would push toward goal AND away from actual;
that needs a sign-flipped propagation, which is on the tuning agenda.
"""
from __future__ import annotations

import mlx.core as mx

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


class ContrastPairMethod(Method):
    name = "contrast_pair"
    description = "wave-prop toward :goal IDEAL (actual response is the contrast)"
    status = "working"  # works when :goal is set; otherwise skips with a clear reason
    defaults: dict = {
        "lr": 1e-4,
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 0.5,
    }

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        goal = getattr(session, "contrast_goal", None)
        if not goal:
            return {
                "applied": False,
                "skipped_reason": "no :goal set — type ':goal <ideal response>' first",
                "extra": {},
            }

        from mlx_lm.models.cache import make_prompt_cache
        tok = session.tokenizer
        msgs = []
        if session.system:
            msgs.append({"role": "system", "content": session.system})
        msgs += [
            {"role": "user", "content": signals.prompt},
            {"role": "assistant", "content": goal},
        ]
        full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        full_tokens = tok.encode(full_text, add_special_tokens=False)

        cache = make_prompt_cache(session.model)
        _ = session.model(mx.array([full_tokens]), cache=cache)
        mx.eval(cache)

        from .wave import _propagator
        mod = _propagator()
        params = mod.BioParams(
            lr=float(self.hp["lr"]),
            alpha=float(self.hp["alpha"]),
            beta=float(self.hp["beta"]),
            gamma=float(self.hp["gamma"]),
        )
        prop = mod.BiologicalPropagator(params)
        d, deltas = prop.propagate(cache, apply_to_model=True, model=session.model)
        analysis = {}
        try:
            analysis = prop.analyze(deltas)
            analysis.pop("zone_stats", None)
        except Exception as e:
            analysis = {"analyze_error": str(e)}

        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "goal_preview": goal[:120],
                "actual_preview": signals.response_text[:120],
                "propagator_total_delta": float(d),
                "top_layers": analysis.get("top_layers"),
            },
        }
