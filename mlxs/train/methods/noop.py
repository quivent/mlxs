"""NoOp — does nothing. The point: prove the loop runs end-to-end.

Use this to verify generate → signals → "apply" → Δ-snapshot → save all
work, with no risk of breaking the model. The Δ table will show 0.000
across every layer.
"""
from __future__ import annotations

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


class NoOpMethod(Method):
    name = "noop"
    description = "no weight update — sanity check the loop"
    status = "working"
    defaults: dict = {}

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {},
        }
