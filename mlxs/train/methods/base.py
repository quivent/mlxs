"""Method protocol — subclass this to add a fine-tuning mechanism.

Lifecycle:
  - __init__: zero args; just register defaults
  - configure(**flags): merge CLI / REPL flags into hyperparams
  - apply(session, signals): mutate session.model's LoRA weights in place,
    return a dict with at minimum {"total_delta", "extra"}.

Methods are stateful within a session (e.g. wave-prop's fire_history is
preserved across turns), so the same instance is reused turn after turn.
"""
from __future__ import annotations

from typing import Any

from ..session import TrainSession
from ..signals import TurnSignals


class Method:
    name: str = "base"
    description: str = "abstract base — do not register"
    status: str = "stub"  # "working" | "stub" | "experimental"

    # Default hyperparams; override per-subclass.
    defaults: dict[str, Any] = {}

    def __init__(self) -> None:
        # Working copy of hyperparams that configure() and the REPL can edit.
        self.hp: dict[str, Any] = dict(self.defaults)

    def configure(self, **flags: Any) -> None:
        """Merge a flag dict into self.hp, ignoring None and unknown keys."""
        for k, v in flags.items():
            if v is None:
                continue
            if k in self.hp:
                self.hp[k] = v

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        """Apply the update to session.model's LoRA params.

        Returns:
          {
            "total_delta": float,             # |Δ| summed across all params
            "per_layer_delta": list[float],   # filled in by the caller
                                              #   from before/after snapshots
            "extra": dict,                    # method-specific telemetry
            "applied": bool,                  # whether we actually wrote weights
            "skipped_reason": str | None,
          }
        """
        raise NotImplementedError

    def describe_hp(self) -> str:
        if not self.hp:
            return "(no hyperparams)"
        return "  ".join(f"{k}={v}" for k, v in self.hp.items())
