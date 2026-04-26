"""SocraticMarker — gate-then-delegate. Wave-prop, but only on metacog turns.

The previous Hofstadter's `socratic_reverse_map.py` used this exact gate:
content-based metacognition recognition (the model literally said "I was
generating", "plausible-sounding", "i didn't actually") above a threshold,
combined with a minimum response length.

Now WORKING — when the gate fires, this method delegates to wave with its
own configured wave hyperparams. When the gate doesn't fire, it skips
cleanly with a clear reason. The signal is the SAME signal `signals.metacog_n`
already carries; this method just mediates.

Composes nicely with `entropy_gate` (which gates on uncertainty rather
than content): use `entropy_gate(socratic_marker)` to require BOTH high
entropy AND a metacog confession before pushing.
"""
from __future__ import annotations

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


class SocraticMarkerMethod(Method):
    name = "socratic_marker"
    description = "wave-prop, fires only on metacog turns (≥ threshold markers + min length)"
    status = "working"
    defaults: dict = {
        "metacog_threshold": 2,
        "min_response_chars": 80,
        # wave hyperparams used when the gate fires:
        "lr": 1e-4,
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 0.5,
        "apply_mode": "scalar_add",  # forwarded to wave
    }

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        if signals.metacog_n < int(self.hp["metacog_threshold"]):
            return {
                "applied": False,
                "skipped_reason": (
                    f"metacog_score={signals.metacog_n} < "
                    f"threshold={self.hp['metacog_threshold']}"
                ),
                "extra": {"hits": signals.metacog_hits},
            }
        if len(signals.response_text) < int(self.hp["min_response_chars"]):
            return {
                "applied": False,
                "skipped_reason": "response too short",
                "extra": {"len": len(signals.response_text)},
            }

        # Gate fires — delegate to wave with our hyperparams.
        from . import get_method
        wave = get_method("wave")
        # Snapshot wave's hp, set to ours, run, restore.
        prior_hp = dict(wave.hp)
        try:
            for k in ("lr", "alpha", "beta", "gamma", "apply_mode"):
                if k in wave.hp:
                    wave.hp[k] = self.hp[k]
            result = wave.apply(session, signals)
        finally:
            for k, v in prior_hp.items():
                wave.hp[k] = v

        extra = dict(result.get("extra") or {})
        extra.update({
            "gate_fired": True,
            "metacog_n": signals.metacog_n,
            "metacog_hits": signals.metacog_hits,
        })
        result["extra"] = extra
        return result
