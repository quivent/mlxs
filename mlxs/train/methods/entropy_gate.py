"""EntropyGate — wraps another method, fires only on high-entropy turns.

Composable over any other method. The principle: the model is most
"learnable" at moments of uncertainty — high entropy / low confidence.
A confident, low-entropy response on a basic factual question is not
where you want to push the weights. Gate the underlying method on
those signals.

Hyperparams:
  wrapped_method        which registered method to delegate to
  entropy_threshold     average per-token entropy must exceed this (nats)
  confidence_threshold  AND average top-prob must be BELOW this (probability)
  ALL conditions must hold for the gate to fire. Set either to None to
  ignore that condition.

Examples:
  :method entropy_gate
  :hp wrapped_method gradient_lora
  :hp entropy_threshold 1.5
  :hp confidence_threshold 0.6
"""
from __future__ import annotations

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


class EntropyGateMethod(Method):
    name = "entropy_gate"
    description = "fire wrapped_method only at high-entropy turns (composable)"
    status = "working"
    defaults: dict = {
        "wrapped_method": "wave",
        "entropy_threshold": 1.5,        # nats; None disables this gate
        "confidence_threshold": 0.7,     # probability; None disables this gate
    }

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        ents = signals.entropies
        confs = signals.confidences
        if not ents or not confs:
            return {
                "applied": False,
                "skipped_reason": "no per-token entropy/confidence available",
                "extra": {},
            }

        ent_avg = sum(ents) / len(ents)
        conf_avg = sum(confs) / len(confs)
        ent_thr = self.hp.get("entropy_threshold")
        conf_thr = self.hp.get("confidence_threshold")

        if ent_thr is not None and ent_avg < float(ent_thr):
            return {
                "applied": False,
                "skipped_reason": f"entropy_avg={ent_avg:.3f} < threshold={ent_thr}",
                "extra": {"entropy_avg": ent_avg, "confidence_avg": conf_avg},
            }
        if conf_thr is not None and conf_avg > float(conf_thr):
            return {
                "applied": False,
                "skipped_reason": f"confidence_avg={conf_avg:.3f} > threshold={conf_thr}",
                "extra": {"entropy_avg": ent_avg, "confidence_avg": conf_avg},
            }

        # Gate fires — delegate to wrapped method.
        from . import has_method, get_method
        wname = self.hp.get("wrapped_method") or "wave"
        if not has_method(wname):
            return {
                "applied": False,
                "skipped_reason": f"wrapped_method {wname!r} is not registered",
                "extra": {"entropy_avg": ent_avg, "confidence_avg": conf_avg},
            }
        if wname == self.name:
            return {
                "applied": False,
                "skipped_reason": "cannot wrap self",
                "extra": {},
            }

        wrapped = get_method(wname)
        result = wrapped.apply(session, signals)
        # Tag the result so caller can see the gate fired.
        extra = dict(result.get("extra") or {})
        extra.update({
            "gate_fired": True,
            "wrapped_method": wname,
            "entropy_avg": ent_avg,
            "confidence_avg": conf_avg,
        })
        result["extra"] = extra
        return result
