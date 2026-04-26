"""FiringThreshold — wave-without-connectivity. Per-layer firing only.

Strips the connectivity matrix `C` out of wave-propagation. The update
becomes purely:

    delta[j] = f(fire[j]) * g[j] * lr

where `f` is the firing transform (threshold, sigmoid sharpness, max
saturation) and `g` is the per-zone gain. There is no cross-layer wave
— each layer pushes itself in proportion to its own activity at the
breakthrough token, independent of what other layers are doing.

Why this matters as a comparison point: if firing_threshold and wave
produce similar Δ patterns on the same prompts, the connectivity matrix
is doing little of the work, and zone-targeted activity is doing most
of it. If they differ a lot, the cross-layer wave IS load-bearing. We
need this control to know which.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


class FiringThresholdMethod(Method):
    name = "firing_threshold"
    description = "per-layer firing × zone-gain × lr (NO connectivity wave)"
    status = "working"
    defaults: dict = {
        "lr": 1e-4,
        "threshold": 0.01,
        "sharpness": 10.0,
        "max_fire": 1.0,
        "use_zone_gains": True,
    }

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        cache = signals.cache
        if cache is None or len(cache) == 0:
            return {"applied": False, "skipped_reason": "no cache available", "extra": {}}

        path = Path.home() / "socratic-tuner" / "experiments"
        if not path.exists():
            return {"applied": False, "skipped_reason": f"requires {path}", "extra": {}}
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
        import bio_propagate  # type: ignore

        # Raw firing per layer (mean |V| across the cached positions per layer).
        raw = bio_propagate.compute_raw_firing(cache, unit_type="layer")
        fire = bio_propagate.firing_transform(
            raw,
            threshold=float(self.hp["threshold"]),
            sharpness=float(self.hp["sharpness"]),
            max_fire=float(self.hp["max_fire"]),
        )

        n_units = int(fire.shape[0])
        if self.hp["use_zone_gains"]:
            gains = bio_propagate.compute_zone_gains(
                n_units,
                bio_propagate.DEFAULT_ZONE_GAINS,
                unit_type="layer",
            )
            deltas = fire * gains
        else:
            deltas = fire

        deltas = deltas * float(self.hp["lr"])
        mx.eval(deltas)
        deltas_np = np.array(deltas)

        # Apply: scalar-add to every q/k/v/o lora_a and lora_b on each layer.
        # Same shape as BiologicalPropagator._apply_deltas_to_model — preserves
        # the comparison point. (Fixing the per-weight-broadcast issue is a
        # separate tuning task.)
        layers = session.model.model.layers
        for idx, d in enumerate(deltas_np):
            if idx >= len(layers):
                break
            d_f = float(d)
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                proj = getattr(layers[idx].self_attn, proj_name, None)
                if proj is not None and hasattr(proj, "lora_a"):
                    proj.lora_a = proj.lora_a + d_f
                    proj.lora_b = proj.lora_b + d_f
        mx.eval(session.model.parameters())

        total = float(np.sum(np.abs(deltas_np)))
        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "total_delta_unit": total,
                "max_layer_delta": float(np.max(np.abs(deltas_np))),
                "n_units": n_units,
            },
        }
