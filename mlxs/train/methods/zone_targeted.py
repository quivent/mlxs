"""ZoneTargeted — wave-prop, restricted to ONE neurotransmitter zone.

Runs wave normally, then reverts the LoRA on every layer NOT in the
target zone back to its pre-update state. The net effect: only the
target zone's layers move.

Useful for asking "where does the synthesis live?" — train DA-only,
ACh-only, GLU-only on the same data, compare downstream behavior. The
zones used are the V8 mapping bio_propagate.py defines (which is
70B-shape; for 1B/3B the zones cover proportional ranges of the 16 / 28
layers).

Hyperparams:
  zone        one of GLU, GABA, ACh, NE, DA  (default DA — the learning zone)
  lr / α / β / γ   wave hyperparams as usual
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals
from ..deltas import snapshot_lora


_ZONE_NAMES = ("GLU", "GABA", "ACh", "NE", "DA")


class ZoneTargetedMethod(Method):
    name = "zone_targeted"
    description = "wave-prop, restricted to one neurotransmitter zone (default DA)"
    status = "working"
    defaults: dict = {
        "zone": "DA",
        "lr": 1e-4,
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 0.5,
    }

    def _layer_indices_for_zone(self, zone_name: str, n_total: int) -> list[int]:
        """Map V8 zone definitions onto an n_total-layer model proportionally.

        bio_propagate.ZONE_DEFINITIONS uses 80-layer ranges. We rescale by
        `n_total / 80` so the zones cover proportional bands of any model.
        """
        path = Path.home() / "socratic-tuner" / "experiments"
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
        import bio_propagate  # type: ignore

        zdef = bio_propagate.ZONE_DEFINITIONS.get(zone_name)
        if zdef is None:
            return []
        ratio = n_total / 80.0
        rng = zdef["layers"]  # range object on 0..80
        lo = int(round(rng.start * ratio))
        hi = int(round(rng.stop * ratio))
        return list(range(lo, min(hi, n_total)))

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        zone_name = str(self.hp.get("zone", "DA"))
        if zone_name not in _ZONE_NAMES:
            return {
                "applied": False,
                "skipped_reason": f"zone must be one of {_ZONE_NAMES}",
                "extra": {},
            }

        cache = signals.cache
        if cache is None or len(cache) == 0:
            return {"applied": False, "skipped_reason": "no cache available", "extra": {}}

        from .wave import _propagator
        mod = _propagator()
        params = mod.BioParams(
            lr=float(self.hp["lr"]),
            alpha=float(self.hp["alpha"]),
            beta=float(self.hp["beta"]),
            gamma=float(self.hp["gamma"]),
        )
        prop = mod.BiologicalPropagator(params)

        # Snapshot LoRA, run wave, then revert layers OUTSIDE the zone.
        before = snapshot_lora(session.model)
        d, _deltas = prop.propagate(cache, apply_to_model=True, model=session.model)

        zone_layers = set(self._layer_indices_for_zone(zone_name, session.n_total_layers))
        if not zone_layers:
            # Restore everything; we did not actually target anything.
            session.model.update(_unflatten_named(before))
            mx.eval(session.model.parameters())
            return {
                "applied": False,
                "skipped_reason": f"zone {zone_name} maps to zero layers",
                "extra": {},
            }

        # Build a "kept" tree: keep wave's update on zone layers, revert others.
        layers = session.model.model.layers
        for idx in range(len(layers)):
            if idx in zone_layers:
                continue
            # Revert this layer's LoRA params from the snapshot.
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                proj = getattr(layers[idx].self_attn, proj_name, None)
                if proj is None:
                    continue
                # Find the matching keys in `before` and overwrite.
                for attr in ("lora_a", "lora_b"):
                    cur = getattr(proj, attr, None)
                    if cur is None:
                        continue
                    key = f"model.layers.{idx}.self_attn.{proj_name}.{attr}"
                    if key in before:
                        setattr(proj, attr, before[key])
        mx.eval(session.model.parameters())

        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "zone": zone_name,
                "zone_layers": sorted(zone_layers),
                "wave_total_delta_pre_revert": float(d),
            },
        }


def _unflatten_named(flat: dict):
    """tree_unflatten using mlx.utils — local import to keep top imports tight."""
    from mlx.utils import tree_unflatten
    return tree_unflatten(list(flat.items()))
