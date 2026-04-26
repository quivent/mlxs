"""Wave — Hebbian wave-propagation against the live KV cache.

Wraps `BiologicalPropagator` from `~/socratic-tuner/experiments/bio_propagate.py`.
Reads the cache after generation, computes per-layer deltas via:

    delta[j] = sum_i(C[i,j] * f(fire[i])) * g[j] * lr
    C = α·VV + β·KK + γ·KV  (with optional distance decay)
    g = neurotransmitter zone gain per layer

Then applies that per-layer delta scalar to the LoRA weights according to
`apply_mode` (see below). This wrapper does NOT use the propagator's
built-in scalar-broadcast applier — it computes deltas with
`apply_to_model=False` and applies them ourselves so all three modes are
selectable at runtime.

apply_mode (THIS is the option that addresses the LR-window collapse):
  "scalar_add"     legacy:  W ← W + d                 (the v4-grid mode; broadcasts a scalar
                            across the whole tensor — this is the "no signal-to-weight
                            alignment" mode that destroyed coherence at LR ≥ 1e-3 on 1B)
  "relative"       SAFER:    W ← W · (1 + d)          (per-element multiplicative, sign-
                            preserving; LR is interpretable as a *fraction* of |w|)
  "weight_aligned" GENTLE:   W ← W + d · sign(W)      (push each weight by ±d in its own
                            direction; doesn't destroy zero-init weights but also can't
                            move them off zero — pair with `lora_init_eps` if needed)

Per-zone learning rates: if any of `glu_lr / gaba_lr / ach_lr / ne_lr / da_lr`
is set (not None), it overrides `lr` for that zone's layers. Lets you do
"DA-only learning" by setting da_lr=1e-3 and the rest to 0.

Layer band: `layer_band_lo` / `layer_band_hi` clip the layers we touch
(half-open [lo, hi)). Default None → all LoRA layers.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


_ZONE_NAMES = ("GLU", "GABA", "ACh", "NE", "DA")
_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


# Lazy-import the propagator; missing socratic-tuner shouldn't break the suite.
_propagator_module = None


def _propagator():
    global _propagator_module
    if _propagator_module is None:
        path = Path.home() / "socratic-tuner" / "experiments"
        if not path.exists():
            raise RuntimeError(
                f"wave method requires {path} (the socratic-tuner repo)"
            )
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
        import bio_propagate  # type: ignore
        _propagator_module = bio_propagate
    return _propagator_module


def _zone_for_layer(idx: int, n_total: int, mod) -> str | None:
    """Find which zone (GLU/GABA/.../DA) layer `idx` belongs to.

    Rescales the V8 80-layer zone map proportionally to `n_total`.
    """
    ratio = n_total / 80.0
    for zname in _ZONE_NAMES:
        zdef = mod.ZONE_DEFINITIONS.get(zname)
        if zdef is None:
            continue
        rng = zdef["layers"]
        lo = int(round(rng.start * ratio))
        hi = int(round(rng.stop * ratio))
        if lo <= idx < hi:
            return zname
    return None


class WaveMethod(Method):
    name = "wave"
    description = "Hebbian wave-propagation (BiologicalPropagator) — α·VV + β·KK + γ·KV"
    status = "working"
    defaults: dict = {
        "lr": 1e-4,
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 0.5,
        "tau": 20.0,
        "threshold": 0.01,
        "sharpness": 10.0,
        "max_fire": 1.0,
        "n_passes": 1,
        "normalize_connectivity": "full",
        "use_distance_decay": True,
        "adaptive_gains": False,

        # Expanded apply mode (addresses scalar-broadcast LR-window collapse).
        "apply_mode": "scalar_add",  # "scalar_add" | "relative" | "weight_aligned"

        # Per-zone LR overrides; None means "use lr".
        "glu_lr": None,
        "gaba_lr": None,
        "ach_lr": None,
        "ne_lr": None,
        "da_lr": None,

        # Layer band (half-open). None means "all layers the LoRA covers".
        "layer_band_lo": None,
        "layer_band_hi": None,

        # Projection mask: which of q/k/v/o get the update. Default: all.
        "update_q": True,
        "update_k": True,
        "update_v": True,
        "update_o": True,
    }

    def __init__(self) -> None:
        super().__init__()
        self._propagator = None
        self._propagator_built_for: tuple | None = None

    def _build_propagator(self):
        mod = _propagator()
        sig = (
            self.hp["alpha"], self.hp["beta"], self.hp["gamma"], self.hp["tau"],
            self.hp["threshold"], self.hp["sharpness"], self.hp["max_fire"],
            self.hp["normalize_connectivity"], self.hp["use_distance_decay"],
            self.hp["adaptive_gains"],
        )
        if self._propagator is None or self._propagator_built_for != sig:
            params = mod.BioParams(
                lr=1.0,  # we apply the LR ourselves later, per-zone
                alpha=self.hp["alpha"], beta=self.hp["beta"], gamma=self.hp["gamma"],
                tau=self.hp["tau"],
                threshold=self.hp["threshold"], sharpness=self.hp["sharpness"],
                max_fire=self.hp["max_fire"],
                normalize_connectivity=self.hp["normalize_connectivity"],
                use_distance_decay=self.hp["use_distance_decay"],
                adaptive_gains=self.hp["adaptive_gains"],
            )
            self._propagator = mod.BiologicalPropagator(params)
            self._propagator_built_for = sig

    def _zone_lr(self, zone_name: str | None) -> float:
        if zone_name is None:
            return float(self.hp["lr"])
        key_map = {"GLU": "glu_lr", "GABA": "gaba_lr", "ACh": "ach_lr",
                   "NE": "ne_lr", "DA": "da_lr"}
        override = self.hp.get(key_map.get(zone_name, ""), None)
        if override is None:
            return float(self.hp["lr"])
        return float(override)

    def _apply_one_layer(self, layer, d: float, mode: str) -> None:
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
                if mode == "scalar_add":
                    new = w + d
                elif mode == "relative":
                    # W ← W * (1 + d) — sign-preserving, multiplicative.
                    new = w * (1.0 + d)
                elif mode == "weight_aligned":
                    # W ← W + d * sign(W)
                    new = w + d * mx.sign(w)
                else:
                    raise ValueError(f"unknown apply_mode: {mode!r}")
                setattr(proj, attr, new)

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        cache = signals.cache
        if cache is None or len(cache) == 0:
            return {"applied": False, "skipped_reason": "no cache available", "extra": {}}

        self._build_propagator()
        prop = self._propagator
        mod = _propagator()

        # propagate WITHOUT applying — we apply ourselves for apply_mode + per-zone LR.
        n_passes = max(1, int(self.hp["n_passes"]))
        last_deltas = None
        for _ in range(n_passes):
            _, last_deltas = prop.propagate(cache, apply_to_model=False)
        if last_deltas is None:
            return {"applied": False, "skipped_reason": "propagator returned None", "extra": {}}

        deltas_np = np.array(last_deltas)

        # Determine which layers to touch.
        n_total = session.n_total_layers
        lora_layers = set(session.lora_layer_indices())
        lo = self.hp.get("layer_band_lo")
        hi = self.hp.get("layer_band_hi")
        if lo is not None or hi is not None:
            band_lo = int(lo) if lo is not None else 0
            band_hi = int(hi) if hi is not None else n_total
            band = set(range(band_lo, band_hi))
        else:
            band = set(range(n_total))
        target = sorted(lora_layers & band)

        layers = session.model.model.layers
        mode = str(self.hp["apply_mode"])

        zone_hits: dict[str, int] = {z: 0 for z in _ZONE_NAMES}
        zone_hits["NONE"] = 0
        per_layer_d: dict[int, float] = {}

        for idx in target:
            if idx >= len(deltas_np) or idx >= len(layers):
                continue
            zone = _zone_for_layer(idx, n_total, mod)
            zone_hits[zone or "NONE"] += 1
            d = float(deltas_np[idx]) * self._zone_lr(zone)
            per_layer_d[idx] = d
            self._apply_one_layer(layers[idx], d, mode)
        mx.eval(session.model.parameters())

        analysis = {}
        try:
            analysis = prop.analyze(last_deltas)
            analysis.pop("zone_stats", None)
        except Exception as e:
            analysis = {"analyze_error": str(e)}

        total_unit = float(np.sum(np.abs(deltas_np)))
        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "apply_mode": mode,
                "n_passes": n_passes,
                "n_layers_targeted": len(per_layer_d),
                "propagator_unit_total": total_unit,
                "zone_hits": {k: v for k, v in zone_hits.items() if v > 0},
                "top_layers": analysis.get("top_layers"),
                "da_glu_ratio": analysis.get("da_glu_ratio"),
            },
        }
