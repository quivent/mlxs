"""MomentumWave — wave with EMA over past per-layer deltas.

The plain wave commits this turn's delta to the model. Momentum keeps a
running average of recent deltas and applies the AVERAGED delta instead.
The trade:

  - Smoother trajectory: spikes get averaged out.
  - Slower to react: a single contradicting turn doesn't undo the trend.
  - Direction-stable: the EMA picks up persistent signal across turns,
    rejects per-turn noise.

Useful when you suspect a single turn is misleading wave (e.g. the
"breakthrough moment" was a confabulation) and want consensus across
recent history before committing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


_ZONE_NAMES = ("GLU", "GABA", "ACh", "NE", "DA")
_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


def _propagator():
    path = Path.home() / "socratic-tuner" / "experiments"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import bio_propagate  # type: ignore
    return bio_propagate


class MomentumWaveMethod(Method):
    name = "momentum_wave"
    description = "wave with EMA over past per-layer deltas (smoother trajectory)"
    status = "working"
    defaults: dict = {
        "lr": 1e-4,
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 0.5,
        "ema_decay": 0.9,         # higher = more memory of past
        "warmup_turns": 0,        # skip apply for the first N turns (just accumulate)
        "apply_mode": "scalar_add",  # see wave.py
    }

    def __init__(self) -> None:
        super().__init__()
        self._ema_deltas: np.ndarray | None = None
        self._n_seen: int = 0

    def _apply_layer(self, layer, d: float, mode: str) -> None:
        for proj_name in _PROJ_NAMES:
            proj = getattr(layer.self_attn, proj_name, None)
            if proj is None:
                continue
            for attr in ("lora_a", "lora_b"):
                w = getattr(proj, attr, None)
                if w is None:
                    continue
                if mode == "relative":
                    new = w * (1.0 + d)
                elif mode == "weight_aligned":
                    new = w + d * mx.sign(w)
                else:
                    new = w + d
                setattr(proj, attr, new)

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        cache = signals.cache
        if cache is None or len(cache) == 0:
            return {"applied": False, "skipped_reason": "no cache available", "extra": {}}

        mod = _propagator()
        params = mod.BioParams(
            lr=1.0,  # we apply LR ourselves
            alpha=float(self.hp["alpha"]),
            beta=float(self.hp["beta"]),
            gamma=float(self.hp["gamma"]),
        )
        prop = mod.BiologicalPropagator(params)
        _, deltas = prop.propagate(cache, apply_to_model=False)
        deltas_np = np.array(deltas)

        # Update EMA.
        if self._ema_deltas is None or self._ema_deltas.shape != deltas_np.shape:
            self._ema_deltas = deltas_np.copy()
        else:
            decay = float(self.hp["ema_decay"])
            self._ema_deltas = decay * self._ema_deltas + (1 - decay) * deltas_np
        self._n_seen += 1

        warmup = int(self.hp["warmup_turns"])
        if self._n_seen <= warmup:
            return {
                "applied": False,
                "skipped_reason": f"warmup turn {self._n_seen}/{warmup} — accumulating EMA only",
                "extra": {"n_seen": self._n_seen},
            }

        # Apply EMA-smoothed delta.
        lr = float(self.hp["lr"])
        mode = str(self.hp["apply_mode"])
        layers = session.model.model.layers
        lora_layers = set(session.lora_layer_indices())
        n_applied = 0
        for idx in range(min(len(layers), len(self._ema_deltas))):
            if idx not in lora_layers:
                continue
            d = float(self._ema_deltas[idx]) * lr
            if d == 0.0:
                continue
            self._apply_layer(layers[idx], d, mode)
            n_applied += 1
        mx.eval(session.model.parameters())

        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "n_seen": self._n_seen,
                "n_layers_applied": n_applied,
                "ema_max_abs": float(np.max(np.abs(self._ema_deltas))),
                "current_max_abs": float(np.max(np.abs(deltas_np))),
                "ema_vs_current_ratio": (
                    float(np.max(np.abs(self._ema_deltas)) / max(1e-12, float(np.max(np.abs(deltas_np)))))
                ),
            },
        }
