"""ReplayBuffer — experience replay over recent caches.

Keeps the last N (cache, signals) tuples and on each turn either:
  - applies wave to the CURRENT cache (default probability `p_current`), or
  - samples one (cache, signals) at random from the buffer and applies wave to that.

Stabilizes training in two ways:
  1. Recent turns are revisited rather than discarded — useful signal that
     decayed in the live cache (because new tokens overwrote it) gets a
     second chance.
  2. The randomization breaks per-turn correlation; the model doesn't
     just chase the most recent prompt.

Note: holding caches in memory has a real footprint — `--max-buffer 4`
on a 70B with 4096-context caches is tens of GB. Default 4 buffer entries.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


def _propagator():
    path = Path.home() / "socratic-tuner" / "experiments"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import bio_propagate  # type: ignore
    return bio_propagate


class ReplayBufferMethod(Method):
    name = "replay_buffer"
    description = "wave + experience replay (sample from last N caches each turn)"
    status = "working"
    defaults: dict = {
        "lr": 1e-4,
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 0.5,
        "buffer_size": 4,
        "p_current": 0.5,        # P(use current cache); else sample from buffer
        "apply_mode": "scalar_add",
        "seed": 42,
    }

    def __init__(self) -> None:
        super().__init__()
        self._buffer: list = []  # list of (cache, prompt, response)
        self._rng: random.Random | None = None

    def _ensure_rng(self):
        if self._rng is None:
            self._rng = random.Random(int(self.hp["seed"]))
        return self._rng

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

    def _wave_on(self, session: TrainSession, cache) -> tuple[float, dict]:
        mod = _propagator()
        params = mod.BioParams(
            lr=1.0,
            alpha=float(self.hp["alpha"]),
            beta=float(self.hp["beta"]),
            gamma=float(self.hp["gamma"]),
        )
        prop = mod.BiologicalPropagator(params)
        _, deltas = prop.propagate(cache, apply_to_model=False)
        deltas_np = np.array(deltas)

        lr = float(self.hp["lr"])
        mode = str(self.hp["apply_mode"])
        layers = session.model.model.layers
        lora_layers = set(session.lora_layer_indices())
        n_applied = 0
        total_d = 0.0
        for idx in range(min(len(layers), len(deltas_np))):
            if idx not in lora_layers:
                continue
            d = float(deltas_np[idx]) * lr
            if d == 0.0:
                continue
            self._apply_layer(layers[idx], d, mode)
            n_applied += 1
            total_d += abs(d)
        mx.eval(session.model.parameters())
        return total_d, {"n_layers_applied": n_applied}

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        if signals.cache is None:
            return {"applied": False, "skipped_reason": "no cache available", "extra": {}}

        rng = self._ensure_rng()

        # Decide source.
        used_current = True
        source_prompt = signals.prompt
        if self._buffer and rng.random() > float(self.hp["p_current"]):
            sampled = rng.choice(self._buffer)
            cache_used, source_prompt, _ = sampled
            used_current = False
        else:
            cache_used = signals.cache

        total_d, info = self._wave_on(session, cache_used)

        # Push current onto the buffer (LRU eviction).
        size = int(self.hp["buffer_size"])
        if size > 0:
            self._buffer.append((signals.cache, signals.prompt, signals.response_text))
            while len(self._buffer) > size:
                self._buffer.pop(0)

        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "used_current": used_current,
                "source_prompt_preview": (source_prompt or "")[:60],
                "buffer_size": len(self._buffer),
                "buffer_capacity": size,
                "total_d_internal": total_d,
                **info,
            },
        }
