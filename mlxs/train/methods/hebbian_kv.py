"""HebbianKV — direct K/V outer-product Hebbian rule. NO zones. NO distance decay.

The minimal Hebbian baseline against the live KV cache. Reads K and V at
each layer at the breakthrough token, computes a per-layer firing signal
(mean abs of V), and pushes the LoRA at that layer in proportion to the
firing — sign-aligned, scaled by lr.

Now WORKING — the rule is intentionally simple so it serves as a clean
ablation against `wave` (which adds α·VV + β·KK + γ·KV connectivity and
zone gains) and `firing_threshold` (which adds the threshold/sigmoid
firing transform). Per the housekeeping instinct: build the simplest
thing first; everything fancier becomes a tunable to turn on.

  delta[L]  = lr * mean(|V[L]|)        # per-layer scalar
  W[L]     ← W[L] + delta[L] * sign(W[L])
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from .base import Method
from ..session import TrainSession
from ..signals import TurnSignals


_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


def _firing_per_layer(cache) -> np.ndarray:
    """mean |V| per layer over the cached positions."""
    out = np.zeros(len(cache), dtype=np.float32)
    for i, lc in enumerate(cache):
        offset = getattr(lc, "offset", 0)
        if offset <= 0:
            continue
        try:
            v = lc.values[0, :, :offset, :]
            out[i] = float(mx.mean(mx.abs(v)))
        except Exception:
            pass
    return out


class HebbianKVMethod(Method):
    name = "hebbian_kv"
    description = "Hebbian on raw V activity per layer (no zones, no connectivity)"
    status = "working"
    defaults: dict = {
        "lr": 1e-4,
        "use_keys": False,        # if True, use mean(|K|) instead of mean(|V|)
        "use_both": False,        # if True, use mean(|K|+|V|)/2
        "apply_mode": "weight_aligned",  # "scalar_add" | "weight_aligned" | "relative"
    }

    def _firing(self, cache) -> np.ndarray:
        v_fire = _firing_per_layer(cache)
        if not self.hp.get("use_keys") and not self.hp.get("use_both"):
            return v_fire
        # Keys-only or both
        k_fire = np.zeros_like(v_fire)
        for i, lc in enumerate(cache):
            offset = getattr(lc, "offset", 0)
            if offset <= 0:
                continue
            try:
                k = lc.keys[0, :, :offset, :]
                k_fire[i] = float(mx.mean(mx.abs(k)))
            except Exception:
                pass
        if self.hp.get("use_both"):
            return (v_fire + k_fire) / 2.0
        return k_fire

    def _apply_layer(self, layer, d: float, mode: str) -> None:
        for proj_name in _PROJ_NAMES:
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
                    new = w * (1.0 + d)
                else:  # weight_aligned (default)
                    new = w + d * mx.sign(w)
                setattr(proj, attr, new)

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        cache = signals.cache
        if cache is None or len(cache) == 0:
            return {"applied": False, "skipped_reason": "no cache available", "extra": {}}

        fire = self._firing(cache)
        if not np.any(fire):
            return {
                "applied": False,
                "skipped_reason": "all layers have zero firing (cache likely empty)",
                "extra": {},
            }

        lr = float(self.hp["lr"])
        mode = str(self.hp["apply_mode"])
        layers = session.model.model.layers
        lora_layers = set(session.lora_layer_indices())

        n_applied = 0
        max_d = 0.0
        for idx in range(min(len(layers), len(fire))):
            if idx not in lora_layers:
                continue
            d = float(fire[idx]) * lr
            if d == 0.0:
                continue
            self._apply_layer(layers[idx], d, mode)
            n_applied += 1
            if abs(d) > max_d:
                max_d = abs(d)
        mx.eval(session.model.parameters())

        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "n_layers_applied": n_applied,
                "fire_max": float(np.max(fire)),
                "fire_mean": float(np.mean(fire[fire > 0])) if np.any(fire > 0) else 0.0,
                "max_layer_d": max_d,
                "source": "K+V" if self.hp.get("use_both") else
                          "K" if self.hp.get("use_keys") else "V",
            },
        }
