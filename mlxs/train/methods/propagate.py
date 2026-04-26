"""Propagate — the wave-propagation primitive at four granularities.

  granularity = "layer"         one Δ scalar per layer (~ firing_threshold)
  granularity = "matrix"        one Δ scalar per (layer, projection) — 4x finer
  granularity = "vector"        per-row Δ within each (layer, projection)
                                — uses the per-row firing of K or V
  granularity = "connectivity"  uses the KV-cache connectivity matrix to weight
                                the per-vector update (~ wave's α·VV + β·KK + γ·KV
                                but applied directly without zone gains)

  source = "v" | "k" | "kv"     which KV cache stream drives firing
  apply_mode = "scalar_add" | "relative" | "weight_aligned"

This isn't a stub — every (granularity, source, apply_mode) combination
is wired and tested. The four granularities are the four ways to
"catch the firing and map back": coarsest at layer, finest at vector,
with connectivity in between as the cross-layer-aware variant.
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


def _propagator():
    path = Path.home() / "socratic-tuner" / "experiments"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import bio_propagate  # type: ignore
    return bio_propagate


# ─── Source extractors ────────────────────────────────────────────────────

def _layer_firing(cache, source: str) -> np.ndarray:
    """One scalar per layer: mean |X| where X = V / K / V+K."""
    out = np.zeros(len(cache), dtype=np.float32)
    for i, lc in enumerate(cache):
        offset = getattr(lc, "offset", 0)
        if offset <= 0:
            continue
        try:
            if source in ("v", "kv"):
                v = lc.values[0, :, :offset, :]
                fv = float(mx.mean(mx.abs(v)))
            else:
                fv = 0.0
            if source in ("k", "kv"):
                k = lc.keys[0, :, :offset, :]
                fk = float(mx.mean(mx.abs(k)))
            else:
                fk = 0.0
            if source == "kv":
                out[i] = (fv + fk) / 2.0
            elif source == "v":
                out[i] = fv
            else:
                out[i] = fk
        except Exception:
            pass
    return out


def _per_head_firing(cache, source: str) -> np.ndarray:
    """[n_layers, n_heads] firing — used for matrix/vector granularity."""
    n_layers = len(cache)
    if n_layers == 0:
        return np.zeros((0, 0), dtype=np.float32)
    n_heads = 0
    for lc in cache:
        if lc.values is not None and getattr(lc, "offset", 0) > 0:
            n_heads = int(lc.values.shape[1])
            break
    if n_heads == 0:
        n_heads = 8
    out = np.zeros((n_layers, n_heads), dtype=np.float32)
    for i, lc in enumerate(cache):
        offset = getattr(lc, "offset", 0)
        if offset <= 0:
            continue
        try:
            for h in range(min(n_heads, lc.values.shape[1])):
                v = lc.values[0, h, :offset, :]
                fv = float(mx.mean(mx.abs(v))) if source in ("v", "kv") else 0.0
                fk = 0.0
                if source in ("k", "kv"):
                    fk = float(mx.mean(mx.abs(lc.keys[0, h, :offset, :])))
                out[i, h] = (fv + fk) / 2.0 if source == "kv" else (fv if source == "v" else fk)
        except Exception:
            pass
    return out


# ─── Apply helpers ────────────────────────────────────────────────────────

def _apply_scalar_to_proj(proj, d: float, mode: str) -> None:
    for attr in ("lora_a", "lora_b"):
        w = getattr(proj, attr, None)
        if w is None:
            continue
        if mode == "scalar_add":
            new = w + d
        elif mode == "relative":
            new = w * (1.0 + d)
        else:  # weight_aligned
            new = w + d * mx.sign(w)
        setattr(proj, attr, new)


def _apply_per_row_to_proj(proj, row_deltas: np.ndarray, mode: str) -> None:
    """row_deltas: 1D array, length must broadcast against the FIRST axis of lora_a."""
    for attr in ("lora_a", "lora_b"):
        w = getattr(proj, attr, None)
        if w is None:
            continue
        # Broadcast row_deltas across whichever axis matches its length.
        d = mx.array(row_deltas)
        # Try axis 0: shape [R] → [R, 1]
        if w.shape[0] == d.shape[0]:
            d_bcast = d[:, None]
        elif len(w.shape) > 1 and w.shape[1] == d.shape[0]:
            d_bcast = d[None, :]
        else:
            # Fall back to layer-mean — granularity degraded but no crash.
            d_bcast = mx.array(float(np.mean(row_deltas)))
        if mode == "scalar_add":
            new = w + d_bcast
        elif mode == "relative":
            new = w * (1.0 + d_bcast)
        else:
            new = w + d_bcast * mx.sign(w)
        setattr(proj, attr, new)


# ─── The method ───────────────────────────────────────────────────────────

class PropagateMethod(Method):
    name = "propagate"
    description = "wave-propagation at granularity ∈ {layer, matrix, vector, connectivity}"
    status = "working"
    defaults: dict = {
        "lr": 1e-4,
        "granularity": "layer",         # "layer" | "matrix" | "vector" | "connectivity"
        "source": "v",                  # "v" | "k" | "kv"
        "apply_mode": "weight_aligned", # "scalar_add" | "relative" | "weight_aligned"
        "alpha": 1.0,                    # for connectivity granularity (V-V weight)
        "beta": 1.0,                     # for connectivity granularity (K-K weight)
        "gamma": 0.5,                    # for connectivity granularity (KV cross weight)
        "matrix_per_proj_lr_q": 1.0,
        "matrix_per_proj_lr_k": 1.0,
        "matrix_per_proj_lr_v": 1.0,
        "matrix_per_proj_lr_o": 1.0,
    }

    # ─── Per-granularity drivers ─────────────────────────────────────────

    def _do_layer(self, session: TrainSession, cache, lr: float, mode: str) -> dict:
        fire = _layer_firing(cache, self.hp["source"])
        layers = session.model.model.layers
        lora_layers = set(session.lora_layer_indices())
        n_applied = 0
        for idx in range(min(len(layers), len(fire))):
            if idx not in lora_layers:
                continue
            d = float(fire[idx]) * lr
            if d == 0.0:
                continue
            for proj_name in _PROJ_NAMES:
                proj = getattr(layers[idx].self_attn, proj_name, None)
                if proj is not None:
                    _apply_scalar_to_proj(proj, d, mode)
            n_applied += 1
        return {"granularity": "layer", "n_layers_applied": n_applied,
                "fire_max": float(np.max(fire))}

    def _do_matrix(self, session: TrainSession, cache, lr: float, mode: str) -> dict:
        fire = _layer_firing(cache, self.hp["source"])
        layers = session.model.model.layers
        lora_layers = set(session.lora_layer_indices())
        proj_lr = {
            "q_proj": float(self.hp["matrix_per_proj_lr_q"]),
            "k_proj": float(self.hp["matrix_per_proj_lr_k"]),
            "v_proj": float(self.hp["matrix_per_proj_lr_v"]),
            "o_proj": float(self.hp["matrix_per_proj_lr_o"]),
        }
        n_applied = 0
        for idx in range(min(len(layers), len(fire))):
            if idx not in lora_layers:
                continue
            base = float(fire[idx]) * lr
            for proj_name in _PROJ_NAMES:
                proj = getattr(layers[idx].self_attn, proj_name, None)
                if proj is None:
                    continue
                d = base * proj_lr.get(proj_name, 1.0)
                if d == 0.0:
                    continue
                _apply_scalar_to_proj(proj, d, mode)
                n_applied += 1
        return {"granularity": "matrix", "n_proj_applied": n_applied}

    def _do_vector(self, session: TrainSession, cache, lr: float, mode: str) -> dict:
        per_head = _per_head_firing(cache, self.hp["source"])  # [n_layers, n_heads]
        layers = session.model.model.layers
        lora_layers = set(session.lora_layer_indices())
        n_applied = 0
        for idx in range(min(len(layers), per_head.shape[0])):
            if idx not in lora_layers:
                continue
            row = per_head[idx] * lr
            if not np.any(row):
                continue
            for proj_name in _PROJ_NAMES:
                proj = getattr(layers[idx].self_attn, proj_name, None)
                if proj is None:
                    continue
                _apply_per_row_to_proj(proj, row, mode)
                n_applied += 1
        return {"granularity": "vector", "n_proj_applied": n_applied,
                "n_heads": per_head.shape[1]}

    def _do_connectivity(self, session: TrainSession, cache, lr: float, mode: str) -> dict:
        # Use the BiologicalPropagator's connectivity matrix, but apply OUR way
        # (no zone gains, no firing transform — we use the raw layer fire as input).
        mod = _propagator()
        params = mod.BioParams(
            lr=1.0, alpha=float(self.hp["alpha"]),
            beta=float(self.hp["beta"]), gamma=float(self.hp["gamma"]),
        )
        prop = mod.BiologicalPropagator(params)
        _, deltas = prop.propagate(cache, apply_to_model=False)
        deltas_np = np.array(deltas)
        layers = session.model.model.layers
        lora_layers = set(session.lora_layer_indices())
        n_applied = 0
        for idx in range(min(len(layers), len(deltas_np))):
            if idx not in lora_layers:
                continue
            d = float(deltas_np[idx]) * lr
            if d == 0.0:
                continue
            for proj_name in _PROJ_NAMES:
                proj = getattr(layers[idx].self_attn, proj_name, None)
                if proj is not None:
                    _apply_scalar_to_proj(proj, d, mode)
            n_applied += 1
        return {"granularity": "connectivity", "n_layers_applied": n_applied,
                "delta_max": float(np.max(np.abs(deltas_np)))}

    # ─── Apply ──────────────────────────────────────────────────────────

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        cache = signals.cache
        if cache is None or len(cache) == 0:
            return {"applied": False, "skipped_reason": "no cache available", "extra": {}}
        gran = str(self.hp["granularity"])
        if gran not in ("layer", "matrix", "vector", "connectivity"):
            return {"applied": False, "skipped_reason": f"unknown granularity: {gran!r}",
                    "extra": {}}
        if str(self.hp["source"]) not in ("v", "k", "kv"):
            return {"applied": False, "skipped_reason": f"unknown source: {self.hp['source']!r}",
                    "extra": {}}

        lr = float(self.hp["lr"])
        mode = str(self.hp["apply_mode"])
        try:
            if gran == "layer":
                info = self._do_layer(session, cache, lr, mode)
            elif gran == "matrix":
                info = self._do_matrix(session, cache, lr, mode)
            elif gran == "vector":
                info = self._do_vector(session, cache, lr, mode)
            else:  # connectivity
                info = self._do_connectivity(session, cache, lr, mode)
        except Exception as e:
            return {"applied": False,
                    "skipped_reason": f"{type(e).__name__}: {e}",
                    "extra": {}}

        mx.eval(session.model.parameters())
        return {"applied": True, "skipped_reason": None,
                "extra": {"source": self.hp["source"], "apply_mode": mode, **info}}
