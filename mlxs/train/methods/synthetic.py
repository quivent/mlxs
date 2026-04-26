"""Synthetic — a method whose hyperparameters span the full design space.

The 17 hand-coded methods are points. This is the SPACE. Each axis below
is a categorical hp; choosing values across all axes specifies one
concrete update rule. The bandit can therefore explore methods we never
wrote, by sampling points in this space.

  source        v | k | kv | kv_cross | metacog | entropy | confidence
  transform     identity | threshold | sigmoid | log | norm | sign
  gate          always | metacog_ge | entropy_ge | confidence_le | delta_pos
  granularity   layer | matrix | vector
  apply_rule    scalar_add | relative | weight_aligned | adagrad
  projections   all | q_only | k_only | v_only | o_only | qk | vo | qv
  layer_band    all | first_half | second_half | GLU | GABA | ACh | NE | DA

7 × 6 × 5 × 3 × 4 × 8 × 8 = 161,280 categorical points. Times the
real-valued hp's (lr, thresholds, etc.) and the search space is unbounded.

The bandit doesn't track every point — it tracks the SyntheticMethod
arm with whatever hp is currently set. Pair with `synth_random` mode
in auto to randomize the hp on each pull, building up reward signal
across the categorical lattice.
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
_ZONE_NAMES = ("GLU", "GABA", "ACh", "NE", "DA")


# ─── Axis catalogs ────────────────────────────────────────────────────────

SOURCES = ("v", "k", "kv", "kv_cross", "metacog", "entropy", "confidence")
TRANSFORMS = ("identity", "threshold", "sigmoid", "log", "norm", "sign")
GATES = ("always", "metacog_ge", "entropy_ge", "confidence_le", "delta_pos")
GRANULARITIES = ("layer", "matrix", "vector")
APPLY_RULES = ("scalar_add", "relative", "weight_aligned", "adagrad")
PROJECTIONS = ("all", "q_only", "k_only", "v_only", "o_only", "qk", "vo", "qv")
LAYER_BANDS = ("all", "first_half", "second_half") + _ZONE_NAMES


def axis_options() -> dict:
    """All axes + their value lists. Used by `synth_random` and tests."""
    return {
        "source": SOURCES,
        "transform": TRANSFORMS,
        "gate": GATES,
        "granularity": GRANULARITIES,
        "apply_rule": APPLY_RULES,
        "projections": PROJECTIONS,
        "layer_band": LAYER_BANDS,
    }


def n_categorical_points() -> int:
    n = 1
    for vs in axis_options().values():
        n *= len(vs)
    return n


# ─── Source extractors ────────────────────────────────────────────────────

def _layer_fire(cache, source: str) -> np.ndarray:
    out = np.zeros(len(cache), dtype=np.float32)
    for i, lc in enumerate(cache):
        offset = getattr(lc, "offset", 0)
        if offset <= 0:
            continue
        try:
            if source == "v":
                v = lc.values[0, :, :offset, :]
                out[i] = float(mx.mean(mx.abs(v)))
            elif source == "k":
                k = lc.keys[0, :, :offset, :]
                out[i] = float(mx.mean(mx.abs(k)))
            elif source == "kv":
                v = lc.values[0, :, :offset, :]
                k = lc.keys[0, :, :offset, :]
                out[i] = (float(mx.mean(mx.abs(v))) + float(mx.mean(mx.abs(k)))) / 2.0
            else:
                out[i] = 0.0
        except Exception:
            pass
    return out


def _kv_cross_propagate(cache, alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Use BiologicalPropagator's connectivity (not its zone gains)."""
    p = Path.home() / "socratic-tuner" / "experiments"
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
    import bio_propagate  # type: ignore
    params = bio_propagate.BioParams(lr=1.0, alpha=alpha, beta=beta, gamma=gamma)
    prop = bio_propagate.BiologicalPropagator(params)
    _, deltas = prop.propagate(cache, apply_to_model=False)
    return np.array(deltas)


def _scalar_to_per_layer(scalar: float, n_layers: int) -> np.ndarray:
    """Broadcast a single scalar (e.g. metacog) across all layers."""
    return np.full(n_layers, scalar, dtype=np.float32)


# ─── Transforms ───────────────────────────────────────────────────────────

def _apply_transform(x: np.ndarray, name: str, *,
                     threshold: float, sharpness: float) -> np.ndarray:
    if name == "identity":
        return x
    if name == "threshold":
        return np.where(np.abs(x) < threshold, 0.0, x)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-sharpness * (x - threshold)))
    if name == "log":
        return np.log(1.0 + np.abs(x)) * np.sign(x)
    if name == "norm":
        m = float(np.max(np.abs(x))) or 1.0
        return x / m
    if name == "sign":
        return np.sign(x)
    return x


# ─── Gates ────────────────────────────────────────────────────────────────

def _gate_open(name: str, signals: TurnSignals, *,
               metacog_min: int, entropy_min: float,
               confidence_max: float) -> tuple[bool, str]:
    if name == "always":
        return True, ""
    if name == "metacog_ge":
        ok = (signals.metacog_n or 0) >= metacog_min
        return ok, f"metacog_n={signals.metacog_n} vs {metacog_min}"
    if name == "entropy_ge":
        if not signals.entropies:
            return False, "no per-token entropy"
        avg = sum(signals.entropies) / len(signals.entropies)
        return avg >= entropy_min, f"entropy_avg={avg:.3f} vs {entropy_min}"
    if name == "confidence_le":
        if not signals.confidences:
            return False, "no per-token confidence"
        avg = sum(signals.confidences) / len(signals.confidences)
        return avg <= confidence_max, f"conf_avg={avg:.3f} vs {confidence_max}"
    if name == "delta_pos":
        # Heuristic: only fire if response is non-trivial
        return len((signals.response_text or "").strip()) > 40, ""
    return True, ""


# ─── Projections / Layer bands ────────────────────────────────────────────

def _projection_set(name: str) -> set[str]:
    if name == "all":
        return set(_PROJ_NAMES)
    if name == "q_only":
        return {"q_proj"}
    if name == "k_only":
        return {"k_proj"}
    if name == "v_only":
        return {"v_proj"}
    if name == "o_only":
        return {"o_proj"}
    if name == "qk":
        return {"q_proj", "k_proj"}
    if name == "vo":
        return {"v_proj", "o_proj"}
    if name == "qv":
        return {"q_proj", "v_proj"}
    return set(_PROJ_NAMES)


def _zone_layers(zone: str, n_total: int) -> set[int]:
    """Same proportional-rescale rule used by zone_targeted."""
    p = Path.home() / "socratic-tuner" / "experiments"
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
    try:
        import bio_propagate  # type: ignore
    except Exception:
        return set(range(n_total))
    zdef = bio_propagate.ZONE_DEFINITIONS.get(zone)
    if zdef is None:
        return set(range(n_total))
    ratio = n_total / 80.0
    rng = zdef["layers"]
    lo = int(round(rng.start * ratio))
    hi = int(round(rng.stop * ratio))
    return set(range(lo, min(hi, n_total)))


def _layer_band_set(name: str, n_total: int, lora_layers: set[int]) -> set[int]:
    if name == "all":
        return set(lora_layers)
    if name == "first_half":
        cut = n_total // 2
        return {l for l in lora_layers if l < cut}
    if name == "second_half":
        cut = n_total // 2
        return {l for l in lora_layers if l >= cut}
    if name in _ZONE_NAMES:
        return _zone_layers(name, n_total) & lora_layers
    return set(lora_layers)


# ─── Apply rules ──────────────────────────────────────────────────────────

def _apply_one(proj, attr: str, d: float, rule: str,
               adagrad_state: dict, adagrad_eps: float) -> None:
    w = getattr(proj, attr, None)
    if w is None:
        return
    if rule == "scalar_add":
        new = w + d
    elif rule == "relative":
        new = w * (1.0 + d)
    elif rule == "weight_aligned":
        new = w + d * mx.sign(w)
    elif rule == "adagrad":
        # Treat d as gradient surrogate; track running sum-of-squares
        key = id(proj), attr
        g = mx.array(d) if not hasattr(d, "shape") else d
        prev = adagrad_state.get(key)
        gsq = (g * g) if prev is None else prev + (g * g)
        adagrad_state[key] = gsq
        eff = (mx.array(d) if not hasattr(d, "shape") else d) / mx.sqrt(gsq + adagrad_eps)
        new = w - eff
    else:
        new = w + d
    setattr(proj, attr, new)


# ─── Main method ──────────────────────────────────────────────────────────

class SyntheticMethod(Method):
    name = "synthetic"
    description = (
        "parameterized method — choose source × transform × gate × "
        "granularity × apply_rule × projections × layer_band"
    )
    status = "working"
    defaults: dict = {
        # Axes
        "source": "v",
        "transform": "identity",
        "gate": "always",
        "granularity": "layer",
        "apply_rule": "weight_aligned",
        "projections": "all",
        "layer_band": "all",
        # Real-valued hp
        "lr": 1e-4,
        "transform_threshold": 0.01,
        "transform_sharpness": 10.0,
        "gate_metacog_min": 2,
        "gate_entropy_min": 1.5,
        "gate_confidence_max": 0.7,
        "alpha": 1.0,   # for kv_cross
        "beta": 1.0,
        "gamma": 0.5,
        "adagrad_eps": 1e-8,
    }

    def __init__(self) -> None:
        super().__init__()
        # adagrad state persists across turns
        self._adagrad: dict = {}

    # ─── source extraction ──────────────────────────────────────────────

    def _extract(self, session: TrainSession, signals: TurnSignals) -> np.ndarray | None:
        cache = signals.cache
        n_layers = session.n_total_layers
        src = self.hp["source"]
        if cache is None or len(cache) == 0:
            # Some sources don't need a cache
            if src in ("metacog", "entropy", "confidence"):
                pass
            else:
                return None
        if src in ("v", "k", "kv"):
            return _layer_fire(cache, src)
        if src == "kv_cross":
            try:
                return _kv_cross_propagate(
                    cache,
                    float(self.hp["alpha"]),
                    float(self.hp["beta"]),
                    float(self.hp["gamma"]),
                )
            except Exception:
                return None
        if src == "metacog":
            return _scalar_to_per_layer(float(signals.metacog_n or 0), n_layers)
        if src == "entropy":
            avg = (sum(signals.entropies) / len(signals.entropies)
                   if signals.entropies else 0.0)
            return _scalar_to_per_layer(avg, n_layers)
        if src == "confidence":
            avg = (sum(signals.confidences) / len(signals.confidences)
                   if signals.confidences else 0.0)
            # Invert: low confidence → strong signal
            return _scalar_to_per_layer(1.0 - avg, n_layers)
        return None

    # ─── apply ──────────────────────────────────────────────────────────

    def apply(self, session: TrainSession, signals: TurnSignals) -> dict:
        # Validate axes
        for axis, options in axis_options().items():
            if str(self.hp.get(axis)) not in options:
                return {"applied": False,
                        "skipped_reason": f"invalid {axis}={self.hp.get(axis)!r} "
                                         f"(must be one of {options})",
                        "extra": {}}

        ok, reason = _gate_open(
            self.hp["gate"], signals,
            metacog_min=int(self.hp["gate_metacog_min"]),
            entropy_min=float(self.hp["gate_entropy_min"]),
            confidence_max=float(self.hp["gate_confidence_max"]),
        )
        if not ok:
            return {"applied": False, "skipped_reason": f"gate '{self.hp['gate']}' closed: {reason}",
                    "extra": {}}

        raw = self._extract(session, signals)
        if raw is None:
            return {"applied": False, "skipped_reason": f"source '{self.hp['source']}' produced no signal",
                    "extra": {}}

        transformed = _apply_transform(
            raw, str(self.hp["transform"]),
            threshold=float(self.hp["transform_threshold"]),
            sharpness=float(self.hp["transform_sharpness"]),
        )

        proj_set = _projection_set(str(self.hp["projections"]))
        n_total = session.n_total_layers
        lora_layers = set(session.lora_layer_indices())
        target_layers = _layer_band_set(str(self.hp["layer_band"]), n_total, lora_layers)
        if not target_layers:
            return {"applied": False,
                    "skipped_reason": f"layer_band '{self.hp['layer_band']}' selects 0 layers",
                    "extra": {}}

        lr = float(self.hp["lr"])
        rule = str(self.hp["apply_rule"])
        layers = session.model.model.layers
        n_applied = 0

        gran = str(self.hp["granularity"])
        for idx in sorted(target_layers):
            if idx >= len(layers) or idx >= len(transformed):
                continue
            d_layer = float(transformed[idx]) * lr
            if d_layer == 0.0:
                continue
            # For "matrix" granularity we still write a per-layer scalar
            # but per projection. For "vector" we'd need per-row data —
            # the v0 kv source gives only per-layer, so vector falls back
            # to per-layer until we wire per-head firing through here.
            for proj_name in _PROJ_NAMES:
                if proj_name not in proj_set:
                    continue
                proj = getattr(layers[idx].self_attn, proj_name, None)
                if proj is None:
                    continue
                for attr in ("lora_a", "lora_b"):
                    _apply_one(proj, attr, d_layer, rule,
                               self._adagrad, float(self.hp["adagrad_eps"]))
                n_applied += 1

        mx.eval(session.model.parameters())
        # NOTE: granularity="vector" currently degrades to layer (per-layer
        # firing has only one scalar per layer). We make this EXPLICIT so
        # the bandit knows the arm it pulled wasn't really vector.
        degraded = (gran == "vector")
        return {
            "applied": True,
            "skipped_reason": None,
            "extra": {
                "source": self.hp["source"], "transform": self.hp["transform"],
                "gate": self.hp["gate"], "granularity": gran,
                "apply_rule": rule, "projections": self.hp["projections"],
                "layer_band": self.hp["layer_band"],
                "n_proj_applied": n_applied,
                "n_layers_targeted": len(target_layers),
                "raw_max": float(np.max(np.abs(raw))),
                "transformed_max": float(np.max(np.abs(transformed))),
                **({"degraded_to": "layer",
                    "degraded_reason": "v0 sources produce per-layer signal only — "
                                       "true vector granularity needs per-head firing wired in"}
                   if degraded else {}),
            },
        }


# ─── Random-config sampler for the bandit ────────────────────────────────

def random_synthetic_config(rng) -> dict:
    """Return a randomized hp dict — set on a SyntheticMethod instance."""
    out = {}
    for axis, opts in axis_options().items():
        out[axis] = rng.choice(list(opts))
    # Real-valued hp: log-uniform lr in [1e-5, 1e-2]
    out["lr"] = 10 ** rng.uniform(-5, -2)
    return out
