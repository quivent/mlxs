"""Method registry. Add a new method by:

  1. Drop a file like `mlxs/train/methods/my_method.py` defining a class
     that subclasses `Method` and sets `name = "my_method"`.
  2. Import it in this file and add an instance to the list below.

That's it — the REPL menu and `--method` flag pick it up automatically.

Aliases (`_ALIASES`) let the user type short forms in the REPL:
    :method wv        →  wave
    :method dpo       →  dpo_pair
    :method md        →  mirror_descent
"""
from __future__ import annotations

from .base import Method
from .noop import NoOpMethod
from .wave import WaveMethod
from .hebbian_kv import HebbianKVMethod
from .socratic_marker import SocraticMarkerMethod
from .residual_align import ResidualAlignMethod
from .logit_lens_align import LogitLensAlignMethod
from .gradient_lora import GradientLoRAMethod
from .echo_amplify import EchoAmplifyMethod
from .contrast_pair import ContrastPairMethod
from .entropy_gate import EntropyGateMethod
from .firing_threshold import FiringThresholdMethod
from .zone_targeted import ZoneTargetedMethod
from .mirror_descent import MirrorDescentMethod
from .momentum_wave import MomentumWaveMethod
from .replay_buffer import ReplayBufferMethod
from .dpo_pair import DpoPairMethod
from .propagate import PropagateMethod
from .synthetic import SyntheticMethod


_METHODS: dict[str, Method] = {
    m.name: m for m in [
        NoOpMethod(),
        # Wave-family
        WaveMethod(),
        MomentumWaveMethod(),
        ZoneTargetedMethod(),
        FiringThresholdMethod(),
        HebbianKVMethod(),
        ReplayBufferMethod(),
        PropagateMethod(),         # multi-granularity catch-firing-map-back
        SyntheticMethod(),         # the WHOLE method-space as a single arm
        # Gradient-family
        GradientLoRAMethod(),
        MirrorDescentMethod(),
        DpoPairMethod(),
        # Signal-driven
        ResidualAlignMethod(),
        LogitLensAlignMethod(),
        # Composers / triggers
        EchoAmplifyMethod(),
        ContrastPairMethod(),
        EntropyGateMethod(),
        SocraticMarkerMethod(),
    ]
}


_ALIASES: dict[str, str] = {
    "no":  "noop",
    "wv":  "wave",
    "mw":  "momentum_wave",
    "zn":  "zone_targeted",
    "fr":  "firing_threshold",
    "rb":  "replay_buffer",
    "pr":  "propagate",
    "syn": "synthetic",
    "synth": "synthetic",
    "gr":  "gradient_lora",
    "md":  "mirror_descent",
    "dpo": "dpo_pair",
    "ra":  "residual_align",
    "ll":  "logit_lens_align",
    "ea":  "echo_amplify",
    "cp":  "contrast_pair",
    "eg":  "entropy_gate",
    "sm":  "socratic_marker",
    "hk":  "hebbian_kv",
}


def _resolve(name: str) -> str:
    return _ALIASES.get(name, name)


def list_methods() -> list[Method]:
    return list(_METHODS.values())


def get_method(name: str) -> Method:
    n = _resolve(name)
    if n not in _METHODS:
        raise KeyError(
            f"unknown method {name!r} (resolved to {n!r}); "
            f"available: {sorted(_METHODS)}"
        )
    return _METHODS[n]


def has_method(name: str) -> bool:
    return _resolve(name) in _METHODS


def working_methods() -> list[Method]:
    return [m for m in list_methods() if m.status == "working"]


def aliases() -> dict[str, str]:
    return dict(_ALIASES)
