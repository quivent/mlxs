"""cooperate — Hofstadter/Ferrucci interpreter loop.

Llama emits prose. A SECOND inference call (the interpreter) reads that
prose and outputs Intent(action, args, confidence, reason). The dispatcher
decides — gated by a threshold — whether to fire. Outcomes feed back into
an observation-based auto-tuner that nudges the threshold within bounds.

  • interpreter.py — the second inference (model-of-a-model, prose → Intent)
  • params.py      — Params / Bounds / TunerState / auto_tune (rules-by-outcome)
  • dispatcher.py  — bridge: prose + state → Executed | NoAction | DeclinedByThreshold
  • examples/cooperate.dev.txt — few-shot seed for the interpreter prompt

Discipline of D: the auto-tuner moves on observed outcomes, never on prose
about tuning. If Llama writes "the system should be more conservative,"
the interpreter classifies that as commentary (no_action); the threshold
does NOT shift in response. State lives in memory; defaults rebuild on
process restart. The human watches via `mlx cooperate status`.
"""

from mlxs.cooperate.interpreter import Intent, interpret
from mlxs.cooperate.params import (
    Adjustment,
    Bounds,
    Observation,
    Params,
    TunerState,
    auto_tune,
    initial_state,
)
from mlxs.cooperate.dispatcher import (
    DeclinedByThreshold,
    Dispatch,
    Executed,
    NoAction,
    dispatch,
)

__all__ = [
    "Intent",
    "interpret",
    "Adjustment",
    "Bounds",
    "Observation",
    "Params",
    "TunerState",
    "auto_tune",
    "initial_state",
    "DeclinedByThreshold",
    "Dispatch",
    "Executed",
    "NoAction",
    "dispatch",
]
