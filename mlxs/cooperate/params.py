"""params — Params, Bounds, TunerState, and the observation-based auto_tune rule.

State lives in memory. No load/save from disk. Defaults rebuild on next
process start. The human can `mlx cooperate reset` to wipe history.

The auto-tuner moves on OUTCOMES (executed_ok / executed_err / declined),
never on prose. If Llama writes "the system should be more conservative,"
the interpreter classifies that prose as commentary (no_action) and the
threshold does not shift. That is the discipline of D.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Literal

from mlxs.cooperate.interpreter import Intent


Outcome = Literal["executed_ok", "executed_err", "declined", "ignored", "no_action"]
Scope = Literal["commands", "files", "proxy", "all"]


@dataclass(frozen=True)
class Bounds:
    threshold: tuple[float, float] = (0.4, 0.95)
    budget_per_turn: tuple[int, int] = (1, 5)


@dataclass(frozen=True)
class Params:
    threshold: float = 0.7
    budget_per_turn: int = 3
    scope: Scope = "commands"
    examples: str = "cooperate.dev"
    endpoint: str = "http://127.0.0.1:8081/v1/chat/completions"
    interpreter_model: str = "same"


@dataclass(frozen=True)
class Observation:
    intent: Intent
    outcome: Outcome
    ts: float


@dataclass(frozen=True)
class Adjustment:
    ts: float
    field: str            # "threshold" — the only knob the auto-tuner moves today
    before: float
    after: float
    reason: str           # human-readable cue, e.g. "declined 3/5"


@dataclass
class TunerState:
    params: Params = field(default_factory=Params)
    bounds: Bounds = field(default_factory=Bounds)
    history: deque = field(default_factory=lambda: deque(maxlen=50))
    adjustments: list = field(default_factory=list)


def initial_state() -> TunerState:
    """Fresh state at process start. Defaults from code."""
    return TunerState()


# ─── Auto-tune rules ─────────────────────────────────────────────────────
#
# These are seed rules — start here, evolve. Each rule looks at the LAST 5
# observations and decides whether to nudge the threshold. The threshold is
# clamped to bounds; out-of-bounds nudges are no-ops.
#
# The asymmetry is deliberate: error-driven nudges UP are larger than
# success-driven nudges DOWN. Bias toward conservatism, but allow the
# system to relax when things are demonstrably working.


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _recent(state: TunerState, n: int = 5) -> list[Observation]:
    if not state.history:
        return []
    return list(state.history)[-n:]


def _count(obs_list: list[Observation], outcome: Outcome) -> int:
    return sum(1 for o in obs_list if o.outcome == outcome)


def auto_tune(state: TunerState, observation: Observation) -> TunerState:
    """Append observation; apply rules; return new state.

    Rules over the last 5 observations:
      • declined ≥ 3        → threshold += 0.05  (be more conservative)
      • executed_err ≥ 2    → threshold += 0.05  (be more conservative)
      • executed_ok ≥ 4     → threshold -= 0.02  (be more eager)

    If multiple rules fire the most-conservative wins (max +Δ). Any
    threshold change is logged in adjustments with timestamp + reason.

    no_action / ignored observations don't trigger threshold moves — they
    are commentary outcomes (the prose was conversation, not a command),
    so they tell us nothing about how well the threshold is calibrated.
    """
    state.history.append(observation)

    recent = _recent(state, 5)
    if len(recent) < 5:
        # Need at least 5 observations to act — let the system warm up.
        return state

    declined = _count(recent, "declined")
    err = _count(recent, "executed_err")
    ok = _count(recent, "executed_ok")

    delta = 0.0
    reason = ""

    # Conservative pressure first — errors and declines are noisier than success.
    if err >= 2:
        delta = 0.05
        reason = f"executed_err {err}/5 — raise threshold"
    elif declined >= 3:
        delta = 0.05
        reason = f"declined {declined}/5 — raise threshold"
    elif ok >= 4:
        delta = -0.02
        reason = f"executed_ok {ok}/5 — lower threshold (more eager)"

    if delta == 0.0:
        return state

    lo, hi = state.bounds.threshold
    before = state.params.threshold
    after = _clamp(before + delta, lo, hi)
    if after == before:
        # At the bound — record nothing; the rule fired but had no effect.
        return state

    state.params = replace(state.params, threshold=after)
    state.adjustments.append(Adjustment(
        ts=observation.ts,
        field="threshold",
        before=before,
        after=after,
        reason=reason,
    ))
    return state


# ─── Aggregate stats for the monitor ─────────────────────────────────────


def aggregate(state: TunerState) -> dict:
    """Compact summary for `mlx cooperate status`. Pure: derives from history."""
    h = list(state.history)
    if not h:
        return {
            "n": 0,
            "executed_ok_rate": 0.0,
            "decline_rate": 0.0,
            "mean_fired_confidence": 0.0,
        }

    fired = [o for o in h if o.outcome in ("executed_ok", "executed_err")]
    decline = [o for o in h if o.outcome == "declined"]

    n = len(h)
    n_fired = len(fired)
    ok = sum(1 for o in fired if o.outcome == "executed_ok")

    mean_conf = (
        sum(o.intent.confidence for o in fired) / n_fired if n_fired else 0.0
    )
    return {
        "n": n,
        "executed_ok_rate": (ok / n_fired) if n_fired else 0.0,
        "decline_rate": (len(decline) / n) if n else 0.0,
        "mean_fired_confidence": mean_conf,
    }


def reset(state: TunerState) -> TunerState:
    """Wipe history and adjustments; return defaults. State is in-memory only."""
    return initial_state()


def now_ts() -> float:
    return time.time()
