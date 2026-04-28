"""dispatcher — the bridge.

Takes Llama prose + TunerState + history, runs the interpreter, decides
per the threshold whether to execute, observes the outcome, folds the
observation back via auto_tune.

Pure from the caller's perspective: state goes in, state comes out. The
caller owns where state lives (the CLI keeps it in module-level memory
for the life of the process).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Union

from mlxs.cooperate.interpreter import Intent, interpret
from mlxs.cooperate.params import (
    Observation,
    Outcome,
    TunerState,
    auto_tune,
    now_ts,
)


@dataclass(frozen=True)
class Executed:
    intent: Intent
    outcome: Outcome  # "executed_ok" | "executed_err"
    detail: str = ""


@dataclass(frozen=True)
class NoAction:
    intent: Intent  # action is None — commentary, narration, etc.


@dataclass(frozen=True)
class DeclinedByThreshold:
    intent: Intent
    threshold: float


Dispatch = Union[Executed, NoAction, DeclinedByThreshold]


# ExecuteFn signature: (intent) → ("executed_ok"|"executed_err", detail)
ExecuteFn = Callable[[Intent], tuple[Literal["executed_ok", "executed_err"], str]]


def dispatch(
    prose: str,
    state: TunerState,
    *,
    history: list[dict] | None = None,
    execute: ExecuteFn | None = None,
) -> tuple[Dispatch, TunerState]:
    """Interpret prose; gate on threshold; observe outcome; auto-tune.

    Returns the dispatch result and the (possibly updated) TunerState.
    The caller threads state through subsequent calls.

    `execute` is the side-effect runner the caller provides. If absent,
    confirmed intents are reported as NoAction-equivalent (we still log
    an "ignored" observation so the auto-tuner has signal). This keeps
    the dispatcher itself pure and testable.
    """
    intent = interpret(prose, params=state.params, history=history or [])

    # No action implied — commentary / narration / question for the human.
    if intent.action is None:
        obs = Observation(intent=intent, outcome="no_action", ts=now_ts())
        new_state = auto_tune(state, obs)
        return NoAction(intent=intent), new_state

    # Threshold gate. Confidence below threshold → declined; the auto-tuner
    # uses the rate of declines to decide whether to lower threshold.
    if intent.confidence < state.params.threshold:
        obs = Observation(intent=intent, outcome="declined", ts=now_ts())
        new_state = auto_tune(state, obs)
        return DeclinedByThreshold(
            intent=intent,
            threshold=state.params.threshold,
        ), new_state

    # Above threshold — fire (or ignore, if no executor provided).
    if execute is None:
        obs = Observation(intent=intent, outcome="ignored", ts=now_ts())
        new_state = auto_tune(state, obs)
        return NoAction(intent=intent), new_state

    outcome, detail = execute(intent)
    obs = Observation(intent=intent, outcome=outcome, ts=now_ts())
    new_state = auto_tune(state, obs)
    return Executed(intent=intent, outcome=outcome, detail=detail), new_state
