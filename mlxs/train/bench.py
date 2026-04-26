"""Hyperparameter sweep on the current cached prompt.

`:bench <hp_name> v1 v2 v3 ...` reverts to a clean LoRA snapshot, applies
the active method with each value of `<hp_name>`, records the resulting
per-layer Δ, restores the snapshot, and reports a side-by-side table.

This is the "what does this hp actually do?" tool — exactly the surface
the user asked for in 'help me tune the fine-tuning mechanisms'.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from mlx.utils import tree_unflatten

from .deltas import snapshot_lora, per_layer_delta
from .session import TrainSession
from .signals import TurnSignals


@dataclass
class SweepResult:
    hp_name: str
    value: Any
    applied: bool
    skipped_reason: str | None
    total_delta: float
    per_layer_delta: list[float]
    extra: dict


def _restore(model, snapshot: dict) -> None:
    nested = tree_unflatten(list(snapshot.items()))
    model.update(nested)
    mx.eval(model.parameters())


def sweep_hp(method, session: TrainSession, signals: TurnSignals,
             hp_name: str, values: list[Any]) -> list[SweepResult]:
    """Apply `method` once per value of `hp_name`, restoring LoRA between."""
    if hp_name not in method.hp:
        raise KeyError(f"{method.name} has no hp {hp_name!r}")
    original_value = method.hp[hp_name]
    snapshot = snapshot_lora(session.model)
    results: list[SweepResult] = []
    try:
        for v in values:
            method.hp[hp_name] = v
            try:
                r = method.apply(session, signals)
            except Exception as e:
                results.append(SweepResult(
                    hp_name=hp_name, value=v, applied=False,
                    skipped_reason=f"{type(e).__name__}: {e}",
                    total_delta=0.0, per_layer_delta=[], extra={},
                ))
                _restore(session.model, snapshot)
                continue
            applied = bool(r.get("applied"))
            if applied:
                after = snapshot_lora(session.model)
                per = per_layer_delta(snapshot, after, session.lora_layer_indices())
                tot = float(sum(per))
            else:
                per = [0.0] * session.lora_num_layers
                tot = 0.0
            results.append(SweepResult(
                hp_name=hp_name, value=v, applied=applied,
                skipped_reason=r.get("skipped_reason"),
                total_delta=tot, per_layer_delta=per,
                extra={k: v_ for k, v_ in (r.get("extra") or {}).items()
                       if not isinstance(v_, (list, dict))},
            ))
            _restore(session.model, snapshot)
    finally:
        method.hp[hp_name] = original_value
        _restore(session.model, snapshot)
    return results


def render_sweep(results: list[SweepResult], *, indent: str = "  ") -> str:
    rows = [f"{indent}{'value':<14}  {'applied':<8}  {'total |Δ|':<14}  reason / extra"]
    rows.append(f"{indent}{'─'*14}  {'─'*8}  {'─'*14}  {'─'*40}")
    for r in results:
        applied_s = "yes" if r.applied else "no"
        if r.applied:
            tail = "  ".join(f"{k}={v}" for k, v in r.extra.items())
        else:
            tail = (r.skipped_reason or "")[:60]
        rows.append(f"{indent}{str(r.value):<14}  {applied_s:<8}  {r.total_delta:<14.3e}  {tail}")
    return "\n".join(rows)
