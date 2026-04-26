"""Per-LoRA-layer Δ extraction and rendering.

Snapshot LoRA weights before a method runs. Snapshot again after. Diff
into one |Δ| number per attached layer (summed across q/k/v/o · lora_a/b).
Render as a bar chart so you can see WHERE the method moved the model.
"""
from __future__ import annotations

import re
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten


# Match keys like "model.layers.{i}.self_attn.q_proj.lora_a"  (or .lora_b)
_LORA_LAYER_KEY = re.compile(r"\.layers\.(\d+)\..*\.lora_[ab]\b")


def snapshot_lora(model) -> dict[str, mx.array]:
    """Return a deep copy of the model's trainable (LoRA) params, keyed by name."""
    flat = dict(tree_flatten(model.trainable_parameters()))
    # mx.array supports `mx.array(x)` to copy
    return {k: mx.array(v) for k, v in flat.items()}


def per_layer_delta(
    before: dict[str, mx.array],
    after: dict[str, mx.array],
    layer_indices: list[int],
) -> list[float]:
    """Sum |after - before| across all keys belonging to each layer index.

    Returns one float per `layer_indices` entry, in the order given.
    """
    sums: dict[int, float] = {i: 0.0 for i in layer_indices}
    for key, b in before.items():
        a = after.get(key)
        if a is None:
            continue
        m = _LORA_LAYER_KEY.search(key)
        if not m:
            continue
        idx = int(m.group(1))
        if idx not in sums:
            continue
        d = mx.sum(mx.abs(a - b))
        sums[idx] += float(d)
    return [sums[i] for i in layer_indices]


def total_delta(per_layer: list[float]) -> float:
    return float(sum(per_layer))


def render_delta_table(
    layer_indices: list[int],
    per_layer: list[float],
    *,
    bar_width: int = 24,
    indent: str = "  ",
) -> str:
    """Pretty bar chart of per-layer |Δ|. No color codes — caller may wrap."""
    if not per_layer:
        return f"{indent}(no LoRA layers)"
    peak = max(per_layer) or 1.0
    rows: list[str] = []
    for li, d in zip(layer_indices, per_layer):
        n_blocks = int(round(bar_width * (d / peak))) if peak > 0 else 0
        bar = "▮" * n_blocks + "·" * (bar_width - n_blocks)
        rows.append(f"{indent}L{li:02d}  {bar}  {d:.3e}")
    rows.append(f"{indent}{'':>4}  {'─' * bar_width}  Σ={sum(per_layer):.3e}")
    return "\n".join(rows)
