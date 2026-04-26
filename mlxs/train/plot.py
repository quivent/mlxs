"""Tiny terminal plotting — sparklines and bar tracks.

Just enough to render a Δ-over-time view inside :plot or the report.
No matplotlib, no imagemagick, no non-stdlib deps.
"""
from __future__ import annotations

import math


_SPARK_BARS = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float], *, log: bool = False, blank: str = "·") -> str:
    """ASCII sparkline. Zero/negative values render as `blank`.

    `log=True` switches to log10 scale (helpful for Δ values that span
    several orders of magnitude).
    """
    if not values:
        return ""
    nz = [v for v in values if v and v > 0]
    if not nz:
        return blank * len(values)
    if log:
        scaled = [math.log10(v) if v > 0 else None for v in values]
        finite = [s for s in scaled if s is not None]
        lo, hi = min(finite), max(finite)
    else:
        scaled = list(values)
        finite = [s for s in scaled if s is not None and s > 0]
        lo, hi = min(finite), max(finite)
    span = hi - lo if hi > lo else 1.0
    out = []
    n_bars = len(_SPARK_BARS)
    for v, s in zip(values, scaled):
        if s is None or v <= 0:
            out.append(blank)
            continue
        idx = int(round((s - lo) / span * (n_bars - 1)))
        idx = max(0, min(n_bars - 1, idx))
        out.append(_SPARK_BARS[idx])
    return "".join(out)


def bar_track(value: float, peak: float, *, width: int = 24,
              fill: str = "▮", empty: str = "·") -> str:
    if peak <= 0:
        return empty * width
    n = int(round(width * max(0.0, value) / peak))
    return fill * n + empty * (width - n)


def histogram(per_layer_total: list[float], *, layer_indices: list[int] | None = None,
              width: int = 24) -> str:
    """Vertical bar chart of cumulative |Δ| per layer."""
    if not per_layer_total:
        return ""
    peak = max(per_layer_total) or 1.0
    rows = []
    if layer_indices is None:
        layer_indices = list(range(len(per_layer_total)))
    for li, v in zip(layer_indices, per_layer_total):
        rows.append(f"  L{li:02d} {bar_track(v, peak, width=width)} {v:.3e}")
    return "\n".join(rows)
