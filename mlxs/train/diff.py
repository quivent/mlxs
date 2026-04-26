"""mlx train diff — cross-adapter layer × projection breakdown.

Loads two safetensors adapters and reports |adapter_a − adapter_b| at
the granularity of (layer, projection, lora_a/b). Renders as a per-layer
table plus a per-projection summary, and a top-K most-divergent rows.

Useful for: "where in the network is mind A different from mind B?"
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import mlx.core as mx

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)
from .plot import bar_track


_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")
_LORA_KEY = re.compile(r"\.layers\.(\d+)\..*\.(q_proj|k_proj|v_proj|o_proj)\.(?:.*\.)?lora_([ab])\b")


def _load_weights(name_or_path: str) -> tuple[Path, dict[str, mx.array]]:
    from .inhabit import resolve_adapter
    sf = resolve_adapter(name_or_path)
    if sf is None:
        raise FileNotFoundError(f"adapter not found: {name_or_path}")
    return sf, mx.load(str(sf))


def diff_breakdown(a: dict[str, mx.array],
                   b: dict[str, mx.array]) -> dict[tuple[int, str, str], float]:
    """Return a dict of (layer_idx, proj, ab) → Σ|a-b| for matching keys."""
    out: dict[tuple[int, str, str], float] = {}
    for k in sorted(a.keys()):
        if k not in b:
            continue
        m = _LORA_KEY.search(k)
        if not m:
            continue
        layer = int(m.group(1))
        proj = m.group(2)
        ab = m.group(3)
        if a[k].shape != b[k].shape:
            continue
        d = float(mx.sum(mx.abs(a[k] - b[k])))
        out[(layer, proj, ab)] = out.get((layer, proj, ab), 0.0) + d
    return out


def _per_layer_total(diff: dict[tuple[int, str, str], float]) -> dict[int, float]:
    out: dict[int, float] = defaultdict(float)
    for (layer, _proj, _ab), v in diff.items():
        out[layer] += v
    return dict(out)


def _per_projection_total(diff: dict[tuple[int, str, str], float]) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for (_layer, proj, _ab), v in diff.items():
        out[proj] += v
    return dict(out)


def _render_layer_table(diff: dict[tuple[int, str, str], float]) -> str:
    layers = sorted({l for (l, _p, _a) in diff})
    if not layers:
        return "  (no overlapping LoRA keys)"
    per = _per_layer_total(diff)
    peak = max(per.values()) or 1.0
    rows: list[str] = []
    rows.append("  " + " " * 6 + "q.a    q.b    k.a    k.b    v.a    v.b    o.a    o.b      TOT")
    rows.append("  " + " " * 6 + "─" * 70)
    for l in layers:
        cells: list[str] = []
        for p in _PROJ_NAMES:
            for ab in ("a", "b"):
                v = diff.get((l, p, ab), 0.0)
                cells.append(f"{v:6.1e}" if v else "    ·   ")
        tot = per[l]
        bar = bar_track(tot, peak, width=12)
        rows.append(f"  L{l:02d}  " + " ".join(cells) + f"   {bar} {tot:.2e}")
    return "\n".join(rows)


def _render_projection_summary(diff: dict[tuple[int, str, str], float]) -> str:
    per = _per_projection_total(diff)
    if not per:
        return ""
    total = sum(per.values()) or 1.0
    rows: list[str] = ["  Projection summary  (Σ|Δ| across all layers)"]
    width = max(len(p) for p in per) if per else 4
    for p in _PROJ_NAMES:
        v = per.get(p, 0.0)
        pct = 100 * v / total
        bar = bar_track(v, max(per.values()), width=20)
        rows.append(f"    {p.ljust(width)}  {bar}  {v:.3e}  ({pct:.1f}%)")
    return "\n".join(rows)


def _render_top_k(diff: dict[tuple[int, str, str], float], k: int = 8) -> str:
    items = sorted(diff.items(), key=lambda t: -t[1])[:k]
    if not items:
        return ""
    rows: list[str] = [f"  Top {k} divergent (layer.projection.lora_x)"]
    width = max(len(f"L{l:02d}.{p}.lora_{ab}") for (l, p, ab), _ in items)
    for (l, p, ab), v in items:
        key = f"L{l:02d}.{p}.lora_{ab}"
        rows.append(f"    {key.ljust(width)}  {v:.3e}")
    return "\n".join(rows)


def _cmd_train_diff(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train diff", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("a", nargs="?")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0
    if not args.a or not args.b:
        print(_red("diff needs two adapter names (or paths)"), file=sys.stderr)
        return 1

    try:
        sf_a, wa = _load_weights(args.a)
        sf_b, wb = _load_weights(args.b)
    except FileNotFoundError as e:
        print(_red(str(e)), file=sys.stderr)
        return 1

    print(_bold(_cyan("[train diff]")))
    print(_dim(f"  A: {sf_a}"))
    print(_dim(f"  B: {sf_b}"))
    print()

    diff = diff_breakdown(wa, wb)
    if not diff:
        print(_yellow("no overlapping LoRA keys between the two adapters"))
        return 1

    total = sum(diff.values())
    print(_bold(_yellow(f"Σ|Δ| total = {total:.3e}")))
    print()
    print(_render_projection_summary(diff))
    print()
    print(_render_top_k(diff, k=args.top))
    print()
    print(_render_layer_table(diff))
    return 0


def _print_help() -> None:
    print(_bold("mlx train diff") + " — cross-adapter layer × projection breakdown")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train diff douglas_hofstadter claude_shannon")
    print("  mlx train diff trio /path/to/some/adapter.safetensors")
    print("  mlx train diff --top 16 hofstadter shannon")
