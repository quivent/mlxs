"""mlx train merge — adapter arithmetic.

Combines N LoRA adapters tensor-by-tensor. v0 modes:

  mean              merged = mean(adapters)
  weighted          merged = Σ w_i · adapter_i  (normalized)
  difference        merged = a - b   (what makes a different from b)
  interpolate       merged = (1-α)·a + α·b   (slide between two minds)

Important: per (b), the result is NOT the 65th. The 65th is
to-be-discovered. This is a primitive — the simplest possible synthesis
shape — that the eventual 65th will need to *outperform* on the
observation tools (compare/choir/shuffle).

Usage:
  mlx train merge --mode mean --out merged hofstadter shannon feynman
  mlx train merge --mode weighted --weights 0.5,0.3,0.2 --out blend hofstadter shannon feynman
  mlx train merge --mode difference --out diff_hf_sh hofstadter shannon
  mlx train merge --mode interpolate --alpha 0.7 --out h7_s3 hofstadter shannon
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


_MERGED_ROOT = Path.home() / ".mlx" / "adapters" / "merged"


# ─── Core math ────────────────────────────────────────────────────────────

def merge_mean(adapters: list[dict[str, mx.array]]) -> dict[str, mx.array]:
    if not adapters:
        return {}
    keys = sorted(adapters[0].keys())
    out: dict[str, mx.array] = {}
    n = len(adapters)
    for k in keys:
        if not all(k in a for a in adapters):
            continue
        if not all(a[k].shape == adapters[0][k].shape for a in adapters):
            raise ValueError(f"shape mismatch on key {k}")
        s = adapters[0][k]
        for a in adapters[1:]:
            s = s + a[k]
        out[k] = s / n
    return out


def merge_weighted(adapters: list[dict[str, mx.array]],
                   weights: list[float]) -> dict[str, mx.array]:
    if len(adapters) != len(weights):
        raise ValueError("weights length must match adapters length")
    if not adapters:
        return {}
    total_w = sum(weights)
    if total_w == 0:
        raise ValueError("weights sum to zero")
    norm = [w / total_w for w in weights]
    keys = sorted(adapters[0].keys())
    out: dict[str, mx.array] = {}
    for k in keys:
        if not all(k in a for a in adapters):
            continue
        if not all(a[k].shape == adapters[0][k].shape for a in adapters):
            raise ValueError(f"shape mismatch on key {k}")
        s = norm[0] * adapters[0][k]
        for a, w in zip(adapters[1:], norm[1:]):
            s = s + w * a[k]
        out[k] = s
    return out


def merge_difference(a: dict[str, mx.array], b: dict[str, mx.array]) -> dict[str, mx.array]:
    out: dict[str, mx.array] = {}
    for k in sorted(a.keys()):
        if k not in b:
            continue
        if a[k].shape != b[k].shape:
            raise ValueError(f"shape mismatch on key {k}")
        out[k] = a[k] - b[k]
    return out


def merge_interpolate(a: dict[str, mx.array], b: dict[str, mx.array],
                      alpha: float) -> dict[str, mx.array]:
    return merge_weighted([a, b], [1.0 - alpha, alpha])


# ─── Adapter loading ──────────────────────────────────────────────────────

def _load_adapter(name_or_path: str) -> tuple[Path, dict[str, mx.array]]:
    from .inhabit import resolve_adapter
    sf = resolve_adapter(name_or_path)
    if sf is None:
        raise FileNotFoundError(f"adapter not found: {name_or_path}")
    weights = mx.load(str(sf))
    return sf, weights


# ─── CLI ──────────────────────────────────────────────────────────────────

def _cmd_train_merge(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train merge", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--mode", choices=("mean", "weighted", "difference", "interpolate"),
                    default="mean")
    ap.add_argument("--weights", default=None,
                    help="Comma-separated weights (for --mode weighted)")
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="Interpolation factor (for --mode interpolate); 0=A, 1=B")
    ap.add_argument("--out", default=None,
                    help="Output adapter name; default: 'merged_<mode>_<timestamp>'")
    ap.add_argument("names", nargs="*",
                    help="Adapter names (or paths). 2+ for mean/weighted; exactly 2 for difference/interpolate")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0
    if not args.names:
        print(_red("merge needs at least 2 adapter names"), file=sys.stderr)
        return 1

    if args.mode in ("difference", "interpolate") and len(args.names) != 2:
        print(_red(f"--mode {args.mode} requires exactly 2 adapters"), file=sys.stderr)
        return 1
    if args.mode in ("mean", "weighted") and len(args.names) < 2:
        print(_red(f"--mode {args.mode} requires at least 2 adapters"), file=sys.stderr)
        return 1

    paths: list[Path] = []
    weights: list[dict[str, mx.array]] = []
    for n in args.names:
        try:
            sf, w = _load_adapter(n)
        except FileNotFoundError as e:
            print(_red(str(e)), file=sys.stderr)
            return 1
        paths.append(sf)
        weights.append(w)
        print(_dim(f"  loaded {n}: {len(w)} tensors  ({sf})"))

    try:
        if args.mode == "mean":
            merged = merge_mean(weights)
        elif args.mode == "weighted":
            if args.weights:
                ws = [float(x) for x in args.weights.split(",")]
            else:
                ws = [1.0] * len(weights)
            merged = merge_weighted(weights, ws)
        elif args.mode == "difference":
            merged = merge_difference(weights[0], weights[1])
        elif args.mode == "interpolate":
            merged = merge_interpolate(weights[0], weights[1], args.alpha)
        else:
            print(_red(f"unknown mode: {args.mode}"), file=sys.stderr)
            return 2
    except Exception as e:
        print(_red(f"merge failed: {type(e).__name__}: {e}"), file=sys.stderr)
        return 1

    out_name = args.out or f"merged_{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = _MERGED_ROOT / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    sf_out = out_dir / "adapter.safetensors"
    mx.save_safetensors(str(sf_out), merged)

    meta = {
        "mode": args.mode,
        "sources": [str(p) for p in paths],
        "weights": args.weights,
        "alpha": args.alpha if args.mode == "interpolate" else None,
        "n_tensors": len(merged),
        "merged_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out_dir / "merge_metadata.json").write_text(json.dumps(meta, indent=2))

    print()
    print(_green(f"merged → {sf_out}"))
    print(_dim(f"  {len(merged)} tensors  ·  mode={args.mode}"))
    print(_dim(f"  inhabit it: mlx train inhabit {out_dir}"))
    return 0


def _print_help() -> None:
    print(_bold("mlx train merge") + " — adapter arithmetic")
    print()
    print(_bold(_yellow("Modes")))
    print("  mean         merged = mean(adapters)         (≥2 adapters)")
    print("  weighted     merged = Σ wᵢ · adapterᵢ         (--weights w1,w2,...)")
    print("  difference   merged = a - b                   (exactly 2)")
    print("  interpolate  merged = (1-α)·a + α·b           (exactly 2; --alpha)")
    print()
    print(_bold(_yellow("Examples")))
    print("  mlx train merge --mode mean --out blend hofstadter shannon feynman")
    print("  mlx train merge --mode weighted --weights 0.5,0.3,0.2 hofstadter shannon feynman")
    print("  mlx train merge --mode interpolate --alpha 0.7 hofstadter feynman")
    print("  mlx train merge --mode difference --out hf-minus-sh hofstadter shannon")
    print()
    print(_dim(f"  output: {_MERGED_ROOT}/<out>/adapter.safetensors"))
