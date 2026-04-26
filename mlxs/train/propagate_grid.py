"""mlx train propagate-grid — exhaustive ablation of the propagate method.

Runs all 36 combinations of (granularity × source × apply_mode) on the
SAME prompt against a single loaded model, with the LoRA snapshot
restored between every variant. Reports a comparison table sorted by
total |Δ|.

Useful when you want to know which of the propagate's 36 sub-variants
is worth promoting to the auto bandit's method pool.
"""
from __future__ import annotations

import argparse
import sys
import time
from itertools import product
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


GRANULARITIES = ("layer", "matrix", "vector", "connectivity")
SOURCES = ("v", "k", "kv")
APPLY_MODES = ("scalar_add", "relative", "weight_aligned")


def _restore(model, snapshot: dict) -> None:
    nested = tree_unflatten(list(snapshot.items()))
    model.update(nested)
    mx.eval(model.parameters())


def _cmd_train_propagate_grid(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train propagate-grid", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--prompt", default="What is consciousness?",
                    help="Prompt to drive the cache")
    ap.add_argument("--system", default=None)
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--granularities", default=",".join(GRANULARITIES))
    ap.add_argument("--sources", default=",".join(SOURCES))
    ap.add_argument("--apply-modes", default=",".join(APPLY_MODES))
    ap.add_argument("--top", type=int, default=20,
                    help="Show only the top-K variants by |Δ| (default: 20)")
    args = ap.parse_args(argv)
    if args.help:
        _print_help()
        return 0

    grans = [g for g in args.granularities.split(",") if g.strip()]
    srcs = [s for s in args.sources.split(",") if s.strip()]
    modes = [m for m in args.apply_modes.split(",") if m.strip()]
    bad_g = [g for g in grans if g not in GRANULARITIES]
    bad_s = [s for s in srcs if s not in SOURCES]
    bad_m = [m for m in modes if m not in APPLY_MODES]
    if bad_g or bad_s or bad_m:
        print(_red(f"unknown options: granularities={bad_g} sources={bad_s} apply_modes={bad_m}"),
              file=sys.stderr)
        return 1
    n_combos = len(grans) * len(srcs) * len(modes)
    print(_bold(_cyan("[propagate-grid]")) +
          _dim(f"  {n_combos} variants will be tested on one prompt"))

    # Load model + LoRA + generate once to fill cache
    from mlxs.models_registry import resolve as _resolve_model
    from mlx_lm import load
    from mlx_lm.tuner import linear_to_lora_layers
    from mlx_lm.models.cache import make_prompt_cache
    from .session import TrainSession
    from .signals import TurnSignals, metacog_score
    from .generate import turn as run_turn
    from .deltas import snapshot_lora, per_layer_delta, total_delta as sum_delta
    from .methods.propagate import PropagateMethod

    repo = _resolve_model(args.model)
    print(_dim(f"  loading {repo}..."))
    model, tokenizer = load(repo)
    n_total = len(model.model.layers)
    linear_to_lora_layers(model, args.num_layers, {
        "rank": args.rank, "scale": args.scale, "dropout": 0.0,
    })

    cache = make_prompt_cache(model)
    print(_dim(f"  generating cache from prompt..."))
    gen = run_turn(
        model=model, tokenizer=tokenizer, cache=cache,
        user=args.prompt, system=args.system, is_first_turn=True,
        max_tokens=args.max_tokens, temperature=args.temp, top_p=1.0,
    )
    n_meta, hits = metacog_score(gen["response_text"])
    print(_dim(f"  generated {gen['n_response_tokens']} tokens · "
              f"metacog={n_meta} · {gen['tps']:.1f} tps"))

    # Build session + signals
    from pathlib import Path as _P
    run_dir = _P("/tmp") / f"propagate_grid_{int(time.time())}"
    run_dir.mkdir(exist_ok=True)
    session = TrainSession(
        model=model, tokenizer=tokenizer,
        model_alias=args.model, model_repo=repo,
        n_total_layers=n_total, lora_num_layers=args.num_layers,
        lora_rank=args.rank, lora_scale=args.scale, lora_dropout=0.0,
        run_dir=run_dir, adapter_path=None, system=args.system,
    )
    signals = TurnSignals(
        prompt=args.prompt, response_text=gen["response_text"],
        response_tokens=gen["response_tokens"],
        n_response_tokens=gen["n_response_tokens"],
        elapsed_s=gen["elapsed_s"], tps=gen["tps"], cache=cache,
        entropies=gen["entropies"], confidences=gen["confidences"],
        metacog_n=n_meta, metacog_hits=hits,
    )

    # Snapshot
    snapshot = snapshot_lora(model)

    method = PropagateMethod()

    results: list[dict] = []
    for i, (g, s, m) in enumerate(product(grans, srcs, modes), 1):
        method.hp["granularity"] = g
        method.hp["source"] = s
        method.hp["apply_mode"] = m
        method.hp["lr"] = args.lr
        try:
            r = method.apply(session, signals)
        except Exception as e:
            r = {"applied": False, "skipped_reason": f"{type(e).__name__}: {e}", "extra": {}}
        applied = bool(r.get("applied"))
        if applied:
            after = snapshot_lora(model)
            per = per_layer_delta(snapshot, after, session.lora_layer_indices())
            tot = sum_delta(per)
        else:
            tot = 0.0
        results.append({
            "granularity": g, "source": s, "apply_mode": m,
            "applied": applied, "total_delta": tot,
            "reason": r.get("skipped_reason"),
        })
        _restore(model, snapshot)
        if i % 6 == 0 or i == n_combos:
            print(_dim(f"  ...{i}/{n_combos} done"))

    # Sort by |Δ|
    results.sort(key=lambda r: -r["total_delta"])
    top = results[: args.top]

    # ── Auto-record findings into the mind ───────────────────────────────
    # The system records its own empirical findings — that's the whole point.
    try:
        from . import mind as M
        # Top stable variant
        finite = [r for r in results
                  if r["applied"] and r["total_delta"] != float("inf")
                  and r["total_delta"] != 0.0]
        if finite:
            best = finite[0]
            M.observe.pattern(
                kind="propagate_grid_winner",
                target=None, method="propagate",
                description=(
                    f"propagate-grid (lr={args.lr}, prompt={args.prompt!r}): "
                    f"top stable variant is "
                    f"granularity={best['granularity']}/source={best['source']}/"
                    f"apply_mode={best['apply_mode']}, |Δ|={best['total_delta']:.3e}"
                ),
                confidence=0.7,
                n_observations=len(results),
            )
        # Unstable subspace
        unstable = [r for r in results if r["total_delta"] == float("inf")]
        if unstable:
            patterns = sorted({(r["granularity"], r["source"], r["apply_mode"])
                              for r in unstable})
            M.observe.pattern(
                kind="propagate_grid_unstable",
                target=None, method="propagate",
                description=(
                    f"propagate-grid (lr={args.lr}): {len(unstable)} variant(s) "
                    f"produced |Δ|=∞ — instability points: "
                    f"{', '.join(f'{g}/{s}/{m}' for g, s, m in patterns[:6])}"
                ),
                confidence=1.0,
                n_observations=len(unstable),
            )
    except Exception:
        pass  # never let auto-recording break the user-facing output

    print()
    print(_bold(_yellow("RESULTS  (sorted by |Δ|)")))
    print(f"  {'granularity':12s}  {'src':3s}  {'apply_mode':14s}  {'|Δ|':>10s}  status")
    print("  " + "─" * 60)
    for r in top:
        status = _green("✓") if r["applied"] else _red("✗")
        print(f"  {r['granularity']:12s}  {r['source']:3s}  {r['apply_mode']:14s}  "
              f"{r['total_delta']:10.3e}  {status}")

    if len(results) > args.top:
        print(_dim(f"  ... +{len(results) - args.top} more not shown (use --top to expand)"))
    return 0


def _print_help() -> None:
    print(_bold("mlx train propagate-grid") + " — ablation across all propagate variants")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train propagate-grid                            36 combos on default prompt")
    print("  mlx train propagate-grid --prompt 'What is information?'")
    print("  mlx train propagate-grid --granularities layer,matrix --sources v")
    print("  mlx train propagate-grid --top 10")
    print()
    print(_dim("  shows which (granularity, source, apply_mode) tuples produce the largest |Δ|."))
