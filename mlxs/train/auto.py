"""mlx train auto — autonomous self-tuning training loop.

Three layers, per the spec:

  1. POLICY — bandit picks method/hp every turn; eval-gate undoes regressions.
  2. TEACHES ITSELF TO TEACH — every session reads warm-start arms from
     `~/.mlx/train/auto/history.jsonl` so it doesn't relearn what prior
     sessions discovered.
  3. TEACHES YOU HOW TO TEACH IT — every session emits a markdown report
     of what it noticed, recommendations for hp defaults, and the patterns
     it sees across runs.

Usage:
  mlx train auto --mind douglas_hofstadter --turns 50 --eval-every 10
  mlx train auto --mind shannon --methods gradient_lora,wave,mirror_descent
  mlx train auto --learnings              # show accumulated learnings
  mlx train auto --reset-learnings        # wipe history & start fresh

Per-turn algorithm:
  1. Pick method via ε-greedy bandit (ε=0.2 by default).
  2. Snapshot LoRA, encode the next prompt, generate, capture signals.
  3. Apply method.
  4. Eval (every --eval-every turns; default 10) → voice-fidelity shift.
  5. If shift < -regression_threshold: undo to snapshot. Reward = -1.
     Else: keep. Reward = clip(shift × scale, -1, +1).
  6. Update bandit with reward.
  7. Append turn to history.jsonl.

At session end:
  - Aggregate this session into a summary.
  - Re-render ~/.mlx/train/auto/learnings.md from full history.
  - Print the session's own report to stdout.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta,
)


_AUTO_RUN_ROOT = Path.home() / ".mlx" / "train" / "auto" / "runs"


# ─── Bandit ───────────────────────────────────────────────────────────────

@dataclass
class ArmStats:
    n: int = 0
    sum_reward: float = 0.0

    @property
    def mean(self) -> float:
        return self.sum_reward / self.n if self.n else 0.0


class Bandit:
    """ε-greedy multi-armed bandit over method names. Warm-startable."""

    def __init__(self, arms: list[str], *, epsilon: float = 0.2,
                 warm_start: dict[str, tuple[int, float]] | None = None,
                 seed: int = 42):
        self.arms = arms
        self.stats: dict[str, ArmStats] = {a: ArmStats() for a in arms}
        if warm_start:
            for a, (n, s) in warm_start.items():
                if a in self.stats:
                    self.stats[a] = ArmStats(n=n, sum_reward=s)
        self.epsilon = epsilon
        self.rng = random.Random(seed)

    def pick(self) -> str:
        # If any arm is unpulled, pull it first (cold-start exploration).
        unpulled = [a for a in self.arms if self.stats[a].n == 0]
        if unpulled:
            return self.rng.choice(unpulled)
        # ε-greedy
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.arms)
        # Greedy: max mean reward
        return max(self.arms, key=lambda a: self.stats[a].mean)

    def update(self, arm: str, reward: float) -> None:
        s = self.stats[arm]
        s.n += 1
        s.sum_reward += reward

    def snapshot(self) -> dict[str, ArmStats]:
        return {a: ArmStats(n=s.n, sum_reward=s.sum_reward) for a, s in self.stats.items()}


# ─── Run loop ─────────────────────────────────────────────────────────────

@dataclass
class AutoConfig:
    target_kind: str             # "mind" | "operator" | "explore"
    target: str                  # mind name / operator name (or "" for explore)
    methods: list[str]
    turns: int = 50
    eval_every: int = 10
    regression_threshold: float = 0.02
    epsilon: float = 0.2
    seed: int = 42
    model_alias: str = "llama-tiny"
    num_layers: int = 16
    rank: int = 32
    scale: float = 20.0
    max_tokens: int = 128
    temperature: float = 0.6
    reward_scale: float = 50.0  # shift × this is reward (clipped to [-1, 1])
    eval_mode: str = "bigram"   # "bigram" | "marker" | "embedding" | "composite"


@dataclass
class TurnRecord:
    session_id: str
    turn: int
    target: str
    method: str
    hp: dict
    total_delta: float
    metacog_n: int
    shift: float | None
    reward: float
    action: str             # "kept" | "undo" | "skipped"
    skipped_reason: str | None
    ts: float


def _resolve_target_corpus(cfg: AutoConfig) -> tuple[str | None, list[str]]:
    """Return (system_text, prompts) for the target.

    For mind: load IDENTITY.md and prompts from minds.discover_minds.
    For operator: from operator.discover_projects.
    For explore: empty system, default battery.
    """
    if cfg.target_kind == "mind":
        from .minds import discover_minds, system_for, prompts_for
        ms = {m["name"]: m for m in discover_minds()}
        if cfg.target not in ms:
            return None, []
        m = ms[cfg.target]
        return system_for(m), prompts_for(m)
    if cfg.target_kind == "operator":
        from .operator import discover_projects, system_for as op_system_for, prompts_for as op_prompts_for
        ps = {p["name"]: p for p in discover_projects()}
        if cfg.target not in ps:
            return None, []
        p = ps[cfg.target]
        return op_system_for(p), op_prompts_for(p)
    # explore
    return None, [
        "What is consciousness?",
        "What is information?",
        "Why do paradoxes matter?",
        "How does meaning emerge from matter?",
    ]


def _quick_eval_shift(model, tokenizer, target_corpus_text: str,
                      probes: list[str], temperature: float, max_tokens: int,
                      base_responses_cache: list[str] | None = None,
                      mode: str = "bigram",
                      ) -> tuple[float, list[str]]:
    """Run probes through the (currently-LoRA'd) model + return shift vs base.

    base_responses are computed once at session start and cached.
    Returns (shift, current_responses).
    """
    from .inhabit import _gen
    from .eval_modes import score_many
    cur: list[str] = []
    for p in probes:
        text, _, _ = _gen(model, tokenizer, p, system=None,
                          max_tokens=max_tokens, temperature=temperature)
        cur.append(text)
    cur_score = score_many(cur, target_corpus_text, mode=mode,
                           model=model, tokenizer=tokenizer)
    base_score = score_many(base_responses_cache or [], target_corpus_text,
                            mode=mode, model=model, tokenizer=tokenizer)
    shift = cur_score["mean"] - base_score["mean"]
    return shift, cur


def _restore_snapshot(model, snapshot: dict) -> None:
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    nested = tree_unflatten(list(snapshot.items()))
    model.update(nested)
    mx.eval(model.parameters())


def run_session(cfg: AutoConfig) -> dict:
    """Run one autonomous session. Returns a summary dict."""
    from . import learnings, awareness, mind as M
    from .session import TrainSession
    from .signals import TurnSignals, metacog_score
    from .deltas import snapshot_lora, per_layer_delta, total_delta as sum_delta
    from .generate import turn as run_turn
    from .methods import has_method, get_method
    from .snapshot import make_run_dir, write_adapter_config, save_lora
    from .evaluate import _bigrams, held_out_text
    from .inhabit import _gen
    from mlxs.models_registry import resolve as _resolve_model
    from mlx_lm import load
    from mlx_lm.tuner import linear_to_lora_layers
    from mlx_lm.models.cache import make_prompt_cache
    import mlx.core as mx

    # Pre-flight memory check before model load
    ok, reason = awareness.can_load_safely(cfg.model_alias)
    if not ok:
        print(_red(f"[auto] refusing to load: {reason}"), file=sys.stderr)
        print(_dim(f"  see `mlx train aware` for state, --cleanup to free heartbeats"),
              file=sys.stderr)
        return {"error": "memory_pressure", "detail": reason}
    print(_dim(f"  pre-flight: {reason}"))

    # Load model + LoRA (with heartbeat tracking)
    repo = _resolve_model(cfg.model_alias)
    print(_bold(_cyan("[auto]")) + _dim(f"  loading {repo}"))
    model, tokenizer = load(repo)
    n_total = len(model.model.layers)
    linear_to_lora_layers(model, cfg.num_layers, {
        "rank": cfg.rank, "scale": cfg.scale, "dropout": 0.0,
    })

    # Resolve target corpus & probes
    sys_text, prompts = _resolve_target_corpus(cfg)
    if not prompts:
        print(_red(f"target not resolvable: {cfg.target_kind}/{cfg.target}"),
              file=sys.stderr)
        return {"error": "target_not_resolvable"}
    target_corpus = held_out_text(cfg.target) if cfg.target_kind == "mind" else None

    # Run dir
    session_id = uuid.uuid4().hex[:8]
    run_dir = make_run_dir(_AUTO_RUN_ROOT)
    write_adapter_config(
        run_dir, model_repo=repo, num_layers=cfg.num_layers,
        rank=cfg.rank, scale=cfg.scale, dropout=0.0,
        extras={
            "auto_session_id": session_id,
            "auto_target_kind": cfg.target_kind,
            "auto_target": cfg.target,
            "model_alias": cfg.model_alias,
        },
    )

    # Bandit warm-start from history
    warm = learnings.warm_start_for(cfg.target) if cfg.target else {}
    warm_active = {k: v for k, v in warm.items() if k in cfg.methods}
    bandit = Bandit(cfg.methods, epsilon=cfg.epsilon, warm_start=warm_active, seed=cfg.seed)
    if warm_active:
        print(_dim(f"  warm-start: {len(warm_active)} arms from prior sessions on '{cfg.target}'"))
    else:
        print(_dim("  cold start (no prior sessions on this target)"))

    # Wrap as a TrainSession for method.apply()
    session = TrainSession(
        model=model, tokenizer=tokenizer,
        model_alias=cfg.model_alias, model_repo=repo,
        n_total_layers=n_total, lora_num_layers=cfg.num_layers,
        lora_rank=cfg.rank, lora_scale=cfg.scale, lora_dropout=0.0,
        run_dir=run_dir, adapter_path=None, system=sys_text,
    )

    # Compute base responses once (LoRA still zeroed).
    base_responses: list[str] | None = None
    if target_corpus and cfg.target_kind == "mind":
        print(_dim(f"  baseline run for shift measurement..."))
        base_responses = []
        for p in prompts[:6]:
            t, _, _ = _gen(model, tokenizer, p, system=None,
                           max_tokens=cfg.max_tokens, temperature=cfg.temperature)
            base_responses.append(t)

    # Heartbeat — keeps `mlx train aware` honest about what we're doing.
    # Wrapped in try/finally below so KeyboardInterrupt doesn't leave a
    # status="running" heartbeat orphaned.
    hb = awareness.Heartbeat(
        session_id=session_id, role="auto", model=cfg.model_alias,
        current={"target": cfg.target, "target_kind": cfg.target_kind, "turn": 0},
    )
    hb.write()
    last_hb_ts = time.time()
    interrupted = False

    # Persistent mind — every event lands as a structured row.
    M.observe.session_start(
        session_id=session_id, role="auto", target=cfg.target,
        target_kind=cfg.target_kind,
        model_alias=cfg.model_alias, model_repo=repo,
        methods=cfg.methods,
    )
    M.observe.hardware(awareness.hardware_state())

    # Per-turn loop
    cache = make_prompt_cache(model)
    is_first = True
    is_first_turn_for_cache = True
    turn_records: list[TurnRecord] = []

    actions = {"kept": 0, "undo": 0, "skipped": 0}
    last_shift: float | None = None

    try:
      for t_i in range(1, cfg.turns + 1):
        prompt = prompts[(t_i - 1) % len(prompts)]
        method_name = bandit.pick()
        method = get_method(method_name)

        # Snapshot pre
        snap = snapshot_lora(model)
        before_keys = set(snap.keys())

        # Generate
        try:
            gen = run_turn(
                model=model, tokenizer=tokenizer, cache=cache,
                user=prompt,
                system=sys_text if is_first_turn_for_cache else None,
                is_first_turn=is_first_turn_for_cache,
                max_tokens=cfg.max_tokens, temperature=cfg.temperature, top_p=1.0,
            )
            is_first_turn_for_cache = False
        except Exception as e:
            print(_red(f"  turn {t_i}: gen failed: {e}"))
            cache = make_prompt_cache(model)
            is_first_turn_for_cache = True
            continue

        n_meta, hits = metacog_score(gen["response_text"])
        signals = TurnSignals(
            prompt=prompt, response_text=gen["response_text"],
            response_tokens=gen["response_tokens"],
            n_response_tokens=gen["n_response_tokens"],
            elapsed_s=gen["elapsed_s"], tps=gen["tps"], cache=cache,
            entropies=gen["entropies"], confidences=gen["confidences"],
            metacog_n=n_meta, metacog_hits=hits,
        )

        # Apply method
        try:
            result = method.apply(session, signals)
        except Exception as e:
            result = {"applied": False, "skipped_reason": f"{type(e).__name__}: {e}", "extra": {}}
        applied = bool(result.get("applied"))

        # Compute delta
        if applied:
            after = snapshot_lora(model)
            per_layer = per_layer_delta(snap, after, session.lora_layer_indices())
            tot = sum_delta(per_layer)
        else:
            tot = 0.0

        # Decide eval / reward / undo
        do_eval = applied and (t_i % max(1, cfg.eval_every) == 0) and base_responses is not None
        shift_now: float | None = None
        if do_eval and target_corpus:
            try:
                shift_now, _cur = _quick_eval_shift(
                    model, tokenizer, target_corpus, prompts[:6],
                    cfg.temperature, cfg.max_tokens,
                    base_responses_cache=base_responses,
                    mode=cfg.eval_mode,
                )
                last_shift = shift_now
            except Exception as e:
                print(_dim(f"  turn {t_i}: eval failed: {e}"))

        # Reward + decision
        reward: float
        action: str
        skipped_reason: str | None = None
        if not applied:
            reward = 0.0
            action = "skipped"
            skipped_reason = result.get("skipped_reason")
        elif shift_now is not None and shift_now < -cfg.regression_threshold:
            # Regression — undo
            _restore_snapshot(model, snap)
            reward = -1.0
            action = "undo"
        else:
            # Use shift if available, else use total_delta as proxy reward
            if shift_now is not None:
                r = max(-1.0, min(1.0, shift_now * cfg.reward_scale))
            else:
                # No eval signal — small positive reward if metacog fired & Δ moved
                r = 0.1 if (n_meta >= 2 and tot > 0) else 0.0
            reward = r
            action = "kept"

        bandit.update(method_name, reward)
        actions[action] += 1

        rec = TurnRecord(
            session_id=session_id, turn=t_i, target=cfg.target,
            method=method_name, hp=dict(method.hp),
            total_delta=tot, metacog_n=n_meta,
            shift=shift_now, reward=reward, action=action,
            skipped_reason=skipped_reason, ts=time.time(),
        )
        turn_records.append(rec)
        learnings.append_history({
            "session_id": rec.session_id, "turn": rec.turn,
            "target": rec.target, "target_kind": cfg.target_kind,
            "method": rec.method, "hp": rec.hp,
            "total_delta": rec.total_delta, "metacog_n": rec.metacog_n,
            "shift": rec.shift, "reward": rec.reward,
            "action": rec.action, "skipped_reason": rec.skipped_reason,
            "ts": rec.ts, "model_alias": cfg.model_alias,
        })
        # Mirror the same event into the structured mind DB.
        M.observe.turn(
            session_id=rec.session_id, turn_idx=rec.turn,
            target=rec.target, method=rec.method, hp=rec.hp,
            total_delta=rec.total_delta, metacog_n=rec.metacog_n,
            shift=rec.shift, reward=rec.reward,
            action=rec.action, skipped_reason=rec.skipped_reason,
        )

        # Per-turn line
        a_color = _green if action == "kept" else (_red if action == "undo" else _yellow)
        sym = "✓" if action == "kept" else ("⤺" if action == "undo" else "·")
        shift_s = f"shift={shift_now:+.4f}" if shift_now is not None else "shift=–"
        print(f"  t{t_i:03d}  {a_color(sym)}  {method_name:18s}  "
              f"Δ={tot:.2e}  meta={n_meta}  {shift_s}  reward={reward:+.3f}")

        # Heartbeat update — at most every HEARTBEAT_INTERVAL_DEFAULT_SECS
        now = time.time()
        if now - last_hb_ts >= awareness.HEARTBEAT_INTERVAL_DEFAULT_SECS:
            hb.update(current={"target": cfg.target, "turn": t_i,
                               "method": method_name, "action": action,
                               "last_shift": last_shift})
            hb.write()
            last_hb_ts = now

    except KeyboardInterrupt:
        print(_yellow("\n  ⚠ interrupted by user — heartbeat marked, partial state saved"))
        interrupted = True
    finally:
        if interrupted:
            hb.update(current={"target": cfg.target})
            hb.complete("interrupted")
            M.observe.session_end(
                session_id=session_id, n_turns=actions["kept"] + actions["undo"] + actions["skipped"],
                n_kept=actions["kept"], n_undone=actions["undo"],
                n_skipped=actions["skipped"], last_shift=last_shift,
            )
        else:
            hb.update(current={"turn": cfg.turns, "target": cfg.target})
            hb.complete("completed")
            M.observe.session_end(
                session_id=session_id, n_turns=cfg.turns,
                n_kept=actions["kept"], n_undone=actions["undo"],
                n_skipped=actions["skipped"], last_shift=last_shift,
            )
            M.reflect_method_winners()
        # Always save the adapter — partial training is still training
        try:
            save_lora(model, run_dir / "adapter.safetensors")
        except Exception:
            pass

    # Session summary
    means = [(a, s.mean, s.n) for a, s in bandit.snapshot().items() if s.n > 0]
    means.sort(key=lambda t: -t[1])
    summary = {
        "session_id": session_id,
        "target": cfg.target,
        "target_kind": cfg.target_kind,
        "model": cfg.model_alias,
        "turns": cfg.turns,
        "actions": actions,
        "last_shift": last_shift,
        "best_method": means[0][0] if means else None,
        "best_method_mean_reward": means[0][1] if means else None,
        "run_dir": str(run_dir),
        "adapter": str(run_dir / "adapter.safetensors"),
        "ts": time.time(),
    }

    # Re-render learnings.md
    learnings_path = learnings.write_learnings(latest_session_summary=summary)

    # Print session report
    print()
    print(_bold(_yellow("══════════ SESSION REPORT ══════════")))
    print(f"  target:          {_cyan(cfg.target_kind + '/' + cfg.target)}")
    print(f"  turns:           {cfg.turns}  ({actions['kept']} kept, "
          f"{actions['undo']} undone, {actions['skipped']} skipped)")
    print(f"  last shift:      {f'{last_shift:+.4f}' if last_shift is not None else '–'}")
    print()
    print(_bold("  arm scoreboard (this session):"))
    width = max((len(a) for a, _, _ in means), default=0)
    for a, mu, n in means:
        bar = "▮" * max(1, int(round(20 * (mu + 1) / 2)))
        print(f"    {a.ljust(width)}  n={n:3d}  μ={mu:+.3f}  {bar}")
    print()
    print(_dim(f"  adapter:    {run_dir / 'adapter.safetensors'}"))
    print(_dim(f"  learnings:  {learnings_path}"))
    return summary


# ─── CLI ──────────────────────────────────────────────────────────────────

DEFAULT_METHOD_POOL = [
    "gradient_lora",
    "wave",
    "mirror_descent",
    "residual_align",
    "echo_amplify",
]


def _cmd_train_auto(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train auto", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--mind", default=None, help="Mind name to train")
    ap.add_argument("--operator", default=None, help="Operator (project) to train")
    ap.add_argument("--explore", action="store_true",
                    help="No specific target; explore on a default battery")
    ap.add_argument("--turns", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--regression-threshold", type=float, default=0.02)
    ap.add_argument("--epsilon", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--methods", default=",".join(DEFAULT_METHOD_POOL),
                    help="Comma-separated list of methods to choose from")
    ap.add_argument("--model", default="llama-tiny")
    ap.add_argument("--num-layers", type=int, default=16)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--eval-mode", default="bigram",
                    choices=("bigram", "marker", "embedding", "composite"),
                    help="Eval signal (default: bigram). embedding/composite "
                         "use the same model as embedder.")
    ap.add_argument("--hp", action="append", default=[],
                    help="--hp k=v (repeatable). Applied to every method in the "
                         "pool that has key k in its defaults. e.g. "
                         "--hp apply_mode=relative --hp lr=1e-5")

    ap.add_argument("--learnings", action="store_true",
                    help="Print accumulated learnings.md and exit")
    ap.add_argument("--reset-learnings", action="store_true",
                    help="Wipe history & learnings, then exit")

    args = ap.parse_args(argv)
    if args.help:
        _print_help()
        return 0

    from . import learnings as L
    if args.reset_learnings:
        L.reset_history()
        print(_yellow("auto history wiped"))
        return 0
    if args.learnings:
        path = L.write_learnings()
        print(path.read_text())
        return 0

    # Validate targets
    target_kind: str
    target: str
    if args.explore:
        target_kind = "explore"
        target = ""
    elif args.mind:
        target_kind = "mind"
        target = args.mind
    elif args.operator:
        target_kind = "operator"
        target = args.operator
    else:
        print(_red("auto needs --mind X, --operator Y, or --explore"), file=sys.stderr)
        return 1

    # Validate methods
    from .methods import has_method
    pool = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = [m for m in pool if not has_method(m)]
    if bad:
        print(_red(f"unknown methods in pool: {bad}"), file=sys.stderr)
        return 1

    cfg = AutoConfig(
        target_kind=target_kind, target=target,
        methods=pool, turns=args.turns, eval_every=args.eval_every,
        regression_threshold=args.regression_threshold,
        epsilon=args.epsilon, seed=args.seed,
        model_alias=args.model, num_layers=args.num_layers,
        rank=args.rank, scale=args.scale,
        max_tokens=args.max_tokens, temperature=args.temp,
        eval_mode=args.eval_mode,
    )

    # --hp k=v overrides: applied to every method in the pool that has key k.
    # We mutate the registered method instances directly because they're
    # singletons in this process and the bandit pulls them by name.
    if args.hp:
        from .methods import get_method
        from .repl import _cast as _hp_cast
        for hp_str in args.hp:
            if "=" not in hp_str:
                print(_yellow(f"  ignoring --hp {hp_str!r}: expected k=v"))
                continue
            k, _, v = hp_str.partition("=")
            cast_v = _hp_cast(v)
            n_applied = 0
            for method_name in pool:
                m = get_method(method_name)
                if k in m.hp:
                    m.hp[k] = cast_v
                    n_applied += 1
            print(_dim(f"  hp: {k}={cast_v} applied to {n_applied}/{len(pool)} methods"))

    summary = run_session(cfg)
    return 0 if "error" not in summary else 1


def _print_help() -> None:
    print(_bold("mlx train auto") + " — autonomous self-tuning training loop")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train auto --mind <name> [--turns N] [--eval-every K]")
    print("  mlx train auto --operator <project>")
    print("  mlx train auto --explore                  no target — wander the method space")
    print("  mlx train auto --learnings                print accumulated learnings.md")
    print("  mlx train auto --reset-learnings          wipe history & start fresh")
    print()
    print(_bold(_yellow("How it works")))
    print("  1. POLICY              ε-greedy bandit picks method per turn; eval-gates")
    print("                          undo regressions beyond --regression-threshold.")
    print("  2. SELF-TEACHING        warm-starts the bandit from accumulated history")
    print("                          on the same target across prior sessions.")
    print("  3. TEACHES YOU          rewrites ~/.mlx/train/auto/learnings.md after every")
    print("                          session — patterns, recommendations, open questions.")
    print()
    print(_bold(_yellow("Defaults")))
    print(f"  --methods {','.join(DEFAULT_METHOD_POOL)}")
    print(f"  --turns 50  --eval-every 10  --regression-threshold 0.02  --epsilon 0.2")
    print()
    print(_dim(f"  history:    ~/.mlx/train/auto/history.jsonl"))
    print(_dim(f"  learnings:  ~/.mlx/train/auto/learnings.md"))
