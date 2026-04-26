"""Interactive train-per-turn loop.

REPL commands (anything starting with ':'):
  Conversation
    :system <text>           set/replace the system prompt; resets the cache
    :goal <text>             set ideal/CHOSEN response (consumed by contrast_pair, dpo_pair)
    :reject <text>           set rejected response (consumed by dpo_pair)
    :reset                   wipe the conversation cache
    :probe <prompt>           generate without training (cheap to test changes)

  Methods
    :methods                  list registered methods (status + description)
    :method <name>            switch the active method (aliases supported: wv, gr, md, dpo, …)
    :cycle [m1,m2,...]        rotate methods turn-by-turn; bare :cycle clears
    :compare <M1> <M2>        apply both to the last turn; show both Δ tables; restore
    :hp                        show current method's hyperparams
    :hp <k> <v>               set a hyperparam (also: `:hp k=v`)
    :hp save <name>           save current hp set as a named preset
    :hp load <name>           load a preset
    :hp list                  list presets for the active method
    :hp delete <name>         delete a preset

  Snapshots
    :checkpoint <name>        save current LoRA to ~/.mlx/train/checkpoints/<name>
    :rollback <name>          load a named checkpoint
    :checkpoints              list named checkpoints

  Tools
    :bench <hp> v1 v2 ...     sweep one hp on the last turn's cache; revert between
    :eval [groups...]         run frozen probes (default: factual)
    :undo                      revert LoRA to the previous turn's snapshot
    :turns                    show recent history one-line per turn
    :plot                     ASCII Δ-trajectory + per-layer cumulative
    :report [path]            write lab-style report (default: stdout)
    :fuse [save_path]          run mlx_lm fuse on the cumulative adapter
    :diff <ckpt_a> <ckpt_b>   per-layer Δ between two safetensors files
    :save                     force-write adapter.safetensors NOW
    :status                   run-dir, model, method, turn, history-length
    :help                      this list
    :exit / :quit / Ctrl-D     save adapter.safetensors + exit

Anything else is treated as a user prompt for this turn.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, magenta as _magenta, red as _red, blue as _blue,
)

from .session import TrainSession
from .signals import TurnSignals, metacog_score
from .generate import turn as run_turn
from .deltas import (
    snapshot_lora, per_layer_delta, total_delta as sum_delta,
    render_delta_table,
)
from .snapshot import save_lora, save_turn, write_adapter_config
from .methods import list_methods, get_method, has_method
from .methods.base import Method


# ──────────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────────

def _cast(s: str) -> Any:
    low = s.lower()
    if low in ("true", "yes", "y", "on"):
        return True
    if low in ("false", "no", "n", "off"):
        return False
    if low in ("none", "null"):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _print_methods(active_name: str) -> None:
    print(_bold(_yellow("Methods")) + _dim("  (set with :method <name>)"))
    width = max(len(m.name) for m in list_methods())
    for m in list_methods():
        marker = _green("●") if m.name == active_name else _dim("○")
        status = (
            _green(m.status) if m.status == "working"
            else _yellow(m.status) if m.status == "stub"
            else _magenta(m.status)
        )
        print(f"  {marker} {_cyan(m.name.ljust(width))}  [{status}]  {_dim(m.description)}")


def _print_hp(method: Method) -> None:
    if not method.hp:
        print(_dim(f"  {method.name} has no hyperparams"))
        return
    width = max(len(k) for k in method.hp)
    for k, v in method.hp.items():
        print(f"  {_cyan(k.ljust(width))}  {v}")


def _print_signals(signals: TurnSignals) -> None:
    print(
        _dim(f"  {signals.n_response_tokens} tokens · {signals.tps:.1f} tps · "
             f"{signals.elapsed_s:.2f} s")
    )
    if signals.entropies:
        ent_avg = sum(signals.entropies) / len(signals.entropies)
        conf_avg = (sum(signals.confidences) / len(signals.confidences)
                    if signals.confidences else 0)
        print(_dim(f"  per-token  entropy_avg={ent_avg:.3f}  confidence_avg={conf_avg:.3f}"))
    if signals.metacog_n:
        print(
            _yellow(f"  metacog_score {signals.metacog_n}") +
            _dim(f"  hits: {', '.join(repr(h) for h in signals.metacog_hits[:5])}")
        )
    else:
        print(_dim("  metacog_score 0"))


def _restore_from_snapshot(model, flat: dict) -> None:
    nested = tree_unflatten(list(flat.items()))
    model.update(nested)
    mx.eval(model.parameters())


def _run_probe(session: TrainSession, prompt: str, *, max_tokens: int, temperature: float) -> str:
    """Generate without affecting the main cache. Returns response text."""
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(session.model)
    gen = run_turn(
        model=session.model, tokenizer=session.tokenizer,
        cache=cache, user=prompt,
        system=session.system, is_first_turn=True,
        max_tokens=max_tokens, temperature=temperature, top_p=1.0,
    )
    return gen["response_text"]


# ──────────────────────────────────────────────────────────────────────────
#  Slash-command handlers (return True if handled, False to fall through)
# ──────────────────────────────────────────────────────────────────────────

def _handle_hp(method: Method, args: list[str]) -> bool:
    """Handle :hp variants. Returns True (handled) — caller continues the loop."""
    from .presets import save_preset, load_preset, list_presets, delete_preset

    # bare :hp
    if not args:
        _print_hp(method)
        return True

    sub = args[0]
    if sub == "save" and len(args) >= 2:
        save_preset(method.name, args[1], method.hp)
        print(_green(f"  preset saved: {method.name}/{args[1]}"))
        return True
    if sub == "load" and len(args) >= 2:
        loaded = load_preset(method.name, args[1])
        if loaded is None:
            print(_red(f"  no preset: {method.name}/{args[1]}"))
            return True
        for k, v in loaded.items():
            if k in method.hp:
                method.hp[k] = v
        print(_green(f"  loaded {method.name}/{args[1]}: {method.describe_hp()}"))
        return True
    if sub == "list":
        listing = list_presets(method.name)
        names = listing.get(method.name, [])
        if not names:
            print(_dim(f"  no presets for {method.name}"))
        else:
            for n in names:
                print(f"  {_cyan(n)}")
        return True
    if sub == "delete" and len(args) >= 2:
        ok = delete_preset(method.name, args[1])
        print(_green if ok else _red)(f"  delete {method.name}/{args[1]}: {'ok' if ok else 'not found'}")
        return True

    # Setter form: ":hp k v" OR ":hp k=v"
    if len(args) == 1 and "=" in args[0]:
        k, _, v = args[0].partition("=")
    elif len(args) >= 2:
        k, v = args[0], " ".join(args[1:])
    else:
        print(_red("  :hp <k> <v>  |  :hp k=v  |  :hp save|load|list|delete <name>"))
        return True

    if k not in method.hp:
        print(_red(f"  {method.name} has no hp {k!r}"))
        return True
    method.hp[k] = _cast(v)
    print(_dim(f"  {method.name}.{k} = {method.hp[k]}  ({type(method.hp[k]).__name__})"))
    return True


def _handle_bench(method: Method, session: TrainSession, args: list[str]) -> bool:
    from .bench import sweep_hp, render_sweep
    if len(args) < 2:
        print(_red("  :bench <hp_name> v1 v2 ..."))
        return True
    if session.last_signals is None:
        print(_red("  no prior turn — run a prompt first"))
        return True
    hp_name = args[0]
    if hp_name not in method.hp:
        print(_red(f"  {method.name} has no hp {hp_name!r}"))
        return True
    values = [_cast(v) for v in args[1:]]
    print(_dim(f"  sweeping {method.name}.{hp_name} over {values}"))
    try:
        results = sweep_hp(method, session, session.last_signals, hp_name, values)
    except Exception as e:
        print(_red(f"  sweep failed: {type(e).__name__}: {e}"))
        return True
    print()
    print(render_sweep(results))
    return True


def _handle_eval(session: TrainSession, args: list[str]) -> bool:
    from .eval import run_eval, summarize
    groups = tuple(args) if args else ("factual",)
    print(_dim(f"  running eval (groups: {', '.join(groups)})..."))
    t0 = time.time()
    results = run_eval(
        model=session.model, tokenizer=session.tokenizer,
        system=session.system, groups=groups,
    )
    elapsed = time.time() - t0
    summary = summarize(results)
    print()
    for r in results:
        mark = _green("✓") if r.passed else _red("✗")
        snippet = (r.response.replace("\n", " ")[:80])
        print(f"  {mark} [{r.group:11s}] {r.name:14s}  {_dim(snippet)}")
        if not r.passed and r.reason:
            print(_dim(f"    reason: {r.reason}"))
    print()
    for g, gs in summary["by_group"].items():
        print(f"  {_cyan(g):20s}  {gs['pass']}/{gs['n']}")
    o = summary["overall"]
    print(f"  {_bold('overall'):20s}  {o['pass']}/{o['n']}  ({o['rate']:.1%})  in {elapsed:.1f}s")
    return True


def _handle_undo(session: TrainSession) -> bool:
    if session.turn_idx < 1:
        print(_red("  nothing to undo"))
        return True
    # Walk back from turn_idx until we find a saved snapshot.
    target = session.turn_idx
    while target >= 1:
        sf = session.run_dir / f"turn_{target:03d}.safetensors"
        if sf.exists():
            # Roll back to BEFORE that turn — load turn_(target-1).safetensors,
            # or zero-init if target == 1 (i.e. no prior).
            prev = session.run_dir / f"turn_{target-1:03d}.safetensors"
            if prev.exists():
                weights = mx.load(str(prev))
                _restore_from_snapshot(session.model, weights)
                session.turn_idx = target - 1
                print(_green(f"  reverted to turn {target-1:03d}"))
            else:
                # No prior turn — restore by zero-ing all trainable params.
                flat = dict(tree_flatten(session.model.trainable_parameters()))
                zeros = {k: mx.zeros_like(v) for k, v in flat.items()}
                _restore_from_snapshot(session.model, zeros)
                session.turn_idx = 0
                print(_green("  reverted to pre-training (zeroed LoRA)"))
            return True
        target -= 1
    print(_red("  no per-turn snapshots on disk — were you running with --no-autosave?"))
    return True


def _handle_compare(session: TrainSession, m1_name: str, m2_name: str) -> None:
    """Apply two methods to the last turn's cache; show Δ tables; restore between."""
    if not has_method(m1_name) or not has_method(m2_name):
        print(_red(f"  unknown method: {m1_name if not has_method(m1_name) else m2_name}"))
        return
    snapshot = snapshot_lora(session.model)
    for name in (m1_name, m2_name):
        m = get_method(name)
        before = snapshot_lora(session.model)
        try:
            r = m.apply(session, session.last_signals)
        except Exception as e:
            print(_red(f"  {name}: failed: {type(e).__name__}: {e}"))
            _restore_from_snapshot(session.model, snapshot)
            continue
        applied = bool(r.get("applied"))
        if applied:
            after = snapshot_lora(session.model)
            per = per_layer_delta(before, after, session.lora_layer_indices())
            tot = sum_delta(per)
            print()
            print(_bold(_cyan(f"  ── {name}  Δ={tot:.3e} ──")))
            print(render_delta_table(session.lora_layer_indices(), per))
        else:
            print(_yellow(f"  {name}: not applied — {r.get('skipped_reason')}"))
        # Restore for the next method (and at end).
        _restore_from_snapshot(session.model, snapshot)
    print(_dim("  (LoRA restored to pre-compare state — use :method then :run-this-prompt to commit)"))


def _handle_fuse(session: TrainSession, args: list[str]) -> None:
    import subprocess
    save_path = args[0] if args else f"~/.mlx/models/fused_{session.run_dir.name}"
    save_path = str(Path(save_path).expanduser())
    cmd = [
        "python3", "-m", "mlx_lm", "fuse",
        "--model", session.model_repo,
        "--adapter-path", str(session.run_dir),
        "--save-path", save_path,
        "--dequantize",
    ]
    print(_dim(f"  running: {' '.join(cmd)}"))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except Exception as e:
        print(_red(f"  fuse failed: {e}"))
        return
    if r.returncode == 0:
        print(_green(f"  fused → {save_path}"))
    else:
        print(_red(f"  fuse exited {r.returncode}"))
        if r.stderr:
            print(_dim("  " + r.stderr[:600]))


def _handle_diff(session: TrainSession, a: str, b: str) -> None:
    """Per-layer Δ between two safetensors files (paths or checkpoint names)."""
    from .checkpoints import _CHECKPOINT_DIR
    ap = Path(a).expanduser()
    if not ap.exists():
        ap = _CHECKPOINT_DIR / f"{a}.safetensors"
    bp = Path(b).expanduser()
    if not bp.exists():
        bp = _CHECKPOINT_DIR / f"{b}.safetensors"
    if not ap.exists() or not bp.exists():
        print(_red(f"  not found: {ap if not ap.exists() else bp}"))
        return
    wa = mx.load(str(ap))
    wb = mx.load(str(bp))
    keys = sorted(set(wa) | set(wb))
    per: dict[int, float] = {}
    import re as _re
    LAYER_KEY = _re.compile(r"\.layers\.(\d+)\..*\.lora_[ab]\b")
    for k in keys:
        if k not in wa or k not in wb:
            continue
        m = LAYER_KEY.search(k)
        if not m:
            continue
        idx = int(m.group(1))
        d = float(mx.sum(mx.abs(wa[k] - wb[k])))
        per[idx] = per.get(idx, 0.0) + d
    if not per:
        print(_yellow("  no LoRA layer keys matched between the two files"))
        return
    indices = sorted(per)
    values = [per[i] for i in indices]
    print()
    print(_bold(f"  Δ between {ap.name} and {bp.name}"))
    print(render_delta_table(indices, values))


def _handle_plot(session: TrainSession) -> None:
    from .plot import sparkline, histogram
    history = session.history
    if not history:
        print(_dim("  no turns yet"))
        return
    deltas = [h.get("total_delta") or 0.0 for h in history]
    print()
    print(_bold("  Δ trajectory  (log10)"))
    spark = sparkline(deltas, log=True)
    print(f"  {spark}")
    print(_dim(f"  turn 1: {deltas[0]:.3e}    last: {deltas[-1]:.3e}    n={len(deltas)}"))
    # Cumulative per-layer
    n = session.lora_num_layers
    cum = [0.0] * n
    for h in history:
        per = h.get("per_layer_delta") or []
        for i, v in enumerate(per[:n]):
            cum[i] += abs(float(v or 0.0))
    if any(cum):
        print()
        print(_bold("  cumulative per-layer Σ|Δ|"))
        print(histogram(cum, layer_indices=session.lora_layer_indices(), width=24))


def _handle_turns(session: TrainSession, args: list[str]) -> bool:
    n = int(args[0]) if args and args[0].isdigit() else 10
    recent = session.history[-n:]
    if not recent:
        print(_dim("  no turns yet"))
        return True
    for h in recent:
        applied = "✓" if h.get("applied") else "·"
        print(
            f"  {applied} #{h['turn']:03d}  {h['method']:16s}  "
            f"Δ={h['total_delta']:.3e}  meta={h['metacog_n']}  "
            f"q={h['prompt'][:40]!r}"
        )
    return True


def _handle_methods(args: list[str], active_name: str) -> bool:
    if args and args[0] == "compare":
        print(_dim("  :methods compare not yet implemented — use :bench or run two sessions"))
        return True
    _print_methods(active_name)
    return True


# ──────────────────────────────────────────────────────────────────────────
#  Main loop
# ──────────────────────────────────────────────────────────────────────────

def repl(session: TrainSession, *, default_method: str,
         max_tokens: int, temperature: float, top_p: float,
         autosave: bool, prompts: list[str] | None = None,
         auto: bool = False, eval_after: bool = False) -> int:
    """Run the interactive (or batch) loop. Returns process exit code."""
    if not has_method(default_method):
        print(_red(f"unknown method {default_method!r}"), file=sys.stderr)
        return 2
    method = get_method(default_method)

    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(session.model)

    # Banner
    print(_bold(_cyan(f"[mlx train live]")) + _dim(f"  → {session.run_dir}"))
    print(_dim(
        f"  model={session.model_alias} ({session.model_repo})  "
        f"layers={session.n_total_layers}  "
        f"lora=rank{session.lora_rank}/{session.lora_num_layers}layers"
    ))
    print(_dim(f"  method={method.name}  ({method.describe_hp()})"))
    if prompts:
        print(_dim(f"  batch mode: {len(prompts)} prompts queued"
                   f"{' (auto)' if auto else ''}"))
    else:
        print(_dim("  type :help for commands, :exit to save+leave"))
    print()

    is_first_turn = True
    prompt_iter = iter(prompts) if prompts else None

    while True:
        # ── 1. Read input ────────────────────────────────────────────────
        if prompt_iter is not None:
            try:
                line = next(prompt_iter)
            except StopIteration:
                break
            print(_bold(_green("prompt> ")) + line)
        else:
            try:
                line = input(_bold(_green("prompt> ")))
            except (EOFError, KeyboardInterrupt):
                print()
                break
        if not line.strip():
            continue

        # ── 2. Slash command? ────────────────────────────────────────────
        if line.startswith(":"):
            parts = line[1:].split()
            cmd = parts[0] if parts else ""
            args = parts[1:]

            if cmd in ("exit", "quit", "q"):
                break
            if cmd == "help":
                print(__doc__)
                continue
            if cmd == "methods":
                _handle_methods(args, method.name)
                continue
            if cmd == "method":
                if not args:
                    print(_red(":method needs a name"))
                    continue
                if not has_method(args[0]):
                    print(_red(f"unknown method: {args[0]}"))
                    _print_methods(method.name)
                    continue
                method = get_method(args[0])
                print(_dim(f"  active method: {method.name}  ({method.describe_hp()})"))
                continue
            if cmd == "hp":
                _handle_hp(method, args)
                continue
            if cmd == "system":
                session.system = " ".join(args).strip() or None
                print(_dim(f"  system = {session.system!r}"))
                cache = make_prompt_cache(session.model)
                is_first_turn = True
                continue
            if cmd == "goal":
                session.contrast_goal = " ".join(args).strip() or None
                if session.contrast_goal:
                    print(_dim(f"  goal: {session.contrast_goal[:120]}"))
                else:
                    print(_dim("  goal cleared"))
                continue
            if cmd == "reject":
                session.reject_response = " ".join(args).strip() or None
                if session.reject_response:
                    print(_dim(f"  reject: {session.reject_response[:120]}"))
                else:
                    print(_dim("  reject cleared"))
                continue
            if cmd == "cycle":
                if not args:
                    session.method_cycle = []
                    session.cycle_index = 0
                    print(_dim("  cycle cleared"))
                    continue
                # Accept either ':cycle wave gradient_lora' or ':cycle wave,gradient_lora'
                tokens = []
                for a in args:
                    tokens.extend(t.strip() for t in a.split(",") if t.strip())
                bad = [t for t in tokens if not has_method(t)]
                if bad:
                    print(_red(f"  unknown methods: {bad}"))
                    continue
                session.method_cycle = tokens
                session.cycle_index = 0
                print(_dim(f"  cycling: {' → '.join(tokens)}"))
                continue
            if cmd == "compare":
                if len(args) != 2:
                    print(_red("  :compare <M1> <M2>"))
                    continue
                if session.last_signals is None:
                    print(_red("  no prior turn — run a prompt first"))
                    continue
                _handle_compare(session, args[0], args[1])
                continue
            if cmd == "checkpoint":
                if not args:
                    print(_red(":checkpoint <name>"))
                    continue
                from .checkpoints import save_checkpoint
                p = save_checkpoint(
                    args[0], session.model,
                    run_dir=session.run_dir, turn_idx=session.turn_idx,
                    method=method.name, hp=dict(method.hp),
                )
                print(_green(f"  saved checkpoint → {p}"))
                continue
            if cmd == "rollback":
                if not args:
                    print(_red(":rollback <name>"))
                    continue
                from .checkpoints import load_checkpoint
                meta = load_checkpoint(args[0], session.model)
                if meta is None:
                    print(_red(f"  no checkpoint: {args[0]}"))
                    continue
                print(_green(f"  rolled back to {args[0]} (saved at {meta.get('saved_at_iso', '?')})"))
                continue
            if cmd == "checkpoints":
                from .checkpoints import list_checkpoints
                items = list_checkpoints()
                if not items:
                    print(_dim("  no checkpoints"))
                    continue
                width = max(len(c["name"]) for c in items)
                for c in items:
                    print(f"  {_cyan(c['name'].ljust(width))}  "
                          f"{_dim('turn=' + str(c.get('turn_idx', '?')))}  "
                          f"{_dim('method=' + str(c.get('method', '?')))}  "
                          f"{_dim(c.get('saved_at_iso', ''))}")
                continue
            if cmd == "fuse":
                _handle_fuse(session, args)
                continue
            if cmd == "diff":
                if len(args) != 2:
                    print(_red("  :diff <ckpt_a> <ckpt_b>  (paths or names)"))
                    continue
                _handle_diff(session, args[0], args[1])
                continue
            if cmd == "plot":
                _handle_plot(session)
                continue
            if cmd == "report":
                from .report import render_run_report
                out = render_run_report(session.run_dir)
                if args:
                    p = Path(args[0]).expanduser()
                    p.write_text(out + "\n")
                    print(_green(f"  report → {p}"))
                else:
                    print()
                    print(out)
                    print()
                continue
            if cmd == "probe":
                if not args:
                    print(_red(":probe <prompt>"))
                    continue
                pp = " ".join(args)
                print(_dim(f"  probing (no training)..."))
                try:
                    text = _run_probe(session, pp, max_tokens=max_tokens, temperature=temperature)
                except Exception as e:
                    print(_red(f"  probe failed: {type(e).__name__}: {e}"))
                    continue
                print()
                print(_dim("─" * 64))
                print(text)
                print(_dim("─" * 64))
                print()
                continue
            if cmd == "bench":
                _handle_bench(method, session, args)
                continue
            if cmd == "eval":
                _handle_eval(session, args)
                continue
            if cmd == "undo":
                _handle_undo(session)
                continue
            if cmd == "turns":
                _handle_turns(session, args)
                continue
            if cmd == "save":
                p = save_lora(session.model, session.run_dir / "adapter.safetensors")
                print(_green(f"  saved → {p}"))
                continue
            if cmd == "reset":
                cache = make_prompt_cache(session.model)
                is_first_turn = True
                print(_dim("  cache reset"))
                continue
            if cmd == "status":
                print(_dim(
                    f"  run_dir={session.run_dir}\n"
                    f"  model={session.model_alias}  layers={session.n_total_layers}\n"
                    f"  lora=rank{session.lora_rank}/{session.lora_num_layers}\n"
                    f"  method={method.name}  ({method.describe_hp()})\n"
                    f"  goal={session.contrast_goal!r}\n"
                    f"  turns={session.turn_idx}  history={len(session.history)}"
                ))
                continue
            print(_red(f"  unknown command: :{cmd}  (try :help)"))
            continue

        # ── 3a. Cycle advance (if :cycle is active, swap method per-turn) ──
        if session.method_cycle:
            cycled_name = session.method_cycle[session.cycle_index % len(session.method_cycle)]
            session.cycle_index += 1
            if has_method(cycled_name):
                method = get_method(cycled_name)

        # ── 3. User prompt → one training turn ───────────────────────────
        session.turn_idx += 1
        try:
            gen = run_turn(
                model=session.model,
                tokenizer=session.tokenizer,
                cache=cache,
                user=line,
                system=session.system if is_first_turn else None,
                is_first_turn=is_first_turn,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=getattr(session.tokenizer, "eos_token_id", None),
            )
        except Exception as e:
            print(_red(f"  generation failed: {type(e).__name__}: {e}"))
            session.turn_idx -= 1
            continue
        is_first_turn = False

        print()
        print(_dim("─" * 64))
        print(gen["response_text"])
        print(_dim("─" * 64))

        n_meta, hits = metacog_score(gen["response_text"])
        signals = TurnSignals(
            prompt=line,
            response_text=gen["response_text"],
            response_tokens=gen["response_tokens"],
            n_response_tokens=gen["n_response_tokens"],
            elapsed_s=gen["elapsed_s"],
            tps=gen["tps"],
            cache=cache,
            entropies=gen["entropies"],
            confidences=gen["confidences"],
            metacog_n=n_meta,
            metacog_hits=hits,
        )
        session.last_signals = signals
        _print_signals(signals)

        # ── 4. Apply the active method ───────────────────────────────────
        print()
        print(_bold(f"method= ") + _cyan(method.name) + _dim(f"   ({method.describe_hp()})"))

        before = snapshot_lora(session.model)
        try:
            result = method.apply(session, signals)
        except Exception as e:
            print(_red(f"  method failed: {type(e).__name__}: {e}"))
            result = {"applied": False, "skipped_reason": str(e), "extra": {}}

        applied = bool(result.get("applied"))
        if not applied:
            reason = result.get("skipped_reason") or "(no reason given)"
            print(_yellow(f"  not applied: {reason}"))
            per_layer = [0.0] * session.lora_num_layers
            tot = 0.0
        else:
            after = snapshot_lora(session.model)
            per_layer = per_layer_delta(before, after, session.lora_layer_indices())
            tot = sum_delta(per_layer)
            print(_green(f"  applied  total |Δ|={tot:.3e}"))
            extra = result.get("extra") or {}
            if extra:
                small = {k: v for k, v in extra.items() if not isinstance(v, (list, dict))}
                if small:
                    print(_dim("  " + "  ".join(f"{k}={v}" for k, v in small.items())))

        if applied or any(per_layer):
            print()
            print(render_delta_table(session.lora_layer_indices(), per_layer))

        # ── 5. Save & history ────────────────────────────────────────────
        record = {
            "turn": session.turn_idx,
            "ts": time.time(),
            "prompt": line,
            "response_text": signals.response_text,
            "n_response_tokens": signals.n_response_tokens,
            "elapsed_s": signals.elapsed_s,
            "tps": signals.tps,
            "metacog_n": signals.metacog_n,
            "metacog_hits": signals.metacog_hits,
            "method": method.name,
            "method_hp": dict(method.hp),
            "applied": applied,
            "skipped_reason": result.get("skipped_reason"),
            "total_delta": tot,
            "per_layer_delta": per_layer,
            "lora_layer_indices": session.lora_layer_indices(),
            "extra": result.get("extra"),
        }
        session.history.append(record)

        if autosave:
            save_turn(
                run_dir=session.run_dir,
                turn_idx=session.turn_idx,
                model=session.model,
                record=record,
                write_safetensors=applied,
            )
            save_lora(session.model, session.run_dir / "adapter.safetensors")
            print(_dim(
                f"  → turn_{session.turn_idx:03d}.json"
                f"{' (+ .safetensors)' if applied else ''}"
                f"  +  adapter.safetensors"
            ))

        # ── 6. Optional inline eval ──────────────────────────────────────
        if eval_after:
            print()
            _handle_eval(session, ["factual"])
        print()

    # ── Exit: final adapter ──────────────────────────────────────────────
    final = save_lora(session.model, session.run_dir / "adapter.safetensors")
    print(_green(f"\nfinal adapter: {final}"))
    print(_dim(f"history:       {session.run_dir / 'history.jsonl'}"))
    return 0
