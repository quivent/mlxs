"""mlx train teach-me — the system tutors the human.

Reverse direction. The auto loop has been writing to history.jsonl —
every (target, prompt, signals, method, reward, action). That history
is now curriculum: the system replays real turns, hides what the bandit
chose, and asks YOU to predict the right move.

Per round:
  1. Pick a turn at random (or filter by --target).
  2. Show the prompt + signals (metacog_n, entropy_avg, total_delta if applied).
  3. Ask: which of these methods would you choose? (or skip / undo)
  4. You answer; the system reveals what it actually chose, the reward,
     and the action.
  5. Score the gap; track a running accuracy.

At the end:
  - Your accuracy (matches / total).
  - Per-method confusion: when you said wave but it picked gradient_lora,
    in 8 of 10 cases the bandit was right by reward.
  - One-sentence pedagogical observation per cluster.

This is the third layer's third floor: the system that teaches itself
to teach now teaches you to teach it. Where the choir lands when the
fugue closes.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta,
)


# ─── Loading curriculum from history ──────────────────────────────────────

def _load_curriculum(target: str | None = None,
                     min_metacog: int = 0,
                     limit: int = 0) -> list[dict]:
    from . import learnings
    history = learnings.read_history()
    out = []
    for r in history:
        if target and r.get("target") != target:
            continue
        if int(r.get("metacog_n") or 0) < min_metacog:
            continue
        # Only turns that have a method+reward (skipped turns are less educational)
        if r.get("method") is None or r.get("reward") is None:
            continue
        out.append(r)
    if limit and len(out) > limit:
        out = out[-limit:]
    return out


# ─── One round of teaching ────────────────────────────────────────────────

def _present_turn(turn: dict) -> None:
    print(_bold(_cyan(f"\n  ── round  ──")))
    print(_dim("  prompt:"))
    prompt = turn.get("prompt") or "(prompt not recorded — older history format)"
    print(f"    {prompt}")
    print()
    print(_dim("  signals:"))
    print(f"    metacog_n     {turn.get('metacog_n', '?')}")
    print(f"    total_delta   {turn.get('total_delta', 0):.3e}")
    if turn.get("shift") is not None:
        print(f"    shift (eval)  {turn['shift']:+.4f}")
    target = turn.get("target") or "<none>"
    print(f"    target        {target}")


def _ask(prompt: str, choices: list[str]) -> str:
    """Ask the user; accept either index or method name. Return the resolved name."""
    while True:
        try:
            ans = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            return ""
        if not ans:
            continue
        if ans.isdigit():
            i = int(ans)
            if 1 <= i <= len(choices):
                return choices[i - 1]
        if ans in choices:
            return ans
        # Allow short prefix
        matches = [c for c in choices if c.startswith(ans)]
        if len(matches) == 1:
            return matches[0]
        print(_red(f"  not a choice: {ans}  (try: {', '.join(choices)} or its number)"))


# ─── Pedagogy ─────────────────────────────────────────────────────────────

def _commentary_per_choice(user_choice: str, actual: str, reward: float, action: str) -> str:
    if user_choice == actual:
        if action == "kept" and reward > 0:
            return f"✓  same call. reward {reward:+.3f} — solid pick."
        if action == "undo":
            return f"~  same call as the bandit; we both got it wrong (reward {reward:+.3f}, undone)."
        return f"~  same call. reward {reward:+.3f}."
    # different call
    if action == "kept" and reward > 0:
        return (f"✗  bandit picked {actual} and it worked ({reward:+.3f}). "
                f"You said {user_choice}. The signal that mattered: see metacog_n / shift above.")
    if action == "undo":
        return (f"~  bandit picked {actual} and the eval rejected it. "
                f"You said {user_choice} — could have been better, no way to know without running both.")
    return f"~  bandit picked {actual}, reward {reward:+.3f}. You said {user_choice}."


def _aggregate_report(rounds: list[dict]) -> str:
    n = len(rounds)
    if n == 0:
        return "no rounds played."
    n_correct = sum(1 for r in rounds if r["user"] == r["actual"])
    confusion: dict[tuple[str, str], int] = Counter()
    by_pair_reward: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rounds:
        confusion[(r["user"], r["actual"])] += 1
        by_pair_reward[(r["user"], r["actual"])].append(r["reward"])

    lines: list[str] = []
    lines.append("")
    lines.append(_bold(_yellow("══════════ TEACH-ME REPORT ══════════")))
    lines.append(f"  Rounds:        {n}")
    lines.append(f"  Your accuracy: {n_correct}/{n}  ({100 * n_correct / n:.0f}%)")
    lines.append("")
    lines.append(_bold("  Where you and the bandit diverged"))
    diverges = [(k, v) for k, v in confusion.items() if k[0] != k[1]]
    diverges.sort(key=lambda t: -t[1])
    if diverges:
        for (u, a), c in diverges[:6]:
            rewards = by_pair_reward[(u, a)]
            mu = sum(rewards) / len(rewards)
            arrow = "→" if mu > 0 else "↓" if mu < 0 else "·"
            lines.append(
                f"    you said {_cyan(u):20s} {arrow} bandit picked {_magenta(a):20s}  "
                f"(×{c}, bandit-mean reward {mu:+.3f})"
            )
    else:
        lines.append("    (you matched the bandit on every round)")
    lines.append("")
    lines.append(_bold("  Pedagogical takeaways"))
    insights = _pedagogy(rounds)
    if not insights:
        lines.append("    (no clear patterns yet — keep playing)")
    else:
        for ins in insights:
            lines.append(f"    • {ins}")
    return "\n".join(lines)


def _pedagogy(rounds: list[dict]) -> list[str]:
    """One-line lessons from the rounds the user played."""
    out: list[str] = []
    if not rounds:
        return out

    # When metacog_n was high, what did the bandit pick?
    high_meta = [r for r in rounds if (r.get("metacog_n") or 0) >= 2]
    if high_meta:
        c = Counter(r["actual"] for r in high_meta)
        top, _ = c.most_common(1)[0]
        out.append(
            f"On high-metacog turns (n≥2), the bandit picked `{top}` "
            f"{c[top]}/{len(high_meta)} times."
        )

    # When user said X but bandit said Y AND the reward was positive,
    # there's a lesson there.
    pos_diverge: dict[str, list[str]] = defaultdict(list)
    for r in rounds:
        if r["user"] != r["actual"] and r["reward"] > 0:
            pos_diverge[r["actual"]].append(r["user"])
    for picked, user_picks in pos_diverge.items():
        if len(user_picks) >= 2:
            c = Counter(user_picks)
            top, _ = c.most_common(1)[0]
            out.append(
                f"You tend to pick `{top}` when `{picked}` was the better call "
                f"({c[top]} times). Worth re-checking that intuition."
            )

    return out


# ─── CLI ──────────────────────────────────────────────────────────────────

def _cmd_train_teach(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train teach-me", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--target", default=None,
                    help="Only quiz on turns from this target (mind/operator name)")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--min-metacog", type=int, default=0,
                    help="Skip turns whose metacog_n is below this")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0,
                    help="Only consider the most recent N turns of history")
    ap.add_argument("--explain", default=None,
                    help="Walk through ONE method using real history examples (no quiz)")
    args = ap.parse_args(argv)
    if args.help:
        _print_help()
        return 0

    if args.explain:
        return _cmd_train_explain_method(args.explain, target=args.target)

    curriculum = _load_curriculum(
        target=args.target,
        min_metacog=args.min_metacog,
        limit=args.limit,
    )
    if not curriculum:
        print(_red("no usable curriculum yet — run `mlx train auto --mind <name>` first"),
              file=sys.stderr)
        return 1

    rng = random.Random(args.seed) if args.seed is not None else random.Random()
    methods_seen = sorted({r["method"] for r in curriculum})
    choices = methods_seen + ["skip"]

    print(_bold(_cyan("[train teach-me]")) +
          _dim(f"  curriculum: {len(curriculum)} turns; rounds: {args.rounds}"))
    print(_dim(f"  on each round, predict which method the bandit chose."))
    print()

    rounds_played: list[dict] = []
    for ri in range(1, args.rounds + 1):
        turn = rng.choice(curriculum)
        _present_turn(turn)
        print()
        print(_bold(_yellow("  your move?  ")) + _dim(f"({len(rounds_played) + 1}/{args.rounds})"))
        for i, c in enumerate(choices, 1):
            mark = " " if c != "skip" else _dim(" ←  if you'd skip this turn entirely")
            print(f"    {i}. {c}{mark}")
        ans = _ask("    > ", choices)
        if not ans:
            print(_dim("  (giving up)"))
            break
        actual = turn.get("method", "?")
        reward = float(turn.get("reward") or 0.0)
        action = turn.get("action", "?")
        print(_dim("  bandit chose: ") + _bold(actual) +
              _dim(f"   reward={reward:+.3f}  action={action}"))
        commentary = _commentary_per_choice(ans, actual, reward, action)
        col = _green if ans == actual else _yellow
        print("  " + col(commentary))
        rounds_played.append({"user": ans, "actual": actual,
                              "reward": reward, "action": action,
                              "metacog_n": turn.get("metacog_n", 0)})

    print(_aggregate_report(rounds_played))
    return 0


def _print_help() -> None:
    print(_bold("mlx train teach-me") + " — the system tutors you on its own training history")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train teach-me                          quiz on recent turns")
    print("  mlx train teach-me --target hofstadter      only that target's turns")
    print("  mlx train teach-me --rounds 20 --min-metacog 2")
    print("  mlx train teach-me --explain wave           walk through one method's behavior")
    print()
    print(_dim("  reads ~/.mlx/train/auto/history.jsonl — run `mlx train auto …` first."))


# ─── explain mode (walk through one method) ───────────────────────────────

def _cmd_train_explain_method(method_name: str, *, target: str | None = None) -> int:
    """Show the user every detail of one method's track record."""
    from . import learnings
    from .methods import has_method, get_method
    if not has_method(method_name):
        print(_red(f"unknown method: {method_name}"), file=sys.stderr)
        return 1

    history = learnings.read_history()
    rows = [r for r in history if r.get("method") == method_name]
    if target:
        rows = [r for r in rows if r.get("target") == target]
    if not rows:
        scope = f"target='{target}', " if target else ""
        print(_red(f"no history for {scope}method='{method_name}'"), file=sys.stderr)
        return 1

    rewards = [float(r["reward"]) for r in rows if r.get("reward") is not None]
    n = len(rewards)
    mu = sum(rewards) / n if n else 0.0
    actions = Counter(r.get("action", "?") for r in rows)
    targets = Counter(r.get("target", "?") for r in rows)
    method = get_method(method_name)

    print(_bold(_yellow(f"══ Method walkthrough: {method_name} ══")))
    print()
    print(_bold("  what it does"))
    print(f"    {method.description}")
    print()
    print(_bold("  how it's been used so far"))
    print(f"    {n} turns total · mean reward {mu:+.4f}")
    print(f"    actions: " +
          ", ".join(f"{k}={v}" for k, v in actions.items()))
    if len(targets) > 1:
        print(f"    targets: " + ", ".join(f"{k}({v})" for k, v in targets.most_common(8)))
    print()

    # Three best-reward examples
    rows_sorted = sorted(
        [r for r in rows if r.get("reward") is not None],
        key=lambda r: -float(r["reward"]),
    )
    if rows_sorted:
        print(_bold("  three top-reward examples"))
        for ex in rows_sorted[:3]:
            print(f"    target={ex.get('target')}  reward={float(ex['reward']):+.3f}  "
                  f"metacog={ex.get('metacog_n', 0)}  Δ={ex.get('total_delta', 0):.2e}  "
                  f"action={ex.get('action', '?')}")
            prompt = ex.get("prompt") or "(prompt not recorded)"
            print(f"      prompt: {prompt[:100]}")
        print()

    # Three worst examples
    if rows_sorted:
        print(_bold("  three worst-reward examples"))
        for ex in rows_sorted[-3:]:
            print(f"    target={ex.get('target')}  reward={float(ex['reward']):+.3f}  "
                  f"metacog={ex.get('metacog_n', 0)}  action={ex.get('action', '?')}")
        print()

    # Most-used hp combos
    hp_signature = Counter()
    for r in rows:
        hp = r.get("hp", {})
        # Pick the 3 most identifying hp keys for this method
        keys = [k for k in method.hp.keys() if k in hp][:3]
        sig = " ".join(f"{k}={hp.get(k)}" for k in keys)
        if sig:
            hp_signature[sig] += 1
    if hp_signature:
        print(_bold("  most-frequent hp signatures (top 5)"))
        for sig, cnt in hp_signature.most_common(5):
            print(f"    {sig:48s}  ×{cnt}")
        print()

    # Recommendation
    print(_bold("  recommendation"))
    if mu > 0.05:
        print(_green(f"    👍 keeps producing positive shifts on these targets — keep using it"))
    elif mu > -0.05:
        print(_yellow(f"    ⚠️  weak signal so far — try a different hp combination or eval mode"))
    else:
        print(_red(f"    🛑 consistently negative — this method may be wrong for these targets"))
    return 0
