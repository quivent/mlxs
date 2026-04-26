"""Cross-session memory for `mlx train auto`.

Three artifacts at ~/.mlx/train/auto/:

  history.jsonl    one line per turn — (session_id, target, method, hp, shift, action)
  arms.json        aggregated per-(target, method) running stats — what the bandit
                   reads to warm-start the next session
  learnings.md     human-facing periodic report — what the system has noticed,
                   recommended hp defaults, open questions, regenerated each session

The whole point: every run gets a little smarter than the last one. The
bandit isn't trying to win one session — it's trying to converge on a
policy that GENERALIZES across the registry.
"""
from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


_AUTO_ROOT = Path.home() / ".mlx" / "train" / "auto"
_HISTORY_PATH = _AUTO_ROOT / "history.jsonl"
_ARMS_PATH = _AUTO_ROOT / "arms.json"
_LEARNINGS_PATH = _AUTO_ROOT / "learnings.md"


def _ensure_root() -> Path:
    _AUTO_ROOT.mkdir(parents=True, exist_ok=True)
    return _AUTO_ROOT


# ─── History ──────────────────────────────────────────────────────────────

def append_history(record: dict) -> None:
    _ensure_root()
    with _HISTORY_PATH.open("a") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_history() -> list[dict]:
    if not _HISTORY_PATH.exists():
        return []
    out: list[dict] = []
    for line in _HISTORY_PATH.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def reset_history() -> None:
    if _HISTORY_PATH.exists():
        _HISTORY_PATH.unlink()
    if _ARMS_PATH.exists():
        _ARMS_PATH.unlink()
    if _LEARNINGS_PATH.exists():
        _LEARNINGS_PATH.unlink()


# ─── Bandit warm-start ────────────────────────────────────────────────────

def warm_start_for(target: str) -> dict[str, tuple[int, float]]:
    """Aggregate prior history into (method → (n_pulls, sum_reward)) for warm-start.

    Selection rule: turns whose `target` matches exactly. (A future variant
    could blend in same-domain or same-registry turns at lower weight.)
    """
    by_method: dict[str, list[float]] = defaultdict(list)
    for r in read_history():
        if r.get("target") != target:
            continue
        method = r.get("method")
        reward = r.get("reward")
        if method is None or reward is None:
            continue
        by_method[method].append(float(reward))
    return {m: (len(rs), sum(rs)) for m, rs in by_method.items()}


# ─── Pattern detection ────────────────────────────────────────────────────

def _by_method(history: list[dict]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = defaultdict(list)
    for r in history:
        m = r.get("method")
        rw = r.get("reward")
        if m and rw is not None:
            out[m].append(float(rw))
    return out


def _by_target_method(history: list[dict]) -> dict[tuple[str, str], list[float]]:
    out: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in history:
        t = r.get("target")
        m = r.get("method")
        rw = r.get("reward")
        if t and m and rw is not None:
            out[(t, m)].append(float(rw))
    return out


def detect_patterns(history: list[dict]) -> list[str]:
    """Return a list of human-readable insights from history."""
    if not history:
        return ["(no history yet — this is the first session)"]
    patterns: list[str] = []

    by_m = _by_method(history)
    if by_m:
        means = [(m, statistics.mean(rs), len(rs)) for m, rs in by_m.items()]
        means.sort(key=lambda t: -t[1])
        if means:
            top = means[0]
            patterns.append(
                f"Method `{top[0]}` has the best aggregate mean reward "
                f"({top[1]:+.3f} over {top[2]} pulls)."
            )
        # Methods that have been *consistently negative*.
        bad = [m for m, mu, n in means if n >= 5 and mu < -0.1]
        if bad:
            patterns.append(
                f"Avoid (consistently negative across runs): {', '.join(bad)}."
            )

    by_tm = _by_target_method(history)
    target_winners: dict[str, tuple[str, float]] = {}
    for (t, m), rs in by_tm.items():
        if len(rs) < 3:
            continue
        mu = statistics.mean(rs)
        if t not in target_winners or mu > target_winners[t][1]:
            target_winners[t] = (m, mu)
    if target_winners:
        for t, (m, mu) in sorted(target_winners.items()):
            patterns.append(f"For target `{t}`: best method so far = `{m}` (μ={mu:+.3f})")

    # Undo rate
    n_undo = sum(1 for r in history if r.get("action") == "undo")
    if history:
        rate = n_undo / len(history)
        if rate > 0.2:
            patterns.append(
                f"Undo rate is high ({rate:.0%}). Consider tightening the regression threshold "
                "or restricting the method pool."
            )

    return patterns


# ─── Markdown report ──────────────────────────────────────────────────────

def render_learnings_md(latest_session_summary: dict | None = None) -> str:
    history = read_history()
    patterns = detect_patterns(history)

    lines: list[str] = []
    lines.append(f"# What I've Learned About Teaching")
    lines.append("")
    lines.append(
        f"_Generated {time.strftime('%Y-%m-%d %H:%M:%S')}  ·  "
        f"{len(history)} turn(s) across all sessions._"
    )
    lines.append("")

    if latest_session_summary:
        lines.append("## Latest session")
        lines.append("")
        for k, v in latest_session_summary.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")

    lines.append("## Patterns I've noticed")
    lines.append("")
    for p in patterns:
        lines.append(f"- {p}")
    lines.append("")

    by_m = _by_method(history)
    if by_m:
        lines.append("## Per-method aggregate")
        lines.append("")
        lines.append("| method | n_pulls | mean reward | min | max |")
        lines.append("| --- | --- | --- | --- | --- |")
        for m, rs in sorted(by_m.items(), key=lambda t: -statistics.mean(t[1])):
            lines.append(
                f"| `{m}` | {len(rs)} | {statistics.mean(rs):+.4f} | "
                f"{min(rs):+.4f} | {max(rs):+.4f} |"
            )
        lines.append("")

    by_tm = _by_target_method(history)
    if by_tm:
        lines.append("## Per-target × method breakdown")
        lines.append("")
        lines.append("| target | method | n | mean | recommendation |")
        lines.append("| --- | --- | --- | --- | --- |")
        for (t, m), rs in sorted(by_tm.items()):
            mu = statistics.mean(rs)
            rec = "👍 keep" if mu > 0.05 else ("⚠️  weak" if mu > -0.05 else "🛑 avoid")
            lines.append(f"| `{t}` | `{m}` | {len(rs)} | {mu:+.4f} | {rec} |")
        lines.append("")

    lines.append("## How to use this")
    lines.append("")
    lines.append("- Suggested defaults appear in the per-method table above.")
    lines.append("- Recommendations under per-target × method are session-history aggregates;")
    lines.append("  they're warm-started into the next `mlx train auto` run on that target.")
    lines.append("- To start fresh: `mlx train auto --reset-learnings`.")
    lines.append("")

    return "\n".join(lines)


def write_learnings(latest_session_summary: dict | None = None) -> Path:
    _ensure_root()
    md = render_learnings_md(latest_session_summary)
    _LEARNINGS_PATH.write_text(md + "\n")
    return _LEARNINGS_PATH
