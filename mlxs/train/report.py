"""Lab-notebook report generation from a run dir.

`mlx train report ~/.mlx/train/<run-stamp>` reads:
  - adapter_config.json     run-level config
  - history.jsonl           one line per turn
  - turn_NNN.json           per-turn sidecars (signals, hp at that turn)
  - adapter.safetensors     final weights (size only, not loaded)

…and emits a Markdown lab-notebook entry: header, methods used,
trajectory sparkline, per-layer cumulative activity, notable turns,
discussion (auto-generated from patterns), artifacts, reproduction.

`--latest` resolves to the most recent run dir under ~/.mlx/train/.
`--diff RUN_A RUN_B` produces a comparison report (deltas between two runs).
`--output PATH` writes to a file instead of stdout.
"""
from __future__ import annotations

import json
import textwrap
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .plot import sparkline, histogram


_TRAIN_ROOT = Path.home() / ".mlx" / "train"


def _read_history(run_dir: Path) -> list[dict]:
    p = run_dir / "history.jsonl"
    if not p.exists():
        return []
    out: list[dict] = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def _read_turn_sidecars(run_dir: Path) -> list[dict]:
    out: list[dict] = []
    for p in sorted(run_dir.glob("turn_*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except Exception:
            pass
    return out


def _read_config(run_dir: Path) -> dict:
    p = run_dir / "adapter_config.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _human_dur(secs: float) -> str:
    if secs < 60:
        return f"{secs:.1f}s"
    m = secs / 60
    if m < 60:
        s = secs - int(m) * 60
        return f"{int(m)}m{s:04.1f}s"
    h = m / 60
    return f"{int(h)}h{int(m) % 60:02d}m"


def _human_size(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def find_latest_run() -> Path | None:
    if not _TRAIN_ROOT.exists():
        return None
    runs = [d for d in _TRAIN_ROOT.iterdir() if d.is_dir() and (d / "history.jsonl").exists()]
    if not runs:
        return None
    return max(runs, key=lambda d: d.stat().st_mtime)


def render_run_report(run_dir: Path) -> str:
    """Generate a markdown report for one run dir."""
    run_dir = run_dir.expanduser().resolve()
    cfg = _read_config(run_dir)
    history = _read_history(run_dir)
    sidecars = _read_turn_sidecars(run_dir)

    # ─── Run header
    started = run_dir.stem  # the timestamp stem
    n_turns = len(sidecars) or len(history)
    applied_turns = [s for s in sidecars if s.get("applied")]

    # Duration: span between first and last turn ts
    timestamps = [s.get("ts") for s in sidecars if s.get("ts")]
    duration_s = (max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else 0.0

    model_repo = cfg.get("model", "?")
    model_alias = cfg.get("model_alias", "?")
    n_total = cfg.get("n_total_layers", "?")
    lora = cfg.get("lora_parameters", {})
    rank = lora.get("rank", "?")
    scale = lora.get("scale", "?")
    num_layers = cfg.get("num_layers", "?")

    # ─── Method usage breakdown
    method_counts: dict[str, int] = defaultdict(int)
    method_applied: dict[str, int] = defaultdict(int)
    method_deltas: dict[str, list[float]] = defaultdict(list)
    method_losses: dict[str, list[float]] = defaultdict(list)
    for s in sidecars:
        m = s.get("method", "?")
        method_counts[m] += 1
        if s.get("applied"):
            method_applied[m] += 1
            d = s.get("total_delta") or 0.0
            if d:
                method_deltas[m].append(float(d))
            extra = s.get("extra") or {}
            loss = extra.get("loss")
            if loss is not None:
                method_losses[m].append(float(loss))

    # ─── Trajectory
    deltas_over_time = [(s.get("total_delta") or 0.0) for s in sidecars]

    # ─── Per-layer cumulative activity
    if sidecars:
        first_per_layer = sidecars[0].get("per_layer_delta") or []
        n_layers = len(first_per_layer) if first_per_layer else int(num_layers or 0)
        layer_indices = sidecars[0].get("lora_layer_indices") or list(range(n_layers))
    else:
        n_layers = int(num_layers or 0)
        layer_indices = list(range(n_layers))
    cumulative_per_layer = [0.0] * n_layers
    for s in sidecars:
        per = s.get("per_layer_delta") or []
        for i, v in enumerate(per[:n_layers]):
            cumulative_per_layer[i] += abs(float(v or 0.0))

    # ─── Notable turns: top 3 by metacog score, top 3 by |Δ|
    by_meta = sorted(sidecars, key=lambda s: (s.get("metacog_n") or 0, s.get("total_delta") or 0), reverse=True)[:3]
    by_delta = sorted(sidecars, key=lambda s: (s.get("total_delta") or 0), reverse=True)[:3]

    # ─── Skipped turns: aggregate reasons
    skipped: dict[str, int] = defaultdict(int)
    for s in sidecars:
        if not s.get("applied"):
            r = (s.get("skipped_reason") or "(unknown)")[:80]
            skipped[r] += 1

    # ─── Adapter file info
    adapter_path = run_dir / "adapter.safetensors"
    adapter_size = adapter_path.stat().st_size if adapter_path.exists() else 0

    # ─── Render
    lines: list[str] = []
    add = lines.append
    rule = "═" * 70
    sub = "─" * 70

    add(rule)
    add(f"  EXPERIMENT REPORT  ·  RUN {started}")
    add(rule)
    add("")
    add(f"  Subject       {model_alias}  ({model_repo})")
    add(f"  Architecture  {n_total} transformer layers")
    add(f"  LoRA          rank={rank}  scale={scale}  layers={num_layers}/{n_total}  dropout={lora.get('dropout', '?')}")
    add(f"  Run dir       {run_dir}")
    add(f"  Turns         {n_turns}  ({len(applied_turns)} applied, {n_turns - len(applied_turns)} skipped)")
    add(f"  Duration      {_human_dur(duration_s)}")
    if cfg.get("resumed_from"):
        add(f"  Resumed from  {cfg['resumed_from']}")

    add("")
    add(sub)
    add("  METHODS USED")
    add(sub)
    add("")
    if method_counts:
        width = max(len(m) for m in method_counts)
        for m, n in sorted(method_counts.items(), key=lambda t: -t[1]):
            applied = method_applied.get(m, 0)
            ds = method_deltas.get(m, [])
            ls = method_losses.get(m, [])
            extras = []
            if ds:
                extras.append(f"|Δ| {min(ds):.2e}–{max(ds):.2e}")
            if ls:
                extras.append(f"loss {min(ls):.3f}→{max(ls):.3f}")
            extra_s = "  " + "  ".join(extras) if extras else ""
            add(f"  {m:<{width}}  {applied}/{n} applied{extra_s}")
    else:
        add("  (no method records)")

    add("")
    add(sub)
    add("  TRAJECTORY  ·  per-turn |Δ| (log10 scale)")
    add(sub)
    add("")
    spark = sparkline(deltas_over_time, log=True)
    if spark:
        add(f"  {spark}")
        # Numerical anchors at start, mid, end
        if deltas_over_time:
            first = deltas_over_time[0]
            mid = deltas_over_time[len(deltas_over_time) // 2]
            last = deltas_over_time[-1]
            add(f"  turn 1: {first:.3e}    mid: {mid:.3e}    last: {last:.3e}")
    else:
        add("  (no Δ data)")

    add("")
    add(sub)
    add("  PER-LAYER CUMULATIVE ACTIVITY  ·  Σ|Δ| over the run")
    add(sub)
    add("")
    if any(cumulative_per_layer):
        add(histogram(cumulative_per_layer, layer_indices=layer_indices, width=32))
    else:
        add("  (no per-layer data)")

    add("")
    add(sub)
    add("  NOTABLE TURNS")
    add(sub)
    add("")
    if by_meta and (by_meta[0].get("metacog_n") or 0) > 0:
        add("  By metacog score:")
        for s in by_meta:
            meta = s.get("metacog_n") or 0
            if meta == 0:
                continue
            d = s.get("total_delta") or 0.0
            q = (s.get("prompt") or "")[:60]
            add(f"    #{s.get('turn'):03d}  meta={meta}  Δ={d:.2e}  Q: {q!r}")
    if by_delta and (by_delta[0].get("total_delta") or 0) > 0:
        add("")
        add("  By |Δ|:")
        for s in by_delta:
            d = s.get("total_delta") or 0.0
            if d == 0:
                continue
            q = (s.get("prompt") or "")[:60]
            add(f"    #{s.get('turn'):03d}  Δ={d:.2e}  method={s.get('method')}  Q: {q!r}")
    if (not by_meta or not (by_meta[0].get("metacog_n") or 0)) and (
        not by_delta or not (by_delta[0].get("total_delta") or 0)
    ):
        add("  (nothing surfaced — no high-metacog turns and no Δ)")

    if skipped:
        add("")
        add(sub)
        add("  SKIPPED TURNS  ·  reasons (count)")
        add(sub)
        add("")
        for r, n in sorted(skipped.items(), key=lambda t: -t[1]):
            add(f"    [{n:>3}]  {r}")

    add("")
    add(sub)
    add("  DISCUSSION  ·  auto-summary")
    add(sub)
    add("")
    discussion = _generate_discussion(
        method_counts, method_applied, method_deltas, method_losses,
        cumulative_per_layer, deltas_over_time, sidecars,
    )
    for paragraph in discussion:
        for w in textwrap.wrap(paragraph, 68):
            add(f"  {w}")
        add("")

    add(sub)
    add("  ARTIFACTS")
    add(sub)
    add("")
    add(f"  Adapter (cumulative)  {adapter_path}")
    if adapter_size:
        add(f"                        size: {_human_size(adapter_size)}")
    n_turn_sf = len(list(run_dir.glob("turn_*.safetensors")))
    add(f"  Per-turn checkpoints  {n_turn_sf} files in {run_dir.name}/")
    add(f"  History               {run_dir / 'history.jsonl'}")
    add("")
    add("  Fuse for deployment:")
    add(f"    mlx_lm fuse \\")
    add(f"      --model {model_repo} \\")
    add(f"      --adapter-path {run_dir} \\")
    add(f"      --save-path ~/.mlx/models/<your-name>/  --dequantize")
    add("")
    add("  Resume training:")
    add(f"    mlx train live --model {model_alias} --adapter {adapter_path}")
    add("")
    add(rule)

    return "\n".join(lines)


def _generate_discussion(method_counts, method_applied, method_deltas, method_losses,
                         cumulative_per_layer, deltas_over_time, sidecars) -> list[str]:
    out: list[str] = []
    if not sidecars:
        return ["No turn data — nothing to summarize."]

    n_total = sum(method_counts.values())
    n_applied = sum(method_applied.values())
    apply_rate = n_applied / n_total if n_total else 0
    if apply_rate >= 0.8:
        out.append(
            f"Application rate was high ({n_applied}/{n_total} = {apply_rate:.0%}) — methods "
            "fired on most turns, suggesting the gating thresholds were well-matched to the "
            "turn quality."
        )
    elif apply_rate <= 0.3:
        out.append(
            f"Application rate was low ({n_applied}/{n_total} = {apply_rate:.0%}) — most turns "
            "were skipped. Consider lowering thresholds or trying a different method that "
            "fires more readily."
        )

    # Method dominance
    if method_counts:
        top_method, top_count = max(method_counts.items(), key=lambda t: t[1])
        if top_count / n_total >= 0.6:
            out.append(
                f"The {top_method} method dominated this run ({top_count}/{n_total} turns). "
                "If this run was supposed to compare methods, consider :cycle or --compare next time."
            )

    # Trajectory shape
    nz = [d for d in deltas_over_time if d > 0]
    if len(nz) >= 5:
        early = sum(nz[: len(nz) // 3]) / max(1, len(nz) // 3)
        late = sum(nz[-len(nz) // 3 :]) / max(1, len(nz) // 3)
        if late > early * 2:
            out.append("Δ-magnitude grew over the run — the methods are moving the model further per turn. "
                       "Consider an LR decay or eval-gating to avoid overshoot.")
        elif early > late * 2:
            out.append("Δ-magnitude shrank over the run — the methods are converging. The trajectory is "
                       "settling into a stable point.")

    # Layer concentration
    if any(cumulative_per_layer):
        peak = max(cumulative_per_layer)
        peak_idx = cumulative_per_layer.index(peak)
        bottom_quartile = sum(1 for v in cumulative_per_layer if v < peak * 0.25)
        if bottom_quartile >= len(cumulative_per_layer) // 2:
            out.append(
                f"Per-layer activity was concentrated near layer {peak_idx} — over half the "
                "LoRA layers received less than a quarter of the peak update. The methods "
                "have a clear preferred locus."
            )

    if not out:
        out.append("Run complete. Examine the trajectory and per-layer activity above to assess the trend.")
    return out


def render_diff_report(run_a: Path, run_b: Path) -> str:
    """Side-by-side run comparison."""
    a = _read_history(run_a)
    b = _read_history(run_b)
    cfg_a = _read_config(run_a)
    cfg_b = _read_config(run_b)

    rule = "═" * 70
    sub = "─" * 70
    lines: list[str] = []
    lines.append(rule)
    lines.append(f"  COMPARISON  ·  {run_a.name}  vs  {run_b.name}")
    lines.append(rule)
    lines.append("")
    lines.append(f"  A: {run_a}")
    lines.append(f"  B: {run_b}")
    lines.append("")
    lines.append(sub)
    lines.append("  CONFIG")
    lines.append(sub)
    keys = sorted(set(cfg_a) | set(cfg_b))
    for k in keys:
        va, vb = cfg_a.get(k), cfg_b.get(k)
        marker = " " if va == vb else "≠"
        lines.append(f"  {marker} {k:24s}  A={va!r:36}  B={vb!r}")
    lines.append("")
    lines.append(sub)
    lines.append("  TURNS")
    lines.append(sub)
    lines.append(f"  A: {len(a)} turns,  total Σ|Δ| = {sum(t.get('total_delta') or 0 for t in a):.3e}")
    lines.append(f"  B: {len(b)} turns,  total Σ|Δ| = {sum(t.get('total_delta') or 0 for t in b):.3e}")
    lines.append("")
    lines.append(rule)
    return "\n".join(lines)
