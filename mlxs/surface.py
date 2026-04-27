"""surface — bring problems to the user's eye, fast.

`mlx surface` is the one-screen "what's actually wrong right now" view.
It aggregates signals the system has been collecting in the background:
wedged processes, recent crashes, stuck cells, mid-load servers, residue
entries, fleet failures, memory pressure. Each issue is rendered with
severity + suggested next action.

The surfacing principle: every place mlxs writes a JSONL or jsonl-like
file is a place issues accumulate. Reading them is cheap; the user
doesn't have to remember what file to tail.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


SHUTDOWN_LOG = Path.home() / ".mlx" / "logs" / "shutdown.jsonl"
RESIDUE_PATH = Path.home() / ".mlx" / "residue.jsonl"
RECIPES_PATH = Path.home() / ".mlx" / "heal-recipes.jsonl"
CELLS_DIR = Path.home() / ".mlx" / "cells"
FLEET_TRIALS = Path.home() / ".mlx" / "fleet-trials.jsonl"
LINEAGE_PATH = Path.home() / ".mlx" / "lineage.jsonl"

# Thresholds
_STALE_BEAT_S = 60.0
_STUCK_LOAD_S = 900.0   # 15 min loading is too long
_RECENT_CRASH_S = 600.0 # crashes in last 10 min count as fresh


# ─── Helpers ──────────────────────────────────────────────────────────────

def _read_jsonl(path: Path, *, last_n: int | None = None) -> list[dict]:
    if not path.exists():
        return []
    out: list[dict] = []
    try:
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    if last_n is not None:
        out = out[-last_n:]
    return out


def _proc_state(pid: int) -> tuple[str, float] | None:
    try:
        out = subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "stat=,etime="],
            text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        return None
    if not out:
        return None
    parts = out.split(None, 1)
    if len(parts) < 2:
        return None
    stat = parts[0]
    etime = parts[1]
    age_s = 0.0
    try:
        if "-" in etime:
            d, rest = etime.split("-", 1)
            h, m, s = rest.split(":")
            age_s = int(d) * 86400 + int(h) * 3600 + int(m) * 60 + int(s)
        else:
            ch = etime.split(":")
            if len(ch) == 3:
                age_s = int(ch[0]) * 3600 + int(ch[1]) * 60 + int(ch[2])
            elif len(ch) == 2:
                age_s = int(ch[0]) * 60 + int(ch[1])
    except (ValueError, IndexError):
        pass
    return (stat, age_s)


# ─── Survey collectors ────────────────────────────────────────────────────

def _check_wedged_processes() -> list[dict]:
    """ps for any mlxs-serve process; flag Ts (suspended) or stuck-loading."""
    issues: list[dict] = []
    try:
        from mlxs.cli import _find_servers
        servers = _find_servers()
    except Exception:
        return issues

    for s in servers:
        try:
            pid = int(s.get("pid", 0))
        except (TypeError, ValueError):
            continue
        if not pid:
            continue
        info = _proc_state(pid)
        if info is None:
            continue
        stat, age_s = info
        if "T" in stat:
            issues.append({
                "severity": "critical",
                "kind": "wedged",
                "message": f"pid {pid} (port {s.get('port', '?')}) is in {stat} state — jetsam-suspended",
                "hint": f"`kill -9 {pid}` then re-spawn",
            })
        elif age_s > _STUCK_LOAD_S:
            health_ok = False
            try:
                from mlxs.cli import _server_health
                health_ok = _server_health("127.0.0.1", int(s.get("port", 0))) is not None
            except Exception:
                pass
            if not health_ok:
                issues.append({
                    "severity": "critical",
                    "kind": "stuck_load",
                    "message": f"pid {pid} (port {s.get('port', '?')}) has been loading for {age_s/60:.1f} min — likely stuck",
                    "hint": f"`mlx stop {pid}` then check `mlx postmortem` for the cause",
                })
    return issues


def _check_recent_crashes() -> list[dict]:
    issues: list[dict] = []
    rows = _read_jsonl(SHUTDOWN_LOG, last_n=20)
    now = time.time()
    fresh = [r for r in rows
             if r.get("event") == "disappeared"
             and (now - float(r.get("ts", 0))) < _RECENT_CRASH_S]
    if not fresh:
        return issues

    by_diag: dict[str, list[dict]] = {}
    for r in fresh:
        diag = (r.get("diagnostic") or "unknown")[:60]
        by_diag.setdefault(diag, []).append(r)
    for diag, rs in by_diag.items():
        ages = [(now - float(r.get("ts", 0))) / 60 for r in rs]
        ages_str = ", ".join(f"{a:.1f}m" for a in ages[:3])
        issues.append({
            "severity": "warning" if len(rs) < 3 else "critical",
            "kind": "recent_crash",
            "message": f"{len(rs)} server crash(es) in last 10 min — diagnostic: {diag}",
            "hint": f"`mlx postmortem llama` for the most recent forensic dump (ages: {ages_str})",
        })
    return issues


def _check_stale_cells() -> list[dict]:
    issues: list[dict] = []
    if not CELLS_DIR.exists():
        return issues
    now = time.time()
    for p in CELLS_DIR.glob("*.jsonl"):
        if p.stem.startswith("_"):
            continue
        try:
            with p.open("rb") as f:
                f.seek(0, 2)
                size = f.tell()
                if size == 0:
                    continue
                f.seek(max(0, size - 4096))
                tail = f.read().decode("utf-8", errors="replace")
            last = json.loads(tail.strip().split("\n")[-1])
            age = now - float(last.get("ts", 0))
            if age > _STALE_BEAT_S:
                issues.append({
                    "severity": "warning",
                    "kind": "stale_cell",
                    "message": f"cell {p.stem!r} hasn't beaten in {age:.0f}s",
                    "hint": f"`mlx body status` to inspect; `mlx body restart` to revive",
                })
        except (OSError, ValueError, json.JSONDecodeError):
            continue
    return issues


def _check_memory_pressure() -> list[dict]:
    issues: list[dict] = []
    try:
        from mlxs.cli import _available_memory_gb, _total_memory_gb, _running_mlx_rss_gb
        free = _available_memory_gb()
        total = _total_memory_gb()
        running = _running_mlx_rss_gb()
    except Exception:
        return issues
    if total <= 0:
        return issues
    pct_used = (total - free) / total
    if pct_used > 0.85:
        issues.append({
            "severity": "critical",
            "kind": "memory_pressure",
            "message": f"system memory {pct_used*100:.0f}% used "
                        f"({total - free:.1f} of {total:.1f} GB; mlx servers using {running:.1f} GB)",
            "hint": "park idle pools (`mlx pool park <n>`); kill any 70B you don't need",
        })
    elif pct_used > 0.70:
        issues.append({
            "severity": "warning",
            "kind": "memory_pressure",
            "message": f"system memory {pct_used*100:.0f}% used — getting tight",
            "hint": "watch with `mlx memory health`",
        })
    return issues


def _check_residue() -> list[dict]:
    rows = _read_jsonl(RESIDUE_PATH)
    if not rows:
        return []
    n = len(rows)
    return [{
        "severity": "info",
        "kind": "residue",
        "message": f"{n} residue entries waiting for review",
        "hint": "`mlx residue review` to ask Llama to propose new capabilities",
    }]


def _check_fleet_failures() -> list[dict]:
    rows = _read_jsonl(FLEET_TRIALS)
    if not rows:
        return []
    fails = sum(1 for r in rows if not r.get("probe_ok"))
    passes = len(rows) - fails
    if fails > passes and len(rows) >= 5:
        return [{
            "severity": "warning",
            "kind": "fleet_loss",
            "message": f"fleet trials: {fails} failed / {passes} passed",
            "hint": "`mlx fleet best` to see which configurations win",
        }]
    return []


def _check_split_brain() -> list[dict]:
    """Three liveness checks should agree. When they don't, the server is
    in a transitional or wedged state — surface that explicitly so the
    user sees the disagreement before it bites them."""
    issues: list[dict] = []
    try:
        from mlxs.cli import _find_servers, _readiness_checks
    except Exception:
        return issues

    try:
        servers = _find_servers()
    except Exception:
        return issues

    for s in servers:
        try:
            port = int(s.get("port", 0))
        except (TypeError, ValueError):
            continue
        if not port:
            continue
        try:
            checks = _readiness_checks(s.get("host", "127.0.0.1"), port,
                                        timeout_s=4.0)
        except Exception:
            continue
        n_pass = sum(checks.values())
        n_total = len(checks)
        if 0 < n_pass < n_total:
            disagree = [k for k, v in checks.items() if not v]
            agree = [k for k, v in checks.items() if v]
            sev = "warning" if n_pass >= 2 else "critical"
            alias = ""
            try:
                from mlxs.cli import _shortname_for
                alias = _shortname_for(s.get("model", "")) or ""
            except Exception:
                pass
            label = f"{alias}:{port}" if alias else f"port {port}"
            issues.append({
                "severity": sev,
                "kind": "split_brain",
                "message": f"{label} liveness split — {agree} pass, {disagree} fail",
                "hint": ("if /health passes but smoke fails, warmup may be "
                         "in progress; if smoke passes but process is missing, "
                         "ps is stale; if process passes but /health fails, "
                         "the server is starting or wedged"),
            })
    return issues


def _check_recipe_regression() -> list[dict]:
    rows = _read_jsonl(RECIPES_PATH)
    if len(rows) < 4:
        return []
    recent = rows[-10:]
    wins = sum(int(r.get("wins", 0)) for r in recent if not r.get("seeded"))
    losses = sum(int(r.get("losses", 0)) for r in recent if not r.get("seeded"))
    total = wins + losses
    if total < 4:
        return []
    ratio = wins / total
    if ratio < 0.4:
        return [{
            "severity": "warning",
            "kind": "recipe_regression",
            "message": f"recipe win-ratio {ratio:.2f} ({wins}/{total}) — mend may be regressing",
            "hint": "next mend run will trigger a self-rewriter pass; or `mlx genome roll --distill` now",
        }]
    return []


# ─── Top-level survey ─────────────────────────────────────────────────────

def survey() -> dict[str, Any]:
    issues: list[dict] = []
    for collector in (_check_wedged_processes,
                       _check_recent_crashes,
                       _check_stale_cells,
                       _check_memory_pressure,
                       _check_residue,
                       _check_fleet_failures,
                       _check_recipe_regression,
                       _check_split_brain):
        try:
            issues.extend(collector())
        except Exception as e:  # noqa: BLE001
            issues.append({
                "severity": "warning",
                "kind": "surface_collector_error",
                "message": f"{collector.__name__} raised: {type(e).__name__}: {e}",
                "hint": "(this is the surface itself failing — file an issue)",
            })

    by_sev = {"critical": 0, "warning": 0, "info": 0}
    for i in issues:
        by_sev[i.get("severity", "info")] = by_sev.get(i.get("severity", "info"), 0) + 1

    return {
        "ok": by_sev["critical"] == 0 and by_sev["warning"] == 0,
        "counts": by_sev,
        "issues": issues,
    }


# ─── Render ───────────────────────────────────────────────────────────────

def _render(survey_out: dict, *, json_mode: bool = False) -> int:
    if json_mode:
        print(json.dumps(survey_out, indent=2, default=str))
        return 0 if survey_out["ok"] else 1

    try:
        from mlxs._color import bold as _b, dim as _dim, red as _r, yellow as _y, green as _g, cyan as _c
    except Exception:
        _b = _dim = _r = _y = _g = _c = lambda s: s  # type: ignore

    issues = survey_out["issues"]
    counts = survey_out["counts"]

    if not issues:
        print(_g("✓ surface: nothing to surface — everything mlxs tracks looks fine"))
        return 0

    print(_b(_y("══ mlx surface ══")))
    print(f"  {_r(str(counts['critical']) + ' critical')}  "
          f"{_y(str(counts['warning']) + ' warning')}  "
          f"{_dim(str(counts['info']) + ' info')}")
    print()

    sev_color = {"critical": _r, "warning": _y, "info": _dim}
    sev_marker = {"critical": "✗", "warning": "⚠", "info": "·"}

    for i in issues:
        sev = i.get("severity", "info")
        color = sev_color.get(sev, _dim)
        marker = sev_marker.get(sev, "·")
        kind = i.get("kind", "?")
        print(f"  {color(marker)} {color(kind):<24} {i.get('message', '')}")
        hint = i.get("hint")
        if hint:
            print(f"    {_dim('→ ' + hint)}")
    print()
    return 0 if survey_out["ok"] else 1


# ─── CLI ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mlx surface",
                                  description="One-screen view of every "
                                              "issue mlxs currently knows about.")
    ap.add_argument("--json", action="store_true", help="Emit JSON")
    ap.add_argument("--watch", type=int, metavar="SEC", default=None,
                    help="Re-run every SEC seconds (Ctrl-C to exit)")
    args = ap.parse_args(argv)

    if args.watch is not None and args.watch > 0:
        try:
            while True:
                # Clear screen for tidy refresh
                if not args.json:
                    print("\033[2J\033[H", end="")
                _render(survey(), json_mode=args.json)
                time.sleep(args.watch)
        except KeyboardInterrupt:
            return 0

    return _render(survey(), json_mode=args.json)


if __name__ == "__main__":
    raise SystemExit(main())
