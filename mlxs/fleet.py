"""fleet — the 1000-redundancy lattice.

Deploying inference is brittle: one mlxs version × one startup method ×
one model artifact. If any axis breaks, you have nothing. Bacteria don't
work that way — they have many redundant paths to the same metabolic
output, and which path dominates depends on conditions.

This module enumerates a 10 × 10 × 10 = 1000-cell lattice of:

  • MLXS_VARIANTS    — codebase / install permutations
  • STARTUP_METHODS  — how the server gets launched
  • MODEL_VARIANTS   — model artifacts and quantization levels

and runs a trial harness over the lattice (or a filtered subset). Each
trial spawns one server, probes /health or attempts a first token,
records success+latency or the failure signature, and feeds the result
back into the body model:

  • survivors get cached as a recipe-equivalent (the configuration that
    actually worked under whatever conditions)
  • failures append to residue with their error tail (Godel residue)

Trials respect the supervisor's bench wrapper at ~/.supervision/run-bench
so only one instance per model size runs concurrently.

Designed not to actually run all 1000 in one go — that's 1–3 hours and
multi-GB memory. Use --sample N or --filter for smoke runs; cron a slow
sweep for full coverage.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


TRIALS_PATH = Path.home() / ".mlx" / "fleet-trials.jsonl"
SURVIVORS_PATH = Path.home() / ".mlx" / "fleet-survivors.jsonl"
BENCH_WRAPPER = Path.home() / ".supervision" / "run-bench"

DEFAULT_PROBE_PORT_BASE = 19000
DEFAULT_PROBE_TIMEOUT_S = 90
DEFAULT_FIRST_TOKEN_TIMEOUT_S = 30
DEFAULT_SMOKE_TIMEOUT_S = 60


# ─── Axes — 10 variants each ──────────────────────────────────────────────
# Tuples are (id, label, kwargs-or-env-overrides). Ten per axis; the
# Cartesian product is the lattice.

MLXS_VARIANTS: list[dict] = [
    {"id": "head",            "kind": "current_tree", "env": {}},
    {"id": "head_python311",  "kind": "current_tree",
     "python": "/opt/homebrew/opt/python@3.11/bin/python3.11", "env": {}},
    {"id": "head_unbuffered", "kind": "current_tree",
     "env": {"PYTHONUNBUFFERED": "1"}},
    {"id": "metal_cache_0",   "kind": "current_tree",
     "env": {"MLX_METAL_CACHE_LIMIT_GB": "0"}},
    {"id": "metal_cache_8",   "kind": "current_tree",
     "env": {"MLX_METAL_CACHE_LIMIT_GB": "8"}},
    {"id": "mlx_debug",       "kind": "current_tree",
     "env": {"MLX_DEBUG": "1"}},
    {"id": "tokenizers_fast", "kind": "current_tree",
     "env": {"TOKENIZERS_PARALLELISM": "true"}},
    {"id": "no_hf_cache",     "kind": "current_tree",
     "env": {"HF_HUB_OFFLINE": "1"}},
    {"id": "limit_threads",   "kind": "current_tree",
     "env": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}},
    {"id": "ulimit_relaxed",  "kind": "current_tree",
     "env": {"_FLEET_ULIMIT": "65536"}},
]


STARTUP_METHODS: list[dict] = [
    {"id": "mlx_serve",          "argv": ["mlx", "serve", "{alias}", "--port", "{port}"]},
    {"id": "mlx_serve_no_mtp",   "argv": ["mlx", "serve", "{alias}", "--port", "{port}", "--no-mtp"]},
    {"id": "mlx_serve_socratic", "argv": ["mlx", "serve", "{alias}", "--port", "{port}", "--socratic"]},
    {"id": "mlx_serve_quiet",    "argv": ["mlx", "serve", "{alias}", "--port", "{port}", "--no-banner"]},
    {"id": "mlx_lm_direct",      "argv": ["python", "-m", "mlx_lm.server",
                                            "--model", "{repo}", "--port", "{port}"]},
    {"id": "mlx_lm_log_level",   "argv": ["python", "-m", "mlx_lm.server",
                                            "--model", "{repo}", "--port", "{port}",
                                            "--log-level", "DEBUG"]},
    {"id": "mlx_lm_trust_remote","argv": ["python", "-m", "mlx_lm.server",
                                            "--model", "{repo}", "--port", "{port}",
                                            "--trust-remote-code"]},
    {"id": "mlx_start",          "argv": ["mlx", "start", "{alias}", "--port", "{port}"]},
    {"id": "mlx_ensure",         "argv": ["mlx", "ensure-server", "{alias}", "--port", "{port}"]},
    {"id": "cells_run",          "argv": ["mlx", "cells", "run", "mlxs.server.serve",
                                            "--model", "{repo}", "--port", "{port}"]},
]


MODEL_VARIANTS: list[dict] = [
    {"id": "llama-3.2-1b-q4",      "size": "1b", "alias": "llama1b",
     "repo": "mlx-community/Llama-3.2-1B-Instruct-4bit"},
    {"id": "llama-3.2-1b-bf16",    "size": "1b", "alias": "llama1b-bf16",
     "repo": "mlx-community/Llama-3.2-1B-Instruct-bf16"},
    {"id": "llama-3.2-1b-8bit",    "size": "1b", "alias": "llama1b-8bit",
     "repo": "mlx-community/Llama-3.2-1B-Instruct-8bit"},
    {"id": "llama-3.2-1b-fp16",    "size": "1b", "alias": "llama1b-fp16",
     "repo": "mlx-community/Llama-3.2-1B-Instruct-fp16"},
    {"id": "llama-3.2-3b-q4",      "size": "3b", "alias": "llama3b",
     "repo": "mlx-community/Llama-3.2-3B-Instruct-4bit"},
    {"id": "llama-3.2-3b-bf16",    "size": "3b", "alias": "llama3b-bf16",
     "repo": "mlx-community/Llama-3.2-3B-Instruct-bf16"},
    {"id": "llama-3.2-3b-8bit",    "size": "3b", "alias": "llama3b-8bit",
     "repo": "mlx-community/Llama-3.2-3B-Instruct-8bit"},
    {"id": "llama-3.2-3b-fp16",    "size": "3b", "alias": "llama3b-fp16",
     "repo": "mlx-community/Llama-3.2-3B-Instruct-fp16"},
    {"id": "llama-3.2-1b-meta",    "size": "1b", "alias": "llama1b-meta",
     "repo": "meta-llama/Llama-3.2-1B-Instruct"},
    {"id": "llama-3.2-3b-meta",    "size": "3b", "alias": "llama3b-meta",
     "repo": "meta-llama/Llama-3.2-3B-Instruct"},
]

# Supervisor rule: 70B is banned for fleet trials. Filter prevents
# accidental inclusion if the model list ever grows.
_BANNED_SUBSTRINGS = ("70b", "70B", "Llama-3.3-70B", "Qwen-3.5", "qwen-3.5")


# ─── Lattice ──────────────────────────────────────────────────────────────

@dataclass
class Cell:
    mlxs: str
    method: str
    model: str
    cell_id: str
    size: str  # "1b" or "3b" — drives the supervisor bench-lock

    def to_dict(self) -> dict:
        return asdict(self)


def lattice(*, exclude_banned: bool = True) -> list[Cell]:
    """Return all 1000 cells of the lattice."""
    out: list[Cell] = []
    for mv, sm, kv in itertools.product(MLXS_VARIANTS, STARTUP_METHODS, MODEL_VARIANTS):
        if exclude_banned and any(b in kv["repo"] for b in _BANNED_SUBSTRINGS):
            continue
        out.append(Cell(
            mlxs=mv["id"], method=sm["id"], model=kv["id"],
            cell_id=f"{mv['id']}__{sm['id']}__{kv['id']}",
            size=kv["size"],
        ))
    return out


def filter_cells(cells: list[Cell], *,
                  mlxs: str | None = None,
                  method: str | None = None,
                  model: str | None = None,
                  size: str | None = None) -> list[Cell]:
    out = cells
    if mlxs:
        out = [c for c in out if mlxs in c.mlxs]
    if method:
        out = [c for c in out if method in c.method]
    if model:
        out = [c for c in out if model in c.model]
    if size:
        out = [c for c in out if c.size == size]
    return out


# ─── Trial harness ────────────────────────────────────────────────────────

def _compose_argv(method: dict, model: dict, port: int) -> list[str]:
    argv = []
    for tok in method["argv"]:
        argv.append(tok.format(alias=model["alias"], repo=model["repo"], port=port))
    return argv


def _build_env(mlxs_v: dict) -> dict:
    env = os.environ.copy()
    env.update(mlxs_v.get("env", {}))
    return env


def _probe_port(port: int, *, timeout: float) -> tuple[bool, str]:
    """Wait until /health responds or timeout elapses."""
    import urllib.request
    deadline = time.time() + timeout
    last_err = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",
                                         timeout=2) as r:
                if 200 <= r.status < 500:
                    return True, f"health_status={r.status}"
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
        time.sleep(0.5)
    return False, last_err or "timeout"


def _smoke_probe(port: int, *, model: str = "default",
                  timeout: float = DEFAULT_SMOKE_TIMEOUT_S) -> tuple[bool, str]:
    """Send a tiny chat completion. A server can have /health=200 and still
    be incoherent — only token output proves the model can save us."""
    import urllib.request
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "say ok"}],
        "max_tokens": 4,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body, method="POST",
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = r.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(payload)
            choices = obj.get("choices", [])
            if choices and choices[0].get("message", {}).get("content"):
                return True, f"got_token: {choices[0]['message']['content'][:30]!r}"
            return False, f"no_content: {payload[:200]}"
        except json.JSONDecodeError:
            return False, f"bad_json: {payload[:200]}"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def trial_one(cell: Cell, *,
              port: int,
              probe_timeout: float = DEFAULT_PROBE_TIMEOUT_S,
              dry_run: bool = False) -> dict:
    """Spawn one cell, probe, record outcome."""
    mlxs_v = next(m for m in MLXS_VARIANTS if m["id"] == cell.mlxs)
    method_v = next(m for m in STARTUP_METHODS if m["id"] == cell.method)
    model_v = next(m for m in MODEL_VARIANTS if m["id"] == cell.model)

    argv = _compose_argv(method_v, model_v, port)
    env = _build_env(mlxs_v)
    python_override = mlxs_v.get("python")
    if python_override and argv and argv[0] == "python":
        argv[0] = python_override

    # Supervisor lock: wrap through run-bench when the wrapper exists.
    if BENCH_WRAPPER.exists() and os.access(BENCH_WRAPPER, os.X_OK):
        argv = [str(BENCH_WRAPPER), cell.size] + argv

    record: dict[str, Any] = {
        "ts": time.time(),
        "cell": cell.to_dict(),
        "argv": argv,
        "port": port,
        "env_overrides": list(mlxs_v.get("env", {}).keys()),
    }

    if dry_run:
        record["dry_run"] = True
        return record

    t0 = time.time()
    proc = None
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=env, text=True)
        ok, why = _probe_port(port, timeout=probe_timeout)
        record["probe_ok"] = ok
        record["probe_reason"] = why
        record["spawn_to_health_s"] = time.time() - t0

        # Smoke probe: a server with /health=200 but no inference can't save us.
        # Only token emission counts as living tissue.
        if ok:
            smoke_ok, smoke_why = _smoke_probe(port, model=model_v["alias"])
            record["smoke_ok"] = smoke_ok
            record["smoke_reason"] = smoke_why
            record["spawn_to_token_s"] = time.time() - t0
            if not smoke_ok:
                # Health says alive; tokens say comatose. Demote to fail.
                record["probe_ok"] = False
                record["probe_reason"] = f"smoke_failed: {smoke_why}"

        if not record.get("probe_ok") and proc.poll() is None:
            # Capture some output for diagnosis
            try:
                proc.terminate()
                out, _ = proc.communicate(timeout=5)
            except Exception:  # noqa: BLE001
                proc.kill()
                out = ""
            record["log_tail"] = (out or "")[-2000:]
    except FileNotFoundError as e:
        record["probe_ok"] = False
        record["probe_reason"] = f"argv-not-found: {e}"
    except Exception as e:  # noqa: BLE001
        record["probe_ok"] = False
        record["probe_reason"] = f"{type(e).__name__}: {e}"
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                proc.kill()

    return record


def append_trial(rec: dict) -> None:
    TRIALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TRIALS_PATH.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError:
        pass


def read_trials() -> list[dict]:
    if not TRIALS_PATH.exists():
        return []
    out: list[dict] = []
    try:
        with TRIALS_PATH.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return out


def survivors() -> list[dict]:
    """Cells whose most-recent trial passed."""
    trials = read_trials()
    by_cell: dict[str, dict] = {}
    for t in trials:
        cid = t.get("cell", {}).get("cell_id")
        if not cid:
            continue
        prior = by_cell.get(cid)
        if prior is None or t.get("ts", 0) > prior.get("ts", 0):
            by_cell[cid] = t
    return [t for t in by_cell.values() if t.get("probe_ok")]


def write_survivors_snapshot() -> int:
    surv = survivors()
    SURVIVORS_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with SURVIVORS_PATH.open("w") as f:
            for t in surv:
                f.write(json.dumps(t, default=str) + "\n")
    except OSError:
        return -1
    return len(surv)


def _record_to_residue(rec: dict) -> None:
    if rec.get("probe_ok"):
        return
    try:
        from mlxs.residue import log_residue
        sig = (rec.get("probe_reason") or "")[:200]
        cell = rec.get("cell", {})
        log_residue(
            f"fleet:{cell.get('cell_id', '?')}:{sig}",
            outcome="fleet_failed",
            attempts=[{"by": "fleet", "argv": rec.get("argv")}],
            raw_tail=(rec.get("log_tail") or "")[-1000:],
        )
    except Exception:  # noqa: BLE001
        pass


def run_fleet(cells: list[Cell], *,
              port_base: int = DEFAULT_PROBE_PORT_BASE,
              probe_timeout: float = DEFAULT_PROBE_TIMEOUT_S,
              dry_run: bool = False) -> dict:
    """Trial each cell in sequence. Returns summary."""
    started = time.time()
    n_ok = n_fail = 0
    for i, cell in enumerate(cells):
        port = port_base + (i % 1000)
        rec = trial_one(cell, port=port, probe_timeout=probe_timeout, dry_run=dry_run)
        append_trial(rec)
        if not dry_run:
            if rec.get("probe_ok"):
                n_ok += 1
            else:
                n_fail += 1
                _record_to_residue(rec)
    if not dry_run:
        write_survivors_snapshot()
    return {
        "trials": len(cells),
        "ok": n_ok,
        "fail": n_fail,
        "elapsed_s": time.time() - started,
        "trials_log": str(TRIALS_PATH),
        "survivors_log": str(SURVIVORS_PATH),
    }


# ─── CLI ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mlx fleet",
                                  description="The 1000-redundancy server-bringup lattice.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Show the lattice without running anything")
    p_plan.add_argument("--mlxs")
    p_plan.add_argument("--method")
    p_plan.add_argument("--model")
    p_plan.add_argument("--size", choices=["1b", "3b"])
    p_plan.add_argument("--limit", type=int, default=20)

    p_trial = sub.add_parser("trial", help="Trial a slice of the lattice")
    p_trial.add_argument("--mlxs")
    p_trial.add_argument("--method")
    p_trial.add_argument("--model")
    p_trial.add_argument("--size", choices=["1b", "3b"])
    p_trial.add_argument("--sample", type=int, default=None,
                         help="Random subsample size (default: all matching)")
    p_trial.add_argument("--probe-timeout", type=float,
                         default=DEFAULT_PROBE_TIMEOUT_S)
    p_trial.add_argument("--port-base", type=int, default=DEFAULT_PROBE_PORT_BASE)
    p_trial.add_argument("--dry-run", action="store_true")

    p_surv = sub.add_parser("survivors", help="Show cells that most-recently succeeded")
    p_surv.add_argument("--limit", type=int, default=50)

    p_best = sub.add_parser("best", help="Aggregate per-cell win/loss ratio")
    p_best.add_argument("--limit", type=int, default=20)

    sub.add_parser("residue", help="Show fleet failures recorded in residue")

    args = ap.parse_args(argv)

    if args.cmd == "plan":
        cells = filter_cells(lattice(),
                              mlxs=args.mlxs, method=args.method,
                              model=args.model, size=args.size)
        print(f"  matrix: {len(MLXS_VARIANTS)} mlxs × {len(STARTUP_METHODS)} method × "
              f"{len(MODEL_VARIANTS)} model = {len(MLXS_VARIANTS)*len(STARTUP_METHODS)*len(MODEL_VARIANTS)}")
        print(f"  filtered: {len(cells)} cells")
        for c in cells[: args.limit]:
            print(f"    {c.cell_id}  ({c.size})")
        if len(cells) > args.limit:
            print(f"    …(+{len(cells) - args.limit} more)")
        return 0

    if args.cmd == "trial":
        cells = filter_cells(lattice(),
                              mlxs=args.mlxs, method=args.method,
                              model=args.model, size=args.size)
        if args.sample is not None and args.sample < len(cells):
            import random
            random.shuffle(cells)
            cells = cells[: args.sample]
        if args.dry_run:
            print(f"  would trial {len(cells)} cells (dry run; no spawns).")
            for c in cells[:10]:
                print(f"    {c.cell_id}")
            if len(cells) > 10:
                print(f"    …(+{len(cells) - 10} more)")
            return 0
        summary = run_fleet(cells,
                            port_base=args.port_base,
                            probe_timeout=args.probe_timeout)
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "survivors":
        surv = survivors()[: args.limit]
        if not surv:
            print("(no survivors yet — run `mlx fleet trial` first)")
            return 0
        for t in surv:
            cell = t.get("cell", {})
            ms = t.get("spawn_to_health_s", 0.0)
            print(f"  ✓ {cell.get('cell_id'):60}  {ms:6.1f}s  {t.get('probe_reason', '')}")
        return 0

    if args.cmd == "best":
        # Aggregate per-cell wins/losses across all trials.
        agg: dict[str, dict[str, Any]] = {}
        for t in read_trials():
            cid = t.get("cell", {}).get("cell_id")
            if not cid:
                continue
            a = agg.setdefault(cid, {"wins": 0, "losses": 0, "last_ms": None})
            if t.get("probe_ok"):
                a["wins"] += 1
                a["last_ms"] = t.get("spawn_to_health_s")
            else:
                a["losses"] += 1
        rows = sorted(agg.items(),
                       key=lambda kv: (kv[1]["wins"] / max(1, kv[1]["wins"] + kv[1]["losses"]),
                                        kv[1]["wins"]),
                       reverse=True)
        for cid, a in rows[: args.limit]:
            total = a["wins"] + a["losses"]
            ratio = a["wins"] / total if total else 0.0
            print(f"  {cid:60}  win={a['wins']:>3}  loss={a['losses']:>3}  ratio={ratio:.2f}")
        return 0

    if args.cmd == "residue":
        try:
            from mlxs.residue import read_residue
        except ImportError:
            print("residue module unavailable")
            return 1
        rows = [r for r in read_residue() if r.get("sig", "").startswith("fleet:")]
        for r in rows[-50:]:
            print(f"  {r.get('ts', 0):.0f}  {r.get('sig', '')[:120]}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
