"""body — one-keystroke animation of the self-healing mesh.

The body model is built but doesn't breathe until something runs the
cells. This module is that something. `mlx body start` spawns the
canonical set as detached background processes:

  • mend       Llama-driven diagnoser cell (apoptosis-aware via CellRunner)
  • sentinel   POSIX-shell outside layer (no Python deps; survives mlxs melt)

`mlx body stop` SIGTERMs them. `mlx body status` reads the pidfile and
each cell's last heartbeat to show who's alive.

Pidfile: ~/.mlx/cells/_body.pids.json
Logs:    ~/.mlx/cells/<name>.out.log
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


CELL_DIR = Path.home() / ".mlx" / "cells"
PIDFILE = CELL_DIR / "_body.pids.json"


def _ensure() -> None:
    CELL_DIR.mkdir(parents=True, exist_ok=True)


def _read_pids() -> dict[str, int]:
    if not PIDFILE.exists():
        return {}
    try:
        return json.loads(PIDFILE.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _write_pids(pids: dict[str, int]) -> None:
    _ensure()
    try:
        PIDFILE.write_text(json.dumps(pids, indent=2))
    except OSError:
        pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def _last_beat(name: str) -> float | None:
    p = CELL_DIR / f"{name}.jsonl"
    if not p.exists():
        return None
    try:
        with p.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 4096))
            tail = f.read().decode("utf-8", errors="replace")
        last_line = tail.strip().split("\n")[-1]
        return float(json.loads(last_line).get("ts", 0))
    except (OSError, ValueError, json.JSONDecodeError):
        return None


# ─── Spawn helpers ────────────────────────────────────────────────────────

def _spawn_detached(name: str, argv: list[str], *,
                    log_name: str | None = None,
                    cwd: Path | None = None) -> int:
    """Spawn a detached background process. Returns pid."""
    _ensure()
    log_path = CELL_DIR / f"{log_name or name}.out.log"
    log = open(log_path, "ab", buffering=0)
    proc = subprocess.Popen(
        argv,
        stdout=log, stderr=log, stdin=subprocess.DEVNULL,
        cwd=str(cwd) if cwd else None,
        start_new_session=True,
    )
    return proc.pid


def _mlx_bin() -> str:
    """Resolve the mlx CLI binary, even if argv[0] is python."""
    import shutil
    return shutil.which("mlx") or "mlx"


def _mlxs_repo_root() -> Path:
    """The mlxs editable-install root (the dir containing the package)."""
    here = Path(__file__).resolve()
    return here.parent.parent  # body.py → mlxs/ → repo root


# ─── Start / stop / status ────────────────────────────────────────────────

def start_body(*, workspace: Path | None = None,
               with_sentinel: bool = True,
               with_jetsam: bool = True) -> dict:
    """Spawn mend + sentinel + jetsam-watch as detached background cells."""
    _ensure()
    workspace = workspace or _mlxs_repo_root()
    pids = _read_pids()
    out: dict = {"started": [], "already_running": [], "errors": []}

    # mend — wrapped by CellRunner for backoff-restart on apoptosis
    if pids.get("mend") and _alive(pids["mend"]):
        out["already_running"].append({"name": "mend", "pid": pids["mend"]})
    else:
        try:
            argv = [_mlx_bin(), "cells", "run", "mlxs.heal.mend",
                    "--workspace", str(workspace)]
            pid = _spawn_detached("mend", argv)
            pids["mend"] = pid
            out["started"].append({"name": "mend", "pid": pid,
                                    "log": str(CELL_DIR / "mend.out.log")})
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"mend: {type(e).__name__}: {e}")

    # jetsam-watch — proactive memory-pressure cooperation
    if with_jetsam:
        if pids.get("jetsam-watch") and _alive(pids["jetsam-watch"]):
            out["already_running"].append({"name": "jetsam-watch",
                                            "pid": pids["jetsam-watch"]})
        else:
            try:
                argv = [_mlx_bin(), "jetsam", "watch"]
                pid = _spawn_detached("jetsam-watch", argv)
                pids["jetsam-watch"] = pid
                out["started"].append({"name": "jetsam-watch", "pid": pid,
                                        "log": str(CELL_DIR / "jetsam-watch.out.log")})
            except Exception as e:  # noqa: BLE001
                out["errors"].append(f"jetsam-watch: {type(e).__name__}: {e}")

    # sentinel — POSIX shell outside layer
    if with_sentinel:
        if pids.get("sentinel") and _alive(pids["sentinel"]):
            out["already_running"].append({"name": "sentinel",
                                            "pid": pids["sentinel"]})
        else:
            sentinel_path = _mlxs_repo_root() / "mlxs" / "heal" / "sentinel.sh"
            if not sentinel_path.exists():
                out["errors"].append(f"sentinel.sh not found at {sentinel_path}")
            else:
                try:
                    argv = ["bash", str(sentinel_path)]
                    pid = _spawn_detached("sentinel", argv)
                    pids["sentinel"] = pid
                    out["started"].append({"name": "sentinel", "pid": pid,
                                            "log": str(CELL_DIR / "sentinel.out.log")})
                except Exception as e:  # noqa: BLE001
                    out["errors"].append(f"sentinel: {type(e).__name__}: {e}")

    _write_pids(pids)
    return out


def stop_body(*, names: list[str] | None = None) -> dict:
    """SIGTERM each tracked cell; SIGKILL after grace period if still alive."""
    pids = _read_pids()
    targets = names or list(pids.keys())
    out: dict = {"stopped": [], "already_dead": [], "errors": []}
    grace_s = 3.0

    for name in targets:
        pid = pids.get(name)
        if pid is None:
            out["errors"].append(f"{name}: not tracked")
            continue
        if not _alive(pid):
            out["already_dead"].append({"name": name, "pid": pid})
            pids.pop(name, None)
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except (OSError, ProcessLookupError) as e:
            out["errors"].append(f"{name} SIGTERM: {e}")
            continue
        # Grace period
        deadline = time.time() + grace_s
        while time.time() < deadline and _alive(pid):
            time.sleep(0.1)
        if _alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        out["stopped"].append({"name": name, "pid": pid})
        pids.pop(name, None)

    _write_pids(pids)
    return out


def status_body() -> list[dict]:
    """Return rows for every tracked cell + every reporting cell on disk."""
    pids = _read_pids()
    rows: list[dict] = []
    seen: set[str] = set()
    now = time.time()

    for name, pid in pids.items():
        beat = _last_beat(name)
        rows.append({
            "name": name,
            "pid": pid,
            "alive": _alive(pid),
            "last_beat_ts": beat,
            "last_beat_age_s": (now - beat) if beat else None,
            "tracked": True,
        })
        seen.add(name)

    # Surface untracked cells too — anything reporting heartbeats that we
    # didn't spawn ourselves (watchdog, heartbeat-sampler, etc.)
    if CELL_DIR.exists():
        for p in CELL_DIR.glob("*.jsonl"):
            stem = p.stem
            if stem.startswith("_"):
                continue
            if stem in seen:
                continue
            beat = _last_beat(stem)
            rows.append({
                "name": stem,
                "pid": None,
                "alive": None,
                "last_beat_ts": beat,
                "last_beat_age_s": (now - beat) if beat else None,
                "tracked": False,
            })

    rows.sort(key=lambda r: (not r.get("tracked"),
                              r.get("last_beat_age_s") or 9e9))
    return rows


# ─── CLI ──────────────────────────────────────────────────────────────────

def _print_status(rows: list[dict]) -> None:
    if not rows:
        print("(body is dormant — `mlx body start` to animate it)")
        return
    width = max(len(r["name"]) for r in rows)
    for r in rows:
        if r.get("tracked"):
            ok = "✓" if r["alive"] else "✗"
            owner = "tracked"
        else:
            age = r.get("last_beat_age_s")
            ok = "·" if (age is not None and age < 30) else "?"
            owner = "ambient"
        pid = r.get("pid")
        age = r.get("last_beat_age_s")
        age_s = f"{age:5.1f}s" if isinstance(age, (int, float)) else "  -  "
        print(f"  {ok} {r['name']:<{width}}  pid={(pid or '-'):<7}  beat={age_s}  ({owner})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mlx body",
                                  description="Animate the self-healing mesh "
                                              "(mend + sentinel). Without "
                                              "this, the body model is "
                                              "designed but dormant.")
    sub = ap.add_subparsers(dest="cmd")  # not required; default → status

    p_start = sub.add_parser("start", help="Spawn mend + sentinel + jetsam-watch as detached cells")
    p_start.add_argument("--workspace", default=None,
                          help="Path Llama-driven mend may edit (default: mlxs repo root)")
    p_start.add_argument("--no-sentinel", action="store_true")
    p_start.add_argument("--no-jetsam", action="store_true")

    p_stop = sub.add_parser("stop", help="SIGTERM tracked cells")
    p_stop.add_argument("name", nargs="*", help="Specific cells to stop (default: all tracked)")

    sub.add_parser("status", help="Show body cells + ambient (watchdog, heartbeat-sampler)")
    sub.add_parser("restart", help="stop + start")
    sub.add_parser("logs", help="Print last few lines of each cell's stdout/stderr log")

    args = ap.parse_args(argv)

    cmd = args.cmd or "status"

    if cmd == "start":
        ws = Path(args.workspace).expanduser().resolve() if args.workspace else None
        result = start_body(workspace=ws,
                             with_sentinel=not args.no_sentinel,
                             with_jetsam=not args.no_jetsam)
        print(json.dumps(result, indent=2))
        print()
        _print_status(status_body())
        return 0 if not result.get("errors") else 1

    if cmd == "stop":
        names = args.name if args.name else None
        result = stop_body(names=names)
        print(json.dumps(result, indent=2))
        return 0 if not result.get("errors") else 1

    if cmd == "restart":
        stop_body()
        time.sleep(1)
        result = start_body()
        print(json.dumps(result, indent=2))
        print()
        _print_status(status_body())
        return 0 if not result.get("errors") else 1

    if cmd == "status":
        _print_status(status_body())
        return 0

    if cmd == "logs":
        for name in ("mend", "sentinel"):
            log = CELL_DIR / f"{name}.out.log"
            if not log.exists():
                continue
            print(f"─── {name} ── {log}")
            try:
                with log.open() as f:
                    f.seek(0, 2)
                    size = f.tell()
                    f.seek(max(0, size - 2000))
                    print(f.read())
            except OSError as e:
                print(f"  (read failed: {e})")
            print()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
