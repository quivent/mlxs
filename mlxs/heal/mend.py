"""mend — the Llama-driven diagnoser cell.

When a failure signature appears, mend dispatches `mlx train code` against
the source tree with the failure tail as the prompt. The train-code loop's
auto-revert is the safety belt: a wrong fix costs one test run, not a
corrupted tree.

Discovered fixes get cached as recipes in ~/.mlx/heal-recipes.jsonl;
identical signatures hit the cache before falling back to a fresh Llama
diagnosis. The library writes itself.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from mlxs.cell import Cell


RECIPES_PATH = Path.home() / ".mlx" / "heal-recipes.jsonl"
LOG_DIR = Path.home() / ".mlx" / "logs"
SHUTDOWN_LOG = LOG_DIR / "shutdown.jsonl"
SERVE_LOG_GLOB = "serve-*.log"

_MAX_TAIL = 8000
_TRAIN_CODE_TIMEOUT_S = 900
_COOLDOWN_S = 300.0


def _read_recipes() -> list[dict]:
    if not RECIPES_PATH.exists():
        return []
    out: list[dict] = []
    try:
        with RECIPES_PATH.open() as f:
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


def _append_recipe(rec: dict) -> None:
    RECIPES_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        with RECIPES_PATH.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def _tail(path: Path, n_bytes: int = _MAX_TAIL) -> str:
    if not path.exists():
        return ""
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - n_bytes))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def recent_failure() -> tuple[str, str | None]:
    """Pull recent failure context.

    Returns (combined_tail, signature) where signature is the last
    error/exception line, used to match against recipes.
    """
    parts: list[str] = []
    if SHUTDOWN_LOG.exists():
        parts.append("--- shutdown.jsonl ---\n" + _tail(SHUTDOWN_LOG, 2000))
    serve_logs = sorted(
        LOG_DIR.glob(SERVE_LOG_GLOB),
        key=lambda p: p.stat().st_mtime if p.exists() else 0,
        reverse=True,
    )
    if serve_logs:
        parts.append(f"--- {serve_logs[0].name} ---\n" + _tail(serve_logs[0], 6000))
    combined = "\n\n".join(parts)

    sig: str | None = None
    for line in combined.splitlines()[::-1]:
        if any(k in line for k in ("Error", "Exception", "Traceback", "FAILED")):
            sig = line.strip()[:200]
            break
    if sig is None and combined:
        sig = combined[-200:].strip()
    return combined, sig


def match_recipe(sig: str | None, recipes: list[dict]) -> dict | None:
    if not sig:
        return None
    for r in recipes:
        pat = r.get("sig", "")
        if not pat:
            continue
        try:
            if re.search(pat, sig):
                return r
        except re.error:
            if pat in sig:
                return r
    return None


def dispatch_train_code(prompt: str, workspace: Path) -> tuple[bool, str]:
    """Run `mlx train code` with the prompt; return (success, output_tail)."""
    cmd = [
        sys.executable, "-m", "mlxs", "train", "code",
        "--prompt", prompt,
        "--workspace", str(workspace),
        "--max-steps", "20",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=_TRAIN_CODE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return False, f"train code timed out after {_TRAIN_CODE_TIMEOUT_S}s"
    out = (r.stdout or "") + (r.stderr or "")
    success = r.returncode == 0 and "PASS" in out
    return success, out[-2000:]


class MendCell(Cell):
    """Llama-driven diagnoser cell."""

    name = "mend"
    heartbeat_interval = 30.0

    def __init__(self, workspace: Path) -> None:
        super().__init__()
        self.workspace = workspace
        self._last_signature: str | None = None
        self._last_run_at: float = 0.0

    def heal_self(self) -> bool:
        return self.workspace.exists() and self.workspace.is_dir()

    def work(self) -> None:
        tail, sig = recent_failure()
        if not sig:
            return

        if sig == self._last_signature and (time.time() - self._last_run_at) < _COOLDOWN_S:
            return
        self._last_signature = sig
        self._last_run_at = time.time()

        recipes = _read_recipes()
        match = match_recipe(sig, recipes)

        if match:
            self.heartbeat(event="recipe_match", sig=sig[:80],
                           fix_preview=match.get("fix", "")[:80])
            success, _summary = dispatch_train_code(
                match["fix"] + "\n\nFailure tail:\n" + tail, self.workspace)
            self._record_outcome(match, success)
            return

        prompt = (
            "A failure has occurred in mlxs. Diagnose and fix.\n\n"
            "Use <read>, <grep> to explore the codebase. <edit> only when sure. "
            "Always <test/> after a mutation. Auto-revert will roll back broken edits.\n\n"
            "Failure tail:\n" + tail
        )
        self.heartbeat(event="llama_dispatch", sig=sig[:80])
        success, summary = dispatch_train_code(prompt, self.workspace)
        self.heartbeat(event="llama_outcome", success=success,
                       summary_tail=summary[-200:])

        if success:
            _append_recipe({
                "sig": re.escape(sig[:120]),
                "fix": "(prior llama-discovered; see mind logs role=code)",
                "wins": 1,
                "losses": 0,
                "discovered_at": time.time(),
            })

    @staticmethod
    def _record_outcome(rec: dict, success: bool) -> None:
        rec_copy = dict(rec)
        rec_copy["wins"] = int(rec.get("wins", 0)) + (1 if success else 0)
        rec_copy["losses"] = int(rec.get("losses", 0)) + (0 if success else 1)
        rec_copy["last_seen"] = time.time()
        _append_recipe(rec_copy)


def _seed_recipes() -> int:
    """Hand-seed five common-failure recipes if the library is empty."""
    if RECIPES_PATH.exists() and RECIPES_PATH.stat().st_size > 0:
        return 0
    seeds = [
        {
            "sig": r"(safetensors|tensor).*(shape|dtype|format).*mismatch",
            "fix": ("The serve log shows a model-format mismatch. "
                    "Investigate the loader path in server/serve.py and the "
                    "alias in models_registry.py. The fix is usually one of: "
                    "(a) run `mlx convert <repo> --to mlx-q4`, "
                    "(b) switch the alias to a properly converted repo, "
                    "(c) update the loader to handle the new format."),
            "wins": 0, "losses": 0, "seeded": True,
        },
        {
            "sig": r"OSError.*Address already in use|EADDRINUSE",
            "fix": ("A serve port is occupied. Find the holding PID with "
                    "`lsof -i :<port>` and either kill it or pick another "
                    "port. If watchdog is involved, check shutdown.jsonl "
                    "for crash-loop quarantine."),
            "wins": 0, "losses": 0, "seeded": True,
        },
        {
            "sig": r"FileNotFoundError.*\.safetensors|missing.*shard",
            "fix": ("A safetensors shard is missing. Check the HF cache "
                    "completion for the alias; re-download if shards are "
                    "incomplete. If alias points to a moved repo, fix "
                    "models_registry.py."),
            "wins": 0, "losses": 0, "seeded": True,
        },
        {
            "sig": r"refus(ed|ing).*dirty.*tree|working tree is not clean",
            "fix": ("Develop chat refused on a dirty tree. Either stage and "
                    "commit the in-flight work, stash it, or pass "
                    "--accept-dirty if intentional."),
            "wins": 0, "losses": 0, "seeded": True,
        },
        {
            "sig": r"MemoryError|killed.*signal 9|out of memory|OOM",
            "fix": ("OOM. Park idle pools (`mlx pool park <n>`), evict the "
                    "LRU (`mlx cache evict`), and check zombie servers with "
                    "`mlx memory health` / `mlx memory heal`. Lower model "
                    "size if necessary."),
            "wins": 0, "losses": 0, "seeded": True,
        },
    ]
    for s in seeds:
        _append_recipe(s)
    return len(seeds)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mlx mend")
    ap.add_argument("--workspace", default=str(Path.cwd()),
                    help="Path Llama may edit during a mend run (default: cwd)")
    ap.add_argument("--once", action="store_true",
                    help="Run one diagnostic cycle and exit (no daemon)")
    ap.add_argument("--seed", action="store_true",
                    help="Hand-seed the recipe library if empty, then exit")
    args = ap.parse_args(argv)

    if args.seed:
        n = _seed_recipes()
        print(f"seeded {n} recipes → {RECIPES_PATH}")
        return 0

    cell = MendCell(workspace=Path(args.workspace).expanduser().resolve())
    if args.once:
        cell.work()
        cell.heartbeat(event="once_complete")
        return 0
    cell.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
