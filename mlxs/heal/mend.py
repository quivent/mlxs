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

# Self-rewriter (Layer 2) state
_META_STATE_PATH = Path.home() / ".mlx" / "cells" / "_mend_meta.json"
_REGRESSION_WINDOW = 10        # look at last N outcomes
_REGRESSION_THRESHOLD = 0.4    # win ratio below this → trigger meta-mend
_META_COOLDOWN_S = 24 * 3600   # at most one meta-mend per day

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


# ─── Layer I — proposer/critic debate ─────────────────────────────────────
# Two Llama dispatches per fix: one proposes, one critiques. Only deploy
# if the critic green-lights. Cheap correctness multiplier on harder fixes.

_PROPOSER_SYSTEM = """\
You are the proposer in a two-agent debate about how to fix an mlxs
failure. Read the failure tail. Propose a SPECIFIC fix.

Output format:
  <plan>
  Cause: one sentence about what went wrong.
  Fix:   one paragraph; concrete files/edits/commands.
  Risk:  one sentence about what could go wrong.
  </plan>

Do NOT execute. Do NOT emit train-code XML tags. Just write the plan.
"""

_CRITIC_SYSTEM = """\
You are the critic in a two-agent debate. The proposer will give you a
<plan>. The user will give you a <failure>. Your job is to APPROVE or
REJECT the plan.

Output format exactly:
  <verdict>APPROVE</verdict>
  or
  <verdict>REJECT</verdict>
  <reason>one paragraph</reason>

Reject if: the plan is too vague to test, the plan would mask the
problem instead of fixing it, the plan rewrites unrelated code, or
the plan contradicts the failure evidence. Approve if the plan is
specific, testable, and addresses the actual root cause shown in the
failure.
"""


def _llama_quick(server: str, system: str, user: str, *,
                 model: str = "default", max_tokens: int = 1024) -> str:
    from mlxs.train.drive import _llama_chat
    return _llama_chat(server, system,
                        [{"role": "user", "content": user}],
                        model=model, temperature=0.3, max_tokens=max_tokens)


def debate_fix(failure_tail: str, *,
               server: str = "http://127.0.0.1:8081",
               model: str = "default") -> dict:
    """Run proposer→critic. Returns {'approved', 'plan', 'verdict', 'reason'}."""
    plan_reply = _llama_quick(server, _PROPOSER_SYSTEM,
                               f"<failure>\n{failure_tail}\n</failure>",
                               model=model)
    m_plan = re.search(r"<plan>(.*?)</plan>", plan_reply, re.S | re.I)
    plan = m_plan.group(1).strip() if m_plan else plan_reply.strip()

    critic_user = (
        f"<failure>\n{failure_tail}\n</failure>\n\n"
        f"<plan>\n{plan}\n</plan>"
    )
    critic_reply = _llama_quick(server, _CRITIC_SYSTEM, critic_user, model=model)
    m_v = re.search(r"<verdict>\s*(APPROVE|REJECT)\s*</verdict>",
                    critic_reply, re.I)
    m_r = re.search(r"<reason>(.*?)</reason>", critic_reply, re.S | re.I)
    verdict = (m_v.group(1).upper() if m_v else "REJECT")
    reason = (m_r.group(1).strip() if m_r else critic_reply.strip())

    return {
        "approved": verdict == "APPROVE",
        "plan": plan,
        "verdict": verdict,
        "reason": reason,
    }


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
        # Cytokine wake: if peers have apoptosed twice in 60s, force a run
        # even if no failure tail is visible yet.
        try:
            from mlxs.cell import read_signals
            recent = read_signals(since=time.time() - 60.0,
                                   kinds=("apoptosis", "quarantine"))
        except Exception:  # noqa: BLE001
            recent = []
        cytokine_alarm = len(recent) >= 2

        tail, sig = recent_failure()
        if cytokine_alarm and not sig:
            sig = f"cytokine-cluster:{len(recent)}-events-in-60s"
            tail = ("(no failure tail yet — woken by cytokine cluster)\n"
                    + json.dumps(recent[-3:], indent=2))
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
        else:
            # Godel residue: log what we couldn't fix.
            try:
                from mlxs.residue import log_residue
                log_residue(sig, outcome="llama_no_fix",
                            raw_tail=summary, attempts=[{"by": "mend.llama"}])
            except Exception:  # noqa: BLE001
                pass

        # Layer 2: opportunistically check whether the diagnoser itself
        # should self-rewrite. Cooldown prevents thrash.
        meta_outcome = maybe_run_meta_mend()
        if meta_outcome is not None:
            self.heartbeat(event="meta_mend", **meta_outcome)

    @staticmethod
    def _record_outcome(rec: dict, success: bool) -> None:
        rec_copy = dict(rec)
        rec_copy["wins"] = int(rec.get("wins", 0)) + (1 if success else 0)
        rec_copy["losses"] = int(rec.get("losses", 0)) + (0 if success else 1)
        rec_copy["last_seen"] = time.time()
        _append_recipe(rec_copy)


# ─── Layer 2 — the self-rewriter ──────────────────────────────────────────
# When mend's PASS/FAIL ratio over a rolling window degrades below threshold,
# dispatch `mlx train code` against mend.py itself with a self-improvement
# prompt. Auto-revert is the seatbelt.

def _read_meta_state() -> dict:
    if not _META_STATE_PATH.exists():
        return {"last_meta_run_at": 0.0}
    try:
        return json.loads(_META_STATE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {"last_meta_run_at": 0.0}


def _write_meta_state(state: dict) -> None:
    _META_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        _META_STATE_PATH.write_text(json.dumps(state))
    except OSError:
        pass


def _recent_recipe_outcomes(window: int = _REGRESSION_WINDOW) -> tuple[int, int]:
    """Return (wins, losses) summed across the last `window` recipe entries.

    The recipe library is append-only — newer rows for the same sig
    overwrite older counts on read. We're approximating "recent activity"
    by tailing the file.
    """
    if not RECIPES_PATH.exists():
        return 0, 0
    try:
        lines = RECIPES_PATH.read_text().splitlines()
    except OSError:
        return 0, 0
    wins = losses = 0
    for line in lines[-window:]:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("seeded"):
            continue
        wins += int(r.get("wins", 0))
        losses += int(r.get("losses", 0))
    return wins, losses


def _detect_regression() -> tuple[bool, str]:
    wins, losses = _recent_recipe_outcomes()
    total = wins + losses
    if total < 4:
        return False, f"insufficient samples ({total})"
    ratio = wins / total
    if ratio < _REGRESSION_THRESHOLD:
        return True, f"win_ratio={ratio:.2f} ({wins}/{total}) < {_REGRESSION_THRESHOLD}"
    return False, f"win_ratio={ratio:.2f} ({wins}/{total}) ok"


def _mlxs_source_root() -> Path:
    """Find the mlxs source root (the directory containing the package).

    The editable install means `mlxs/__init__.py` exists at a known
    location; its parent is the repo root.
    """
    here = Path(__file__).resolve()
    # mend.py → heal/ → mlxs/ → repo root
    return here.parent.parent.parent


def trigger_meta_mend(reason: str) -> tuple[bool, str]:
    """Dispatch a train-code session against mend.py itself.

    Returns (success, summary_tail).
    """
    repo = _mlxs_source_root()
    prompt = (
        "Your own diagnostic logic in mlxs/heal/mend.py is regressing "
        f"({reason}). Read the file, read the recipe library at "
        "~/.mlx/heal-recipes.jsonl, read recent mind logs for role='code' "
        "or method='mend:%'. Diagnose what's failing. Improve mend.py — "
        "tighten the failure-signature heuristics, add a recipe class "
        "you've noticed recurring, or refactor a brittle path. Always "
        "<test/> after a mutation; auto-revert will roll back broken "
        "edits."
    )
    return dispatch_train_code(prompt, workspace=repo)


def maybe_run_meta_mend() -> dict | None:
    """If regression detected and cooldown elapsed, run a meta-mend pass."""
    state = _read_meta_state()
    last = float(state.get("last_meta_run_at", 0.0))
    if (time.time() - last) < _META_COOLDOWN_S:
        return None
    regressed, reason = _detect_regression()
    if not regressed:
        return None
    success, summary = trigger_meta_mend(reason)
    state["last_meta_run_at"] = time.time()
    state["last_reason"] = reason
    state["last_success"] = success
    _write_meta_state(state)
    return {"reason": reason, "success": success,
            "summary_tail": summary[-200:]}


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
    ap.add_argument("--debate", action="store_true",
                    help="Run proposer/critic debate before dispatching the fix")
    ap.add_argument("--server", default="http://127.0.0.1:8081",
                    help="Llama server URL (used by --debate)")
    args = ap.parse_args(argv)

    if args.debate:
        # One-shot debate over the most recent failure. Useful for review;
        # does not auto-dispatch.
        tail, sig = recent_failure()
        if not sig:
            print("(no failure to debate)")
            return 0
        result = debate_fix(tail, server=args.server)
        print(json.dumps(result, indent=2))
        return 0 if result.get("approved") else 1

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
