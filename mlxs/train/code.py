"""mlx train code — let Llama edit code.

Where `drive` lets Llama operate the *CLI* (allow-listed mlx train
subcommands), `code` lets Llama operate *files* — read, edit, write,
run tests, revert when something breaks.

Tool surface (Llama emits these tags, one per turn):

  <read>path/to/file.py</read>          show the file (truncated)
  <grep>pattern in path</grep>           ripgrep-style search
  <tree>path</tree>                       directory listing
  <edit path="X">                          exact-string replacement;
    <old>def foo():</old>                  the old text MUST be unique
    <new>def foo(x):</new>                 in the file
  </edit>
  <write path="X">                         create or overwrite
    full file contents
  </write>
  <test/>                                  run `mlx train test`; auto-
                                           reverts the last write/edit
                                           if it broke things
  <bash>cmd</bash>                          off by default; --allow-shell
  <revert/>                                 explicit revert of the last
                                           backed-up file
  <done/>                                   exit the loop

Safety:
  --workspace PATH   every path operation is constrained under PATH;
                      a write to /etc/passwd is rejected up front
  backups            every edit/write snapshots the prior file under
                      <workspace>/.mlx-code-backups/<file>.<ms> ; the
                      ring keeps the last 20
  auto-revert        a <test/> that returns FAIL after a write/edit
                      auto-restores the most recent backup. Pass
                      --no-auto-revert to disable.
  --max-steps        runaway-cap (default 16)

The mind records every coding turn under `role="code"` with method
`code:<verb>`. Reward = +1 on test PASS, -1 on test FAIL, 0 otherwise.
Future Llamas can ask `mlx train mind --best` what kinds of edits tend
to break tests, on what targets.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta,
)


# ─── Tag parsing ──────────────────────────────────────────────────────────

_DONE   = re.compile(r"<\s*(done|stop)\s*/?>", re.I)
_TEST   = re.compile(r"<\s*test\s*/?>", re.I)
_REVERT = re.compile(r"<\s*revert\s*/?>", re.I)
_READ   = re.compile(r"<read>\s*(.*?)\s*</read>", re.DOTALL)
_GREP   = re.compile(r"<grep>\s*(.*?)\s*</grep>", re.DOTALL)
_TREE   = re.compile(r"<tree>\s*(.*?)\s*</tree>", re.DOTALL)
_BASH   = re.compile(r"<bash>\s*(.*?)\s*</bash>", re.DOTALL)
_EDIT   = re.compile(r'<edit\s+path="([^"]+)">(.*?)</edit>', re.DOTALL)
_WRITE  = re.compile(r'<write\s+path="([^"]+)">(.*?)</write>', re.DOTALL)
_OLD    = re.compile(r"<old>(.*?)</old>", re.DOTALL)
_NEW    = re.compile(r"<new>(.*?)</new>", re.DOTALL)


def parse_action(reply: str) -> tuple[str | None, dict | None, bool]:
    """Return (verb, params, done_flag) for the first action tag found."""
    if _DONE.search(reply):
        return None, None, True
    if _TEST.search(reply):
        return "test", {}, False
    if _REVERT.search(reply):
        return "revert", {}, False
    m = _EDIT.search(reply)
    if m:
        path = m.group(1).strip()
        body = m.group(2)
        old_m = _OLD.search(body)
        new_m = _NEW.search(body)
        if old_m and new_m:
            return "edit", {"path": path,
                            "old": old_m.group(1),
                            "new": new_m.group(1)}, False
    m = _WRITE.search(reply)
    if m:
        return "write", {"path": m.group(1).strip(),
                         "content": m.group(2)}, False
    m = _READ.search(reply)
    if m:
        return "read", {"path": m.group(1).strip()}, False
    m = _GREP.search(reply)
    if m:
        return "grep", {"args": m.group(1).strip()}, False
    m = _TREE.search(reply)
    if m:
        return "tree", {"path": m.group(1).strip() or "."}, False
    m = _BASH.search(reply)
    if m:
        return "bash", {"cmd": m.group(1).strip()}, False
    return None, None, False


# ─── Workspace safety ─────────────────────────────────────────────────────

def _is_under(target: Path, workspace: Path) -> bool:
    try:
        target.resolve().relative_to(workspace.resolve())
        return True
    except (ValueError, OSError):
        return False


def _resolve_in_workspace(rel: str, workspace: Path) -> Path | None:
    candidate = (workspace / rel).expanduser()
    if not _is_under(candidate, workspace):
        return None
    return candidate


# ─── Backup ring ──────────────────────────────────────────────────────────

class BackupRing:
    """Records pre-write snapshots so any edit can be reverted.

    Lives at <workspace>/.mlx-code-backups/. Pruned to MAX_SIZE entries.
    """

    MAX_SIZE = 20

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.dir = workspace / ".mlx-code-backups"
        self.history: list[tuple[Path, Path]] = []

    def snapshot(self, path: Path) -> Path | None:
        if not path.exists():
            # Track a "didn't exist" sentinel so revert can delete a created file
            self.history.append((path, Path("/dev/null/SENTINEL_NEW_FILE")))
            self._prune()
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        rel = str(path.resolve().relative_to(self.workspace.resolve())).replace("/", "_")
        bak = self.dir / f"{rel}.{int(time.time() * 1000)}"
        try:
            shutil.copy2(path, bak)
        except OSError:
            return None
        self.history.append((path, bak))
        self._prune()
        return bak

    def revert_last(self) -> str:
        if not self.history:
            return "NOTHING TO REVERT (history empty)"
        path, bak = self.history.pop()
        if str(bak) == "/dev/null/SENTINEL_NEW_FILE":
            try:
                if path.exists():
                    path.unlink()
                return f"DELETED {path} (was created in this session)"
            except OSError as e:
                return f"REVERT FAILED on delete: {e}"
        if not bak.exists():
            return f"REVERT FAILED: backup {bak} missing"
        try:
            shutil.copy2(bak, path)
            return f"RESTORED {path} from {bak.name}"
        except OSError as e:
            return f"REVERT FAILED on copy: {e}"

    def _prune(self) -> None:
        while len(self.history) > self.MAX_SIZE:
            _, old_bak = self.history.pop(0)
            if str(old_bak) != "/dev/null/SENTINEL_NEW_FILE" and old_bak.exists():
                try:
                    old_bak.unlink()
                except OSError:
                    pass


# ─── Action executors ─────────────────────────────────────────────────────

_MAX_OUTPUT = 4000     # bytes returned to Llama per action


def _truncate(text: str, n: int = _MAX_OUTPUT) -> str:
    if len(text) <= n:
        return text
    return text[:n] + f"\n…(truncated; {len(text)} bytes total)"


def execute_action(verb: str, params: dict, *,
                   workspace: Path, allow_shell: bool,
                   backups: BackupRing) -> tuple[str, bool]:
    """Run one action. Returns (result_text, mutated_a_file)."""
    if verb == "read":
        path = _resolve_in_workspace(params["path"], workspace)
        if path is None:
            return f"REJECTED: path outside workspace ({params['path']})", False
        if not path.exists():
            return f"NOT FOUND: {params['path']}", False
        if path.is_dir():
            return f"IS A DIRECTORY: {params['path']}  (use <tree>)", False
        try:
            text = path.read_text(errors="replace")
        except OSError as e:
            return f"READ ERROR: {e}", False
        return _truncate(text), False

    if verb == "edit":
        path = _resolve_in_workspace(params["path"], workspace)
        if path is None:
            return f"REJECTED: path outside workspace ({params['path']})", False
        if not path.exists():
            return f"NOT FOUND: {params['path']}", False
        try:
            text = path.read_text()
        except OSError as e:
            return f"READ ERROR: {e}", False
        old = params["old"]
        new = params["new"]
        n = text.count(old)
        if n == 0:
            return (f"OLD STRING NOT FOUND in {params['path']}. "
                    "Edit failed; nothing changed."), False
        if n > 1:
            return (f"OLD STRING NOT UNIQUE in {params['path']} ({n} matches). "
                    "Refine `<old>` to a longer, unique snippet."), False
        backups.snapshot(path)
        try:
            path.write_text(text.replace(old, new))
        except OSError as e:
            return f"WRITE ERROR: {e}", False
        return f"EDITED {params['path']}  ({len(new)} chars in <new>)", True

    if verb == "write":
        path = _resolve_in_workspace(params["path"], workspace)
        if path is None:
            return f"REJECTED: path outside workspace ({params['path']})", False
        path.parent.mkdir(parents=True, exist_ok=True)
        backups.snapshot(path)
        try:
            path.write_text(params["content"])
        except OSError as e:
            return f"WRITE ERROR: {e}", False
        return f"WROTE {params['path']}  ({len(params['content'])} chars)", True

    if verb == "test":
        cmd = [sys.executable, "-m", "mlxs", "train", "test"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=180, cwd=str(workspace))
        except subprocess.TimeoutExpired:
            return "TIMEOUT after 180s — tests took too long", False
        out = (r.stdout or "") + (r.stderr or "")
        # Pull the last few lines (the unittest summary)
        tail = "\n".join(out.splitlines()[-8:])
        verdict = "PASS" if r.returncode == 0 else "FAIL"
        return f"{verdict}\n{tail}", False

    if verb == "revert":
        msg = backups.revert_last()
        return msg, False

    if verb == "grep":
        # Format: "<pattern> <path?>"
        parts = params["args"].split(maxsplit=1)
        pattern = parts[0] if parts else ""
        rel = parts[1] if len(parts) > 1 else "."
        target = _resolve_in_workspace(rel, workspace)
        if target is None:
            return f"REJECTED: path outside workspace ({rel})", False
        rg = shutil.which("rg") or shutil.which("grep")
        if rg and "rg" in rg:
            cmd = [rg, "-n", "--no-heading", pattern, str(target)]
        else:
            cmd = ["grep", "-rn", pattern, str(target)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            out = r.stdout or "(no matches)"
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            return f"GREP ERROR: {e}", False
        return _truncate(out), False

    if verb == "tree":
        target = _resolve_in_workspace(params["path"], workspace)
        if target is None:
            return f"REJECTED: path outside workspace ({params['path']})", False
        if not target.exists():
            return f"NOT FOUND: {params['path']}", False
        lines: list[str] = []
        prefix_dots: list[Path] = [target]
        for entry in sorted(target.rglob("*")):
            if entry.name.startswith(".") or "__pycache__" in entry.parts:
                continue
            try:
                rel = entry.relative_to(target)
            except ValueError:
                continue
            depth = len(rel.parts) - 1
            if depth > 4:  # cap recursion display
                continue
            kind = "/" if entry.is_dir() else ""
            lines.append("  " * depth + entry.name + kind)
            if len(lines) > 200:
                lines.append("…(truncated)")
                break
        return "\n".join(lines), False

    if verb == "bash":
        if not allow_shell:
            return ("REJECTED: shell off. Pass --allow-shell to enable. "
                    "Safer alternatives: <test/>, <grep>, <tree>."), False
        try:
            r = subprocess.run(["bash", "-lc", params["cmd"]],
                                capture_output=True, text=True,
                                timeout=30, cwd=str(workspace))
        except subprocess.TimeoutExpired:
            return "TIMEOUT after 30s", False
        out = (r.stdout or "") + (("\n[stderr]\n" + r.stderr) if r.stderr else "")
        return _truncate(out) or "(no output)", False

    return f"UNKNOWN VERB: {verb!r}", False


# ─── Llama chat (reuses drive's primitive) ────────────────────────────────

def _chat(server: str, system: str, history: list[dict], *,
          model: str = "default", temperature: float = 0.2,
          max_tokens: int = 768) -> str:
    from .drive import _llama_chat
    return _llama_chat(server, system, history, model=model,
                       temperature=temperature, max_tokens=max_tokens)


# ─── System prompt ────────────────────────────────────────────────────────

_SYSTEM = """\
You are operating a code-editing engine at workspace:
  {workspace}

You have these tags. Emit ONE per turn, then stop:

  <read>path/to/file.py</read>           — show the file
  <grep>pattern path</grep>              — search
  <tree>path</tree>                       — directory listing
  <edit path="X">
    <old>EXACT EXISTING TEXT</old>
    <new>REPLACEMENT TEXT</new>
  </edit>
  <write path="X">
    full file contents
  </write>
  <test/>                                 — run `mlx train test`
  <revert/>                               — undo last write/edit
  <bash>cmd</bash>                         — {bash_state}
  <done/>                                  — finish

Rules:
  • All paths must be relative; they get resolved under the workspace
    above. Anything escaping the workspace will be rejected.
  • <edit> requires <old> to appear EXACTLY ONCE in the file. If the
    runtime returns "OLD STRING NOT UNIQUE", quote a longer surrounding
    snippet.
  • After every edit/write, you SHOULD <test/>. A failing test will
    auto-revert the most recent change (unless --no-auto-revert).
  • Be specific. Before editing a file you've never seen, <read> it.
  • When the goal is reached, emit <done/>.

You will see the runtime's response to each action as the next "user"
message. Reason briefly between actions. Don't dump prose without
emitting an action.
"""


# ─── CLI ──────────────────────────────────────────────────────────────────

def _cmd_train_code(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train code", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--prompt", default=None,
                    help="The coding goal (required unless --interactive)")
    ap.add_argument("--workspace", default=None,
                    help="Path Llama is allowed to operate on (default: cwd)")
    ap.add_argument("--server", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="default")
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--max-llama-tokens", type=int, default=768)
    ap.add_argument("--allow-shell", action="store_true",
                    help="Permit Llama to run arbitrary shell via <bash>")
    ap.add_argument("--no-auto-revert", action="store_true",
                    help="If <test/> fails after a write, DON'T auto-revert")
    ap.add_argument("--can-reach", action="store_true",
                    help="Pre-flight only — verify the server, don't run")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    if args.can_reach:
        from .drive import can_reach
        ok, reason = can_reach(args.server)
        marker = _green("✓") if ok else _red("✗")
        print(f"  {marker} {args.server}  {_dim(reason)}")
        return 0 if ok else 1

    if not args.prompt:
        print(_red("--prompt is required (the coding goal)"), file=sys.stderr)
        _print_help()
        return 1

    workspace = Path(args.workspace).expanduser().resolve() if args.workspace \
                else Path.cwd()
    if not workspace.exists() or not workspace.is_dir():
        print(_red(f"workspace must exist and be a directory: {workspace}"),
              file=sys.stderr)
        return 1

    # Pre-flight
    from .drive import can_reach
    ok, reason = can_reach(args.server)
    if not ok:
        print(_red(f"server unreachable: {reason}"), file=sys.stderr)
        print(_dim(f"  start one: mlx serve llama-tiny &"), file=sys.stderr)
        return 1

    backups = BackupRing(workspace)
    session_id = uuid.uuid4().hex[:8]

    from . import mind as M
    M.observe.session_start(
        session_id=session_id, role="code",
        target=str(workspace), target_kind="path",
        model_alias=args.model, model_repo=args.server,
        methods=["read", "grep", "tree", "edit", "write", "test", "revert", "bash"],
    )

    bash_state = ("ALLOWED (use sparingly)" if args.allow_shell
                  else "DISABLED (--allow-shell to enable)")
    system = _SYSTEM.format(workspace=workspace, bash_state=bash_state)
    history: list[dict] = [{"role": "user", "content": args.prompt}]

    print(_bold(_cyan("[code]")) +
          _dim(f"  workspace={workspace}  server={args.server}  steps≤{args.max_steps}"))
    print(_dim(f"  goal: {args.prompt}"))
    print(_dim(f"  shell: {'ON' if args.allow_shell else 'off'}  "
              f"auto-revert: {'off' if args.no_auto_revert else 'ON'}  "
              f"session: {session_id}"))
    print()

    last_was_mutation = False
    n_executed = 0
    n_done_naturally = False

    for step in range(1, args.max_steps + 1):
        try:
            reply = _chat(args.server, system, history,
                          model=args.model, temperature=args.temp,
                          max_tokens=args.max_llama_tokens)
        except urllib.error.URLError as e:
            print(_red(f"  llama call failed: {e}"), file=sys.stderr)
            break
        except Exception as e:
            print(_red(f"  chat failed: {type(e).__name__}: {e}"), file=sys.stderr)
            break

        print(_bold(_magenta(f"\n── llama [step {step}] ──")))
        print(reply)
        history.append({"role": "assistant", "content": reply})

        verb, params, done = parse_action(reply)
        if done:
            print(_green("\n[code]  llama emitted <done/>"))
            n_done_naturally = True
            break
        if verb is None:
            history.append({"role": "user",
                            "content": "no action tag found. Emit one of "
                                        "<read/grep/tree/edit/write/test/revert/done>."})
            continue

        result, mutated = execute_action(
            verb, params or {},
            workspace=workspace, allow_shell=args.allow_shell, backups=backups,
        )
        n_executed += 1

        # Auto-revert?
        auto_reverted = False
        reward: float = 0.0
        if verb == "test":
            if "PASS" in result:
                reward = 1.0
            elif "FAIL" in result or "TIMEOUT" in result:
                reward = -1.0
                if last_was_mutation and not args.no_auto_revert:
                    rev_msg = backups.revert_last()
                    result += f"\n[AUTO-REVERTED] {rev_msg}"
                    auto_reverted = True

        last_was_mutation = mutated  # only edit/write set this true

        # Record
        M.observe.turn(
            session_id=session_id, turn_idx=step, target=str(workspace),
            method=f"code:{verb}",
            hp={"path": (params or {}).get("path"), "auto_reverted": auto_reverted},
            total_delta=0.0, metacog_n=0, shift=None, reward=reward,
            action="kept", skipped_reason=None,
        )

        col = _green if "PASS" in result or verb == "read" else (
              _red if reward < 0 else _yellow)
        print(_dim(f"  ▶ {verb}: ") + col(result.splitlines()[0] if result else ""))
        history.append({
            "role": "user",
            "content": f"Output of <{verb}>:\n\n{_truncate(result, 3000)}\n\nWhat's next?",
        })

    M.observe.session_end(
        session_id=session_id, n_turns=n_executed,
        n_kept=n_executed, n_undone=0, n_skipped=0, last_shift=None,
    )

    print()
    print(_bold(_yellow("══ code summary ══")))
    print(f"  steps executed:  {n_executed}")
    print(f"  natural done:    {'yes' if n_done_naturally else 'no (max-steps hit)'}")
    print(f"  workspace:       {workspace}")
    print(_dim(f"  session:         {session_id}  (in mind under role='code')"))
    return 0


def _print_help() -> None:
    print(_bold("mlx train code") + " — Llama edits code")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train code --prompt 'add a method called noop_v2 that does nothing'")
    print("  mlx train code --prompt '...' --workspace ~/some/repo")
    print("  mlx train code --prompt '...' --allow-shell --max-steps 24")
    print("  mlx train code --can-reach        pre-flight the server, exit")
    print()
    print(_bold(_yellow("Tools Llama gets")))
    print("  <read path/>      <grep pattern path/>     <tree path/>")
    print("  <edit path>...<old/><new/></edit>           <write path>...</write>")
    print("  <test/>           <revert/>                  <bash> (off by default)")
    print("  <done/>")
    print()
    print(_bold(_yellow("Safety")))
    print("  • paths constrained under --workspace (default: cwd)")
    print("  • every edit/write snapshots to <ws>/.mlx-code-backups/ (ring of 20)")
    print("  • <test/> auto-reverts the last write/edit if it FAILs")
    print("  • <bash> is OFF by default; --allow-shell to enable")
    print()
    print(_dim("  every step recorded as a 'code' role session in the mind."))
    print(_dim("  reward: +1 on test PASS, -1 on test FAIL, 0 otherwise."))
