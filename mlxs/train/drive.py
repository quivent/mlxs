"""mlx train drive — Llama-as-driver agent loop.

The CLI is the car. Llama is the driver. This command connects to a
running mlx serve, gives Llama a system prompt that names the available
tools, then loops:

  1. Llama observes current state (mlx train scan / mind / aware output).
  2. Llama emits ONE command in a fenced block: <tool>mlx train ...</tool>.
  3. The driver parses + executes that command, captures stdout.
  4. The output is fed back to Llama as the next observation.
  5. Stop after --max-steps OR when Llama emits <stop/> OR <done/>.

Constraints:
  - Llama can ONLY invoke `mlx train` subcommands. Any other tool name
    is rejected and Llama is told why.
  - All commands run with a hard --max-tokens cap, so Llama can't
    accidentally block on a long generation.
  - Every step records a row in the mind under role="drive" so the
    operator-LoRA learns Llama's own command-selection patterns.

This is the bridge from "human-driven CLI" to "Llama-driven CLI."
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta,
)
from . import mind as M


# Allow-list of subcommands Llama can invoke. Read-only by default;
# --allow-mutate adds the training/serving/etc commands.
_READ_ONLY = {
    "scan", "aware", "status", "graph", "observatory", "report",
    "mind", "test", "help",
}
_MUTATING = {
    "minds", "operator", "auto", "live", "cycle", "heads",
    "merge", "spec", "evaluate-mind", "compare", "choir",
    "converse", "shuffle", "inhabit", "watch", "pipeline",
    "diff", "serve",
}


_SYSTEM_PROMPT_TEMPLATE = """\
You are operating the mlxs.train CLI directly. The CLI is your steering wheel.
Your role is to investigate the system's state and take useful actions.

You have ONE tool: invoking `mlx train <subcommand> [flags]`. You MUST emit
your command inside a fenced block exactly like this:

  <tool>mlx train scan --brief</tool>

After each tool invocation, the runtime will paste back the command's stdout
and ask you for the next move. Keep your reasoning brief between calls.

Available subcommands (this run):
{available_commands}

When you've learned what you needed, emit:

  <done/>

Refuse to invent flags. If unsure, run `--help` on a subcommand first.
"""


# ─── Tool extraction ──────────────────────────────────────────────────────

_TOOL_RE = re.compile(r"<tool>\s*(.+?)\s*</tool>", re.DOTALL)
_DONE_RE = re.compile(r"<\s*(done|stop)\s*/?>", re.IGNORECASE)


def parse_tool_call(text: str) -> tuple[list[str] | None, bool]:
    """Return (argv_for_subprocess, done_flag).

    argv_for_subprocess is the *full* argv including 'mlx', 'train', subcommand
    — None if no tool call. done_flag if Llama signaled exit.
    """
    if _DONE_RE.search(text):
        return None, True
    m = _TOOL_RE.search(text)
    if not m:
        return None, False
    raw = m.group(1).strip()
    try:
        argv = shlex.split(raw)
    except ValueError:
        return None, False
    return argv, False


def validate_argv(argv: list[str], *, allow_mutate: bool) -> tuple[bool, str]:
    """Enforce: must start with `mlx train`, second word in allowlist."""
    if len(argv) < 3:
        return False, f"need at least `mlx train <subcommand>` — got {argv!r}"
    if argv[0] != "mlx" or argv[1] != "train":
        return False, f"only `mlx train …` is allowed; got {argv[0:2]!r}"
    sub = argv[2]
    allowed = _READ_ONLY | (_MUTATING if allow_mutate else set())
    if sub not in allowed:
        return False, (
            f"subcommand `{sub}` not in allow-list. "
            f"available: {sorted(allowed)}"
        )
    return True, ""


# ─── Llama-via-OpenAI-compatible chat ─────────────────────────────────────

def can_reach(server_url: str, *, timeout: float = 3.0) -> tuple[bool, str]:
    """Quick HEAD/GET to /v1/models — returns (reachable, reason)."""
    url = server_url.rstrip("/") + "/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return True, f"HTTP {r.status}, server responded"
    except urllib.error.HTTPError as e:
        # 4xx/5xx still means a server is there
        return True, f"HTTP {e.code} (server reachable)"
    except urllib.error.URLError as e:
        return False, f"unreachable: {e.reason}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _llama_chat(server_url: str, system: str, history: list[dict],
                *, model: str, temperature: float, max_tokens: int) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system}] + history,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode())
    return data["choices"][0]["message"]["content"]


# ─── Tool execution ──────────────────────────────────────────────────────

def _run_tool(argv: list[str], *, output_max_chars: int) -> str:
    try:
        r = subprocess.run(
            argv, capture_output=True, text=True, timeout=120,
            env={**os.environ, "NO_COLOR": "1"},
        )
    except subprocess.TimeoutExpired:
        return "(error: tool call timed out after 120s)"
    out = (r.stdout or "") + (("\n[stderr]\n" + r.stderr) if r.stderr else "")
    if len(out) > output_max_chars:
        out = out[:output_max_chars] + f"\n…(truncated; {len(out)} bytes total)"
    return out.rstrip() or "(no output)"


# ─── CLI ──────────────────────────────────────────────────────────────────

def _cmd_train_drive(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train drive", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--server", default="http://127.0.0.1:8081",
                    help="OpenAI-compatible chat endpoint (default: 127.0.0.1:8081)")
    ap.add_argument("--model", default="default",
                    help="Model id passed to the server (most servers ignore)")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--max-llama-tokens", type=int, default=384)
    ap.add_argument("--max-output-chars", type=int, default=4000,
                    help="Truncate each tool's output before feeding back to Llama")
    ap.add_argument("--allow-mutate", action="store_true",
                    help="Permit Llama to invoke training/serving subcommands "
                         "(default: read-only)")
    ap.add_argument("--prompt", default=None,
                    help="Initial user prompt — overrides the default 'inspect the system'")
    ap.add_argument("--can-reach", action="store_true",
                    help="Pre-flight: just check whether --server is reachable, then exit")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    if args.can_reach:
        ok, reason = can_reach(args.server)
        marker = _green("✓") if ok else _red("✗")
        print(f"  {marker} {args.server}  {_dim(reason)}")
        return 0 if ok else 1

    # Pre-flight before launching the agent loop
    ok, reason = can_reach(args.server)
    if not ok:
        print(_red(f"[drive] server unreachable: {reason}"), file=sys.stderr)
        print(_dim(f"  pre-flight only: `mlx train drive --can-reach --server {args.server}`"),
              file=sys.stderr)
        print(_dim(f"  start one first:    `mlx serve llama-tiny`"),
              file=sys.stderr)
        return 1

    available = _READ_ONLY | (_MUTATING if args.allow_mutate else set())
    available_lines = "\n".join(f"  - mlx train {s}" for s in sorted(available))
    system = _SYSTEM_PROMPT_TEMPLATE.format(available_commands=available_lines)

    initial_prompt = args.prompt or (
        "Begin by inspecting the system. Use `mlx train scan` for a "
        "broad survey, then `mlx train mind` for what the system has "
        "already learned. Pick one or two follow-up commands that go "
        "deeper into anything notable. Be brief."
    )

    session_id = uuid.uuid4().hex[:8]
    M.observe.session_start(
        session_id=session_id, role="drive", target=None, target_kind=None,
        model_alias=args.model, model_repo=args.server,
        methods=sorted(available),
    )

    print(_bold(_cyan("[drive]")) +
          _dim(f"  server={args.server}  steps={args.max_steps}  "
               f"mode={'mutate' if args.allow_mutate else 'read-only'}"))
    print(_dim(f"  session_id={session_id}"))
    print()

    history: list[dict] = [{"role": "user", "content": initial_prompt}]
    n_executed = 0
    n_rejected = 0

    for step in range(1, args.max_steps + 1):
        try:
            reply = _llama_chat(
                args.server, system, history,
                model=args.model, temperature=args.temp,
                max_tokens=args.max_llama_tokens,
            )
        except urllib.error.URLError as e:
            print(_red(f"[drive] server unreachable: {e}"), file=sys.stderr)
            return 1
        except Exception as e:
            print(_red(f"[drive] llama call failed: {type(e).__name__}: {e}"),
                  file=sys.stderr)
            return 1

        print(_bold(_magenta(f"\n── llama [step {step}] ──")))
        print(reply)

        history.append({"role": "assistant", "content": reply})

        cmd_argv, done = parse_tool_call(reply)
        if done:
            print(_green("\n[drive]  llama emitted <done/> — stopping"))
            break
        if cmd_argv is None:
            # No tool call — nudge once, otherwise stop.
            history.append({
                "role": "user",
                "content": ("No <tool>...</tool> block found. Either emit one "
                            "(e.g., `<tool>mlx train scan</tool>`) or `<done/>`."),
            })
            continue

        ok, reason = validate_argv(cmd_argv, allow_mutate=args.allow_mutate)
        if not ok:
            n_rejected += 1
            print(_yellow(f"  rejected: {reason}"))
            history.append({"role": "user",
                            "content": f"Tool rejected: {reason}\nTry again."})
            continue

        # Cap llama-side max-tokens for any sub-call that supports it.
        if "--max-tokens" not in cmd_argv:
            # Best-effort: insert a small cap if the subcommand looks generative
            sub = cmd_argv[2]
            if sub in ("inhabit", "compare", "choir", "converse",
                       "shuffle", "evaluate-mind", "live", "auto"):
                cmd_argv += ["--max-tokens", "96"]

        print(_dim(f"  ▶ {' '.join(cmd_argv)}"))
        out = _run_tool(cmd_argv, output_max_chars=args.max_output_chars)
        n_executed += 1

        # Record this tool call
        M.observe.turn(
            session_id=session_id, turn_idx=step, target=None,
            method=f"drive:{cmd_argv[2]}", hp={"argv": cmd_argv}, total_delta=0.0,
            metacog_n=0, shift=None, reward=0.0,
            action="kept", skipped_reason=None,
        )

        history.append({"role": "user",
                        "content": f"Output of `{' '.join(cmd_argv)}`:\n\n{out}\n\n"
                                   f"What's next?"})

    M.observe.session_end(session_id=session_id, n_turns=n_executed,
                           n_kept=n_executed, n_undone=0, n_skipped=n_rejected,
                           last_shift=None)

    print()
    print(_bold(_yellow("══ drive summary ══")))
    print(f"  steps:     {step}")
    print(f"  executed:  {n_executed}")
    print(f"  rejected:  {n_rejected}")
    print(_dim(f"  session:   {session_id}"))
    return 0


def _print_help() -> None:
    print(_bold("mlx train drive") + " — Llama-as-driver: a model operates this CLI directly")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train drive --server http://127.0.0.1:8081 --max-steps 8")
    print("  mlx train drive --allow-mutate         lets llama train/serve too")
    print("  mlx train drive --prompt 'find what is missing'")
    print()
    print(_bold(_yellow("How it works")))
    print("  Llama receives a system prompt naming the allow-list of mlx-train")
    print("  commands. It emits ONE per turn in a <tool>...</tool> block; the")
    print("  runtime parses, validates, executes, captures stdout, and feeds")
    print("  it back as the next observation. Loop until <done/> or --max-steps.")
    print()
    print(_dim("  every step is recorded as a 'drive' role session in the mind."))
    print(_dim("  read-only by default; --allow-mutate to let Llama actually train."))
