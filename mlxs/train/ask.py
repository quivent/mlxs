"""mlx train ask — one ask surface that fans out to the right query.

mlxs is queryable across many surfaces — the mind (SQLite), the runtime
(awareness), the file system (scan --folder), the corpus (mind --search),
the catalog (mind --catalog), the registry (minds discovery). Each of
those is a structured answer to a different *kind* of question.

`mlx train ask "..."` parses the question, routes it to the right
backend, and returns the answer. Three resolution paths:

  1. STATE QUERY  (rule classifier matches)   → routed to a structured
                                                 mlx subcommand. Read-only.
                                                 Deterministic. Fast.
  2. MODEL QUERY  (--ask-model, or fallthrough)→ if a mlx serve is
                                                 reachable, send the
                                                 question to it. Otherwise
                                                 OPTIONALLY auto-spawn
                                                 one (--spawn).
  3. AGENT       (--llm + running serve)        → drive-style: Llama
                                                 picks the next mlx
                                                 train subcommand.

The model-query path is the one that matters most: when the answer
needs reasoning — "what is consciousness" or "explain this hp choice" —
mlxs spins up a model to answer you. No external assumptions.

Examples that route deterministically:

  mlx train ask "best method for hofstadter"
  mlx train ask "what's running"
  mlx train ask "how much disk free"
  mlx train ask "what models do I have"
  mlx train ask "patterns about wave"
  mlx train ask "what was learned"
  mlx train ask "what's broken"
  mlx train ask "history of einstein"
  mlx train ask "hardware"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta,
)


# ─── Intent patterns ──────────────────────────────────────────────────────
# Each entry: (regex, description, route_fn)
# route_fn returns a list of argv (the underlying mlx subcommand).

def _route_best(q: str, m: re.Match) -> list[str]:
    target = m.group("target").strip()
    return ["train", "mind", "--best", target]


def _route_running(q: str, m: re.Match) -> list[str]:
    return ["train", "aware"]


def _route_memory(q: str, m: re.Match) -> list[str]:
    return ["train", "aware", "--hardware"]


def _route_disk(q: str, m: re.Match) -> list[str]:
    return ["train", "scan"]


def _route_models(q: str, m: re.Match) -> list[str]:
    return ["train", "mind", "--catalog"]


def _route_patterns(q: str, m: re.Match) -> list[str]:
    needle = (m.group("needle") or "").strip()
    if needle:
        return ["train", "mind", "--search", needle]
    return ["train", "mind", "--patterns"]


def _route_learned(q: str, m: re.Match) -> list[str]:
    return ["train", "mind", "--patterns"]


def _route_broken(q: str, m: re.Match) -> list[str]:
    return ["train", "scan"]


def _route_history(q: str, m: re.Match) -> list[str]:
    target = (m.group("target") or "").strip()
    if target:
        return ["train", "mind", "--history", target]
    return ["train", "mind", "--history"]


def _route_hardware(q: str, m: re.Match) -> list[str]:
    return ["train", "aware", "--hardware"]


def _route_processes(q: str, m: re.Match) -> list[str]:
    return ["train", "aware", "--processes"]


def _route_ports(q: str, m: re.Match) -> list[str]:
    return ["train", "aware", "--ports"]


def _route_what_is(q: str, m: re.Match) -> list[str]:
    return ["train", "scan"]


def _route_show_tree(q: str, m: re.Match) -> list[str]:
    return ["train", "tree", "--all"]


def _route_search(q: str, m: re.Match) -> list[str]:
    needle = m.group("needle").strip()
    return ["train", "mind", "--search", needle]


def _route_status(q: str, m: re.Match) -> list[str]:
    return ["train", "status"]


# Order matters — earlier patterns match first.
_INTENTS: list[tuple[re.Pattern, str, Callable]] = [
    (re.compile(r"\bbest\s+method\s+(?:for\s+)?(?P<target>\S+)", re.I),
     "best method for a target",         _route_best),
    (re.compile(r"\bsearch\s+(?:for\s+)?(?P<needle>.+?)\??$", re.I),
     "full-text search across patterns + reflections",   _route_search),
    (re.compile(r"\bpatterns?\b\s*(?:about|on|for|mentioning)?\s*(?P<needle>.*?)\??$", re.I),
     "patterns (optionally filtered)",   _route_patterns),
    (re.compile(r"\b(?:history|sessions?)\b\s*(?:of\s+|for\s+)?(?P<target>\S+)?\s*\??$", re.I),
     "session history",                  _route_history),
    (re.compile(r"\b(?:what(?:'s|s|\s+is|\s+are)?|who'?s?)\s+(?:running|active|live|alive|happening|going\s+on)\b", re.I),
     "what's running right now",         _route_running),
    (re.compile(r"\bhardware|chip|cpu|gpu|metal|cores?", re.I),
     "hardware breakdown",               _route_hardware),
    (re.compile(r"\b(memory|ram|mem)\b", re.I),
     "memory state",                     _route_memory),
    (re.compile(r"\b(disk|storage|space|free)\b", re.I),
     "disk + storage",                   _route_disk),
    (re.compile(r"\b(processes?|procs?|ps)\b", re.I),
     "running mlx processes",            _route_processes),
    (re.compile(r"\b(ports?|listening|listen|sockets?)\b", re.I),
     "TCP LISTEN ports",                 _route_ports),
    (re.compile(r"\b(models?|catalog|known\s+models?)\b", re.I),
     "model catalog",                    _route_models),
    (re.compile(r"\b(broken|anomal|wrong|warn|alert|notice)\b", re.I),
     "anomalies (worth noticing section of scan)", _route_broken),
    (re.compile(r"\bwhat\s+(was|did\s+i)\s+learn", re.I),
     "what was learned (patterns)",      _route_learned),
    (re.compile(r"\b(tree|structure|layout)\b", re.I),
     "the suite as a tree",              _route_show_tree),
    (re.compile(r"\b(status|pending|todo|next)\b", re.I),
     "what's trained vs pending",        _route_status),
    (re.compile(r"\bwhat'?s?\s+(here|there|happening|going\s+on)\b", re.I),
     "broad survey",                     _route_what_is),
]


def classify(question: str) -> tuple[list[str] | None, str | None]:
    """Return (argv, description) for the matched intent, or (None, None)."""
    q = question.strip()
    for pat, desc, fn in _INTENTS:
        m = pat.search(q)
        if m:
            return fn(q, m), desc
    return None, None


# ─── Server discovery + auto-spawn ────────────────────────────────────────

_DEFAULT_PROBE_PORTS = (8080, 8081, 8083, 8085, 8086, 8087, 8088, 8090)


def _server_reachable(url: str, timeout: float = 2.0,
                      *, require_openai_shape: bool = True) -> bool:
    """Probe /v1/models. Returns True only if the response looks like an
    OpenAI-style chat endpoint (HTTP 200 with valid JSON body containing a
    'data' or 'object' field). Any HTTP server with the right URL space
    will match — otherwise we'd grab generic 404 pages and call them
    'a serve'.

    Pass `require_openai_shape=False` for the loose check (any HTTP).
    """
    full = url.rstrip("/") + "/v1/models"
    try:
        with urllib.request.urlopen(full, timeout=timeout) as r:
            if not require_openai_shape:
                return True
            body = r.read().decode("utf-8", errors="replace")[:8192]
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                return False
            return isinstance(payload, dict) and (
                "data" in payload or "object" in payload
            )
    except urllib.error.HTTPError:
        return False
    except Exception:
        return False


def discover_serve_url() -> str | None:
    """Find any running mlx serve on common ports. Returns the url or None."""
    for port in _DEFAULT_PROBE_PORTS:
        url = f"http://127.0.0.1:{port}"
        if _server_reachable(url):
            return url
    return None


def spawn_serve(model_alias: str, *, port: int, wait_secs: float = 90.0) -> tuple[str | None, subprocess.Popen | None]:
    """Spawn `mlx serve <alias> --port <port>` in the background, wait until reachable.

    Returns (url, process) on success, (None, None) on failure or timeout.
    Caller is responsible for terminating the process if `--ephemeral`.
    """
    mlx_bin = shutil.which("mlx")
    if mlx_bin:
        cmd = [mlx_bin, "serve", model_alias, "--port", str(port)]
    else:
        cmd = [sys.executable, "-m", "mlxs", "serve", model_alias, "--port", str(port)]

    # Spawn in its own process group so we can kill it cleanly.
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception:
        return None, None

    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + wait_secs
    while time.time() < deadline:
        if proc.poll() is not None:
            return None, None  # serve died on launch
        if _server_reachable(url, timeout=1.0):
            return url, proc
        time.sleep(0.5)
    # Timed out — kill and return failure.
    try:
        proc.terminate()
    except Exception:
        pass
    return None, None


def _model_chat(url: str, question: str, *, max_tokens: int = 256,
                temperature: float = 0.4, model: str = "default") -> str:
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system",
             "content": "You answer the user's question concisely and concretely."},
            {"role": "user", "content": question},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode())
    return data["choices"][0]["message"]["content"]


# ─── LLM fallback (one drive step) ────────────────────────────────────────

def _llm_route(question: str, server: str) -> tuple[list[str] | None, str]:
    """Send the question + tool list to a running mlx serve. One drive step.

    The model responds with <tool>mlx train ...</tool>; we parse and return.
    """
    from .drive import (
        _llama_chat, parse_tool_call, validate_argv,
        _SYSTEM_PROMPT_TEMPLATE, _READ_ONLY,
    )
    available_lines = "\n".join(f"  - mlx train {s}" for s in sorted(_READ_ONLY))
    system = _SYSTEM_PROMPT_TEMPLATE.format(available_commands=available_lines)
    try:
        reply = _llama_chat(
            server, system,
            [{"role": "user", "content": question
              + "\n\nReturn ONLY one <tool>...</tool> block."}],
            model="default", temperature=0.0, max_tokens=128,
        )
    except Exception as e:
        return None, f"llm route failed: {e}"
    cmd_argv, _done = parse_tool_call(reply)
    if cmd_argv is None:
        return None, f"llm did not emit a tool block: {reply[:160]}"
    ok, reason = validate_argv(cmd_argv, allow_mutate=False)
    if not ok:
        return None, f"llm proposed invalid call: {reason}"
    # Strip the leading "mlx train" — caller adds it back through subprocess
    return cmd_argv[2:] if cmd_argv[:2] == ["mlx", "train"] else cmd_argv, "llm-routed"


# ─── CLI ──────────────────────────────────────────────────────────────────

def _cmd_train_ask(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train ask", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("question", nargs="*", help="the question (free-form)")
    ap.add_argument("--ask-model", action="store_true",
                    help="Skip the rule classifier; send the question to a model")
    ap.add_argument("--spawn", action="store_true",
                    help="If no serve is reachable, spawn one to answer this question")
    ap.add_argument("--ephemeral", action="store_true",
                    help="With --spawn: terminate the serve after answering")
    ap.add_argument("--model", default="llama-tiny",
                    help="With --spawn: which model to spin up (default: llama-tiny)")
    ap.add_argument("--port", type=int, default=8088,
                    help="With --spawn: port for the spawned serve (default: 8088)")
    ap.add_argument("--llm", action="store_true",
                    help="Agent mode: pass the question + tool list to Llama "
                         "(picks an mlx train subcommand to run)")
    ap.add_argument("--server", default=None,
                    help="Override server URL (otherwise auto-discover or --spawn)")
    ap.add_argument("--show-cmd", action="store_true",
                    help="Print the routed command but don't execute it")
    args = ap.parse_args(argv)
    if args.help or not args.question:
        _print_help()
        return 0 if args.help else 1

    q = " ".join(args.question)

    # ── Path 2: --ask-model — go straight to a model ──────────────────
    if args.ask_model:
        return _ask_a_model(q, server_override=args.server,
                            spawn=args.spawn, ephemeral=args.ephemeral,
                            spawn_model=args.model, spawn_port=args.port)

    # ── Path 1: rule classifier ───────────────────────────────────────
    routed, desc = classify(q)
    used_llm = False

    if routed is None and args.llm:
        srv = args.server or discover_serve_url()
        if not srv and args.spawn:
            srv, _proc = spawn_serve(args.model, port=args.port)
        if not srv:
            print(_red("  llm fallback: no serve reachable; pass --spawn to spin one up"),
                  file=sys.stderr)
            return 1
        prefix, why = _llm_route(q, srv)
        if prefix:
            routed = ["train", *prefix]
            desc = why
            used_llm = True
        else:
            print(_red(f"  rule miss + llm miss: {why}"), file=sys.stderr)
            return 1

    # ── Path 2 fallthrough: rule miss → ask the model ──────────────────
    if routed is None:
        print(_dim(f"  no rule matched {q!r} — asking a model..."), file=sys.stderr)
        return _ask_a_model(q, server_override=args.server,
                            spawn=args.spawn, ephemeral=args.ephemeral,
                            spawn_model=args.model, spawn_port=args.port)

    print(_dim(f"  ↪ {desc} ({'llm' if used_llm else 'rule'})"))
    cmd = ["mlx", *routed]
    print(_dim(f"  ▶ {' '.join(cmd)}"))
    if args.show_cmd:
        return 0
    try:
        r = subprocess.run(cmd, timeout=120)
        return r.returncode
    except subprocess.TimeoutExpired:
        print(_red("  command timed out"), file=sys.stderr)
        return 1
    except FileNotFoundError:
        cmd = [sys.executable, "-m", "mlxs", *routed]
        print(_dim(f"  ▶ {' '.join(cmd)}"))
        r = subprocess.run(cmd, timeout=120)
        return r.returncode


def _ask_a_model(question: str, *, server_override: str | None,
                  spawn: bool, ephemeral: bool,
                  spawn_model: str, spawn_port: int) -> int:
    """Find or spawn a serve, send the question, print the answer."""
    spawned_proc: subprocess.Popen | None = None
    url = server_override or discover_serve_url()

    if not url:
        if not spawn:
            print(_red("  no mlx serve reachable, and --spawn not set."),
                  file=sys.stderr)
            print(_dim("    try:  mlx train ask --spawn 'your question'"),
                  file=sys.stderr)
            print(_dim("    or start one yourself:  mlx serve llama-tiny &"),
                  file=sys.stderr)
            return 1
        print(_dim(f"  no serve reachable — spawning {spawn_model} on :{spawn_port}..."),
              file=sys.stderr)
        url, spawned_proc = spawn_serve(spawn_model, port=spawn_port)
        if not url:
            print(_red("  spawn failed (timed out or process died)"), file=sys.stderr)
            return 1
        print(_dim(f"  ✓ spawned: {url}  (pid={spawned_proc.pid if spawned_proc else '?'})"),
              file=sys.stderr)

    try:
        print(_dim(f"  ▶ asking {url}"), file=sys.stderr)
        answer = _model_chat(url, question)
    except Exception as e:
        print(_red(f"  chat failed: {type(e).__name__}: {e}"), file=sys.stderr)
        if spawned_proc and ephemeral:
            try:
                spawned_proc.terminate()
            except Exception:
                pass
        return 1

    print()
    print(answer)
    print()

    if spawned_proc and ephemeral:
        print(_dim(f"  --ephemeral: terminating spawned serve (pid={spawned_proc.pid})"),
              file=sys.stderr)
        try:
            spawned_proc.terminate()
        except Exception:
            pass
    elif spawned_proc:
        print(_dim(f"  spawned serve left running at {url} (pid={spawned_proc.pid})"),
              file=sys.stderr)
        print(_dim("    pass --ephemeral to tear it down per ask"), file=sys.stderr)
    return 0


def _print_help() -> None:
    print(_bold("mlx train ask") + " — one ask surface; fans out to the right query")
    print()
    print(_bold(_yellow("State queries (rule-routed, no model needed)")))
    print("  mlx train ask 'best method for hofstadter'")
    print("  mlx train ask 'what's running'")
    print("  mlx train ask 'patterns about wave'")
    print("  mlx train ask 'history of einstein'")
    print("  mlx train ask 'how much disk free'")
    print("  mlx train ask 'what models do I have'")
    print("  mlx train ask --show-cmd 'patterns'        see the routed command, don't run")
    print()
    print(_bold(_yellow("Model queries (mlxs spins up a server to answer)")))
    print("  mlx train ask 'what is a strange loop?'                  ← rule miss → asks a model")
    print("  mlx train ask --ask-model 'explain consciousness'         ← always asks a model")
    print("  mlx train ask --spawn 'something weird'                    ← spin one up if needed")
    print("  mlx train ask --spawn --ephemeral 'one-shot question'      ← spin up + tear down")
    print("  mlx train ask --spawn --model llama-small 'harder q'        ← which model to spin up")
    print()
    print(_bold(_yellow("Agent mode")))
    print("  mlx train ask --llm --spawn 'figure out what to do next'   ← Llama picks a tool")
    print()
    print(_bold(_yellow("Patterns the rule classifier knows")))
    for pat, desc, _fn in _INTENTS:
        print(f"  {desc}")
    print()
    print(_dim("  state queries are read-only and structured. Model queries spin up a serve"))
    print(_dim("  on demand if --spawn is set. The rule + model paths together turn mlxs"))
    print(_dim("  into one ask surface: structured for facts, generative for reasoning."))
