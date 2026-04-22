"""mlx — CLI entry point for the mlx_mtp package.

Subcommands:
    mlx serve           Run MTP-enhanced OpenAI-compatible server (or --repl)
    mlx generate        One-shot generation with MTP speculative decoding
    mlx benchmark       Benchmark harnesses (v5 / v7 / profile / adaptive)
    mlx extract         Extract MTP head weights from a Qwen3.5-27B HF checkpoint
    mlx status          List running MLX servers
    mlx stop            Stop a running MLX server (by PID, port, or --all)
    mlx optimizations   List custom optimizations with descriptions and use cases
    mlx models          List locally cached models (HuggingFace cache)

MTP defaults (mlx serve):
    --mtp-heads 5              Sibling head bank size (1 exact + 4 perturbed clones)
    --mtp-chain 5              Max tokens drafted per step
    --mtp-conf-threshold 0.6   EMA confidence to extend chain
    --mtp-sigma-step 0.005     Noise sigma increment per sibling head
    --mtp-per-pos-bank         Per-position EMA per head (on by default)
    --no-mtp                   Disable MTP, fall back to stock mlx-lm

Run any subcommand with -h for its own flags.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

from mlx_mtp._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, magenta as _magenta, red as _red, blue as _blue,
    Spinner as _Spinner,
)


_SERVE_MTP_DEFAULTS = [
    ("--mtp-heads 5",            "Sibling head bank size (1 exact + 4 perturbed clones for bank routing)"),
    ("--mtp-chain 5",            "Max tokens drafted per step"),
    ("--mtp-conf-threshold 0.6", "EMA confidence to extend chain"),
    ("--mtp-sigma-step 0.005",   "Noise sigma increment per sibling head"),
    ("--mtp-per-pos-bank",       "Per-position EMA per head (on)"),
]

_SERVE_MTP_TOGGLES = [
    ("--no-mtp-per-pos-bank",    "Disable per-position EMA, use global per-head"),
    ("--no-mtp",                 "Disable MTP entirely, fall back to stock mlx-lm"),
    ("--repl",                   "Interactive chat REPL instead of HTTP server"),
]

_SERVE_MLX_DEFAULTS = [
    ("--spec-decode off",        "Classical speculative decoding (alias: --draft <alias|repo>)"),
    ("--num-draft-tokens 3",     "Tokens drafted per step by --spec-decode"),
    ("--cache 50",               "Max KV prompt cache entries (alias for --prompt-cache-limit)"),
    ("--max-output 512",         "Max output tokens per request (alias for --max-tokens)"),
    ("--max-context N",          "Context window / KV cache size in tokens (alias: --ctx; maps to --max-kv-size)"),
    ("--temp 0.0",               "Sampling temperature (greedy by default)"),
    ("--top-p 1.0",              "Top-p nucleus sampling"),
    ("--top-k 0",                "Top-k sampling (0 = disabled)"),
    ("--port 8080",              "HTTP bind port"),
    ("--host 127.0.0.1",         "HTTP bind host"),
]


def _print_serve_help() -> None:
    from mlx_mtp.models_registry import all_presets, draft_presets

    print(_bold("mlx serve") + " — MTP-enhanced OpenAI-compatible server")
    print()

    # Preset launchers
    print(_bold(_yellow("Presets")) + _dim(" (mlx serve <alias>)"))
    presets = all_presets()
    w = max(len(p.alias) for p in presets)
    for p in presets:
        mark = _dim(" [draft-ready]") if p.good_as_draft else ""
        print(f"  {_cyan(p.alias.ljust(w))}  {p.description}{mark}")
    print()

    # MTP defaults
    print(_bold(_yellow("MTP defaults")) + _dim(" (built-in speculative decoding, on by default)"))
    w = max(len(f) for f, _ in _SERVE_MTP_DEFAULTS)
    for f, d in _SERVE_MTP_DEFAULTS:
        print(f"  {_green(f.ljust(w))}  {d}")
    print()
    for f, d in _SERVE_MTP_TOGGLES:
        print(f"  {_green(f.ljust(w))}  {d}")
    print()

    # mlx-lm defaults
    print(_bold(_yellow("Server defaults")) + _dim(" (mlx-lm — spec decode, cache, limits, sampling)"))
    w = max(len(f) for f, _ in _SERVE_MLX_DEFAULTS)
    for f, d in _SERVE_MLX_DEFAULTS:
        print(f"  {_green(f.ljust(w))}  {d}")
    drafts = draft_presets()
    if drafts:
        print()
        print(f"  {_dim('Draft-ready presets for --spec-decode:')} {', '.join(_cyan(p.alias) for p in drafts)}")
    print()

    # Examples
    print(_bold(_yellow("Examples")))
    examples = [
        ("mlx serve qwen",                              "Qwen3.5-27B with MTP (default)"),
        ("mlx serve huihui --port 8742",                "Abliterated variant on custom port"),
        ("mlx serve qwen --spec-decode qwen-draft",     "Classical spec decode, Qwen 0.8B drafts Qwen 27B"),
        ("mlx serve qwen --cache 100 --max-output 2048", "Bigger KV cache, longer responses"),
        ("mlx serve llama --no-mtp",                    "Llama-3.3-70B without MTP (no MTP head)"),
        ("mlx serve qwen --repl",                       "Interactive chat REPL"),
    ]
    w = max(len(cmd) for cmd, _ in examples)
    for cmd, desc in examples:
        print(f"  {_green(cmd.ljust(w))}  {_dim(desc)}")
    print()
    print(_dim("For the full mlx-lm flag list, run: mlx serve --help-full"))
    print()
    print(_bold(_yellow("Backend")) + _dim(" (inference engine selection)"))
    print(f"  {_green('--backend mlx')}       MLX inference (default)")
    print(f"  {_green('--backend llamacpp')}  llama-server inference (requires llama-server in PATH)")


def _build_serve_cmd(
    backend: str,
    model: str,
    port: int,
    host: str,
    fg: bool,
    log_level: str,
    extra_argv: list[str],
) -> list[str]:
    """Build the subprocess argv for launching a serve backend."""
    if backend == "llamacpp":
        cmd = [
            "llama-server",
            "-m", model,
            "--port", str(port),
            "--host", host,
            "-c", "131072",   # context window
        ]
        if log_level == "WARNING":
            cmd += ["--log-disable"]
        cmd += extra_argv
        return cmd
    # default: mlx
    mode_flag = "--fg" if fg else "--bg"
    cmd = [
        sys.executable, "-m", "mlx_mtp", "serve", mode_flag,
        "--model", model,
        "--port", str(port),
        "--host", host,
        "--log-level", log_level,
    ]
    cmd += extra_argv
    return cmd


def _cmd_serve(argv: list[str]) -> int:
    # Only print help on explicit -h/--help — bare `mlx serve` starts the default model.
    if argv and argv[0] in ("-h", "--help"):
        _print_serve_help()
        return 0

    # --help-full defers to mlx-lm's own argparse help
    if argv and argv[0] == "--help-full":
        argv = ["--help"]

    # Local flags — extract before any other processing so they don't reach mlx_lm argparse.
    dry_run = "--dry" in argv or "--dry-run" in argv
    force = "--force" in argv or bool(os.environ.get("MLX_FORCE"))
    expose = "--expose" in argv
    expose_via: str | None = None
    if "--via" in argv:
        _vi = argv.index("--via")
        if _vi + 1 < len(argv):
            expose_via = argv[_vi + 1]
            argv = argv[:_vi] + argv[_vi + 2:]
    argv = [a for a in argv if a not in ("--dry", "--dry-run", "--force", "--expose")]

    # Default: background. Pass --fg / --foreground to run inline.
    foreground = bool(os.environ.get("_MLX_SERVE_FG"))
    if "--foreground" in argv or "--fg" in argv:
        foreground = True
        argv = [a for a in argv if a not in ("--foreground", "--fg")]

    # Extract --backend <mlx|llamacpp> before forwarding argv to mlx-lm argparse.
    explicit_backend: str | None = None
    if "--backend" in argv:
        i = argv.index("--backend")
        if i + 1 < len(argv):
            explicit_backend = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
        else:
            print(_red("--backend requires a value (mlx or llamacpp)"), file=sys.stderr)
            return 1
        if explicit_backend not in ("mlx", "llamacpp"):
            print(_red(f"--backend must be 'mlx' or 'llamacpp', got {explicit_backend!r}"),
                  file=sys.stderr)
            return 1

    from mlx_mtp.models_registry import by_alias, resolve

    # Alias as first positional: `mlx serve qwen ...` → `--model <repo/path> ...`
    if argv and not argv[0].startswith("-"):
        preset = by_alias(argv[0])
        if preset is not None:
            if preset.backend == "llamacpp":
                model_val = os.path.expanduser(preset.path) if preset.path else ""
                if explicit_backend is None:
                    explicit_backend = "llamacpp"
            else:
                model_val = preset.repo
            argv = ["--model", model_val] + argv[1:]

    # If no model specified (no alias, no --model), use the persistent default
    if "--model" not in argv:
        from mlx_mtp import default_model as _dm
        default_alias = _dm.get()
        default = by_alias(default_alias)
        if default is not None:
            argv = ["--model", default.repo] + argv
            print(_dim(f"[mlx] no model specified — defaulting to {default.alias}"))
        else:
            print(_yellow(f"[mlx] default {default_alias!r} is not a known preset"))
            return 1

    # Friendly-flag translations → native mlx_lm flags
    _FRIENDLY = {
        "--spec-decode":   "--draft-model",
        "--draft":         "--draft-model",
        "--cache":         "--prompt-cache-limit",
        "--max-output":    "--max-tokens",
        "--max-context":   "--max-kv-size",
        "--ctx":           "--max-kv-size",
    }
    argv = [_FRIENDLY.get(a, a) for a in argv]

    # Resolve aliases passed to any --<flag> <alias> position (draft/model repos)
    for flag in ("--model", "--draft-model"):
        if flag in argv:
            i = argv.index(flag)
            if i + 1 < len(argv):
                argv[i + 1] = resolve(argv[i + 1])

    # Tool-calling: do NOT force enable_tools=true at startup. The qwen/llama
    # chat templates inject `<tool_call>...</tool_call>` priming markers when
    # this flag is on, which makes the model emit malformed tool-call XML on
    # plain chat turns when the request didn't pass any tools. Let mlx-lm
    # activate the tool path naturally when a request supplies `tools=[...]`.
    # User can still pass --chat-template-args explicitly to override.

    # Quieter default: suppress HF progress bars, deprecation warnings, and INFO-level HTTP logs
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    import logging as _logging
    for lg in ("httpx", "httpcore", "urllib3", "huggingface_hub", "root"):
        _logging.getLogger(lg).setLevel(_logging.WARNING)
    if "--log-level" not in argv:
        argv = argv + ["--log-level", "WARNING"]

    # Auto-pick a free port if the requested/default one is taken
    import socket
    requested_port = None
    if "--port" in argv:
        i = argv.index("--port")
        if i + 1 < len(argv):
            try:
                requested_port = int(argv[i + 1])
            except ValueError:
                requested_port = None
    start_port = requested_port if requested_port is not None else 8080
    chosen_port = None
    for p in range(start_port, start_port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                chosen_port = p
                break
            except OSError:
                continue
    if chosen_port is None:
        print(_red(f"No free port in {start_port}-{start_port+19}"), file=sys.stderr)
        return 1
    if chosen_port != start_port:
        print(_yellow(f"[mlx] port {start_port} in use — using {chosen_port}"))
    if "--port" in argv:
        argv[argv.index("--port") + 1] = str(chosen_port)
    else:
        argv = argv + ["--port", str(chosen_port)]

    # Resolve alias + model repo + port up front — needed for --dry and the memory guard.
    from mlx_mtp.models_registry import by_repo
    model_repo = None
    if "--model" in argv:
        i = argv.index("--model")
        if i + 1 < len(argv):
            model_repo = argv[i + 1]
    alias = None
    if model_repo:
        p = by_repo(model_repo)
        alias = p.alias if p else model_repo.split("/")[-1]
    alias = alias or "server"
    log_path = Path(os.path.expanduser(f"~/.mlx/logs/serve-{alias}.log"))

    # Resolve effective backend: explicit --backend flag > preset default > file heuristic > "mlx"
    _preset_backend: str | None = None
    if model_repo:
        _pb = by_repo(model_repo)
        if _pb is not None:
            _preset_backend = getattr(_pb, "backend", None)
        elif model_repo.endswith(".gguf") or (os.path.isfile(model_repo) and "gguf" in model_repo.lower()):
            _preset_backend = "llamacpp"
    effective_backend: str = explicit_backend or _preset_backend or "mlx"

    # --dry: show the plan and exit before spawning or entering foreground serve.
    if dry_run:
        import shlex as _shlex
        if effective_backend == "llamacpp":
            _MTP_FLAGS_DRY = {"--mtp-heads", "--mtp-chain", "--mtp-conf-threshold",
                              "--mtp-sigma-step", "--mtp-per-pos-bank",
                              "--no-mtp-per-pos-bank", "--no-mtp"}
            _dry_mtp = [a for a in argv if a in _MTP_FLAGS_DRY]
            if _dry_mtp:
                print(_dim(f"[mtp flags ignored for llamacpp backend: {' '.join(_dry_mtp)}]"))
            child_cmd = _build_serve_cmd(
                backend="llamacpp", model=model_repo or "",
                port=chosen_port, host="127.0.0.1", fg=True,
                log_level="WARNING", extra_argv=[],
            )
        else:
            child_cmd = [sys.executable, "-m", "mlx_mtp", "serve", "--fg"] + argv
        snap = _memory_snapshot(model_repo)
        print(_bold(_yellow("[mlx] dry run — would launch:")))
        print(f"  {_cyan('alias')}     {alias}")
        print(f"  {_cyan('backend')}   {effective_backend}")
        print(f"  {_cyan('model')}     {model_repo or _dim('(none)')}")
        print(f"  {_cyan('port')}      {chosen_port}")
        print(f"  {_cyan('log')}       {log_path}")
        print(f"  {_cyan('mode')}      {'foreground' if foreground else 'background'}")
        print(f"  {_cyan('cmd')}       {_shlex.join(child_cmd)}")
        est = snap["est_gb"]
        free, total, existing = snap["free_gb"], snap["total_gb"], snap["existing_gb"]
        est_s = f"~{est:.1f} GB" if est is not None else _dim("(unknown)")
        print(f"  {_cyan('memory')}    est={est_s}  free={free:.1f} GB  total={total:.1f} GB"
              + (_dim(f"  existing_mlx={existing:.1f} GB") if existing >= 0.5 else ""))
        # Show what the memory guard would decide.
        guard = _memory_guard(model_repo, alias) if not force else None
        if guard is not None:
            print(f"  {_red('guard')}     would refuse: {guard['message']}")
            print(f"            {_yellow('hint:')} {guard['hint']}")
        elif force:
            print(f"  {_yellow('guard')}     bypassed (--force)")
        else:
            print(f"  {_green('guard')}     ok")
        return 0

    # OOM safeguard — runs for new background launches, skipped for foreground respawn or --force.
    if not foreground and not force:
        guard = _memory_guard(model_repo, alias)
        if guard is not None:
            print(_red(guard["message"]), file=sys.stderr)
            print(_yellow(f"  hint: {guard['hint']}"), file=sys.stderr)
            print(_dim("  override with --force or MLX_FORCE=1"), file=sys.stderr)
            return 1

    # Extract host and log-level from argv for _build_serve_cmd.
    _host = "127.0.0.1"
    if "--host" in argv:
        _hi = argv.index("--host")
        if _hi + 1 < len(argv):
            _host = argv[_hi + 1]
    _log_level = "WARNING"
    if "--log-level" in argv:
        _lli = argv.index("--log-level")
        if _lli + 1 < len(argv):
            _log_level = argv[_lli + 1]

    # MTP and optimization flags — passed through for mlx, silently ignored for llamacpp.
    _MTP_FLAGS = {
        "--mtp-heads", "--mtp-chain", "--mtp-conf-threshold", "--mtp-sigma-step",
        "--mtp-per-pos-bank", "--no-mtp-per-pos-bank", "--no-mtp",
    }
    _mtp_extra: list[str] = []
    _clean_argv: list[str] = []
    _i = 0
    while _i < len(argv):
        tok = argv[_i]
        if tok in _MTP_FLAGS:
            # Collect flag + optional value (flags that take a value argument)
            _mtp_extra.append(tok)
            if tok not in ("--mtp-per-pos-bank", "--no-mtp-per-pos-bank", "--no-mtp"):
                if _i + 1 < len(argv) and not argv[_i + 1].startswith("-"):
                    _i += 1
                    _mtp_extra.append(argv[_i])
        else:
            _clean_argv.append(tok)
        _i += 1

    if effective_backend == "llamacpp":
        if _mtp_extra:
            print(_dim(f"[mtp flags ignored for llamacpp backend: {' '.join(_mtp_extra)}]"))
        # For llamacpp, extra_argv only contains non-MTP flags that llama-server understands.
        # Strip known mlx-lm-only flags from argv before passing as extra_argv.
        _MLXLM_ONLY = {
            "--log-level", "--host", "--port", "--model",
            "--prompt-cache-limit", "--max-tokens", "--draft-model",
            "--num-draft-tokens", "--chat-template-args", "--adapter-path",
        }
        _llama_extra: list[str] = []
        _j = 0
        while _j < len(_clean_argv):
            tok = _clean_argv[_j]
            if tok in _MLXLM_ONLY:
                # skip flag + its value
                _j += 2
                continue
            _llama_extra.append(tok)
            _j += 1
        _serve_cmd = _build_serve_cmd(
            backend="llamacpp",
            model=model_repo or "",
            port=chosen_port,
            host=_host,
            fg=True,
            log_level=_log_level,
            extra_argv=_llama_extra,
        )
    else:
        # MLX: pass all argv (including MTP flags) through as extra_argv is already in argv.
        # The respawn command for bg mode uses argv directly; fg uses serve_main.
        _serve_cmd = None  # unused for mlx bg mode (uses argv directly)

    # Background mode: respawn self with _MLX_SERVE_FG=1, detached, and stream phase transitions.
    if not foreground:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if effective_backend == "llamacpp":
            # llamacpp: launch llama-server directly, writing output to same log_path.
            with open(log_path, "w") as log:
                proc = subprocess.Popen(
                    _serve_cmd,
                    stdout=log, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
        else:
            env = {**os.environ, "_MLX_SERVE_FG": "1"}
            with open(log_path, "w") as log:
                proc = subprocess.Popen(
                    [sys.executable, "-m", "mlx_mtp", "serve", "--fg"] + argv,
                    stdout=log, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True, env=env,
                )
        print(_yellow(f"[mlx] {alias} starting") + _dim(f"  (pid {proc.pid}, port {chosen_port})"))

        # Each phase prints its own line with color + elapsed time. Detection is
        # substring-based against the log tail.
        _PHASES = (
            [  # llamacpp phase markers (llama-server log strings)
                ("llm_load_tensors",    "loading weights"),
                ("llama_kv_cache",      "KV cache allocated"),
                ("HTTP server listening", "HTTP server ready"),
            ] if effective_backend == "llamacpp" else
            [  # mlx phase markers
                ("loading ",            "loading weights"),
                ("patch_model applied", "kernels compiled (V5 mx.compile)"),
                ("MTP bank ready",      "MTP bank ready"),
                ("MTP warmup done",     "warmup done — starting HTTP server"),
            ]
        )

        import time as _time
        timeout_s = 180
        t0 = _time.time()
        deadline = t0 + timeout_s
        seen: set[str] = set()
        halt_reason: str | None = None
        last_phase_label = ""
        user_interrupted = False

        try:
            while _time.time() < deadline:
                # Early exit check — the subprocess died before becoming healthy.
                if proc.poll() is not None:
                    halt_reason = f"process exited early (code {proc.returncode})"
                    break

                # Print any new phase transitions (one line each, in order).
                try:
                    log_text = log_path.read_text()
                except OSError:
                    log_text = ""
                for marker, label in _PHASES:
                    if marker in log_text and marker not in seen:
                        seen.add(marker)
                        elapsed = _time.time() - t0
                        print(f"  {_cyan('•')} {_dim(f'[{elapsed:5.1f}s]')} {_green(label)}")
                        last_phase_label = label

                # Probe the port we assigned. No ps-grep — more robust than _resolve_server.
                if _server_health("127.0.0.1", chosen_port) is not None:
                    elapsed = _time.time() - t0
                    print(_green(f"[mlx] {alias} ready")
                          + _dim(f"  (port {chosen_port}, pid {proc.pid}, {elapsed:.1f}s)"))
                    print(_dim(f"       log:  {log_path}"))
                    print(_dim(f"       stop: mlx stop {proc.pid}  |  chat: mlx chat {alias}"))
                    if expose:
                        via = expose_via or "ngrok"
                        print(_dim(f"       starting {via} tunnel..."))
                        try:
                            if via == "ngrok":
                                turl = _start_ngrok_tunnel(chosen_port, alias)
                            else:
                                turl = _start_cloudflare_tunnel(chosen_port, alias)
                            if turl:
                                print(_green(f"       ↗  {turl}"))
                                _cmd_remote(["add", f"{alias}-public", turl, "--model", alias])
                            else:
                                print(_yellow(f"       could not get tunnel URL — check `mlx tunnel list`"),
                                      file=sys.stderr)
                        except Exception as _te:
                            print(_yellow(f"       tunnel error: {_te}"), file=sys.stderr)
                    return 0

                _time.sleep(0.3)
        except KeyboardInterrupt:
            user_interrupted = True
            halt_reason = "interrupted by user (Ctrl-C)"

        if halt_reason is None:
            halt_reason = f"timeout after {timeout_s}s"
            if last_phase_label:
                halt_reason += f" (last phase: {last_phase_label})"
            else:
                halt_reason += " (no phase markers — stuck before weight load?)"

        # Reap the orphan subprocess so we don't leak a multi-GB model load.
        # Without this, every failed/cancelled `mlx serve` leaves a ~16+ GB
        # background python alive — which is how the machine OOM'd earlier.
        if proc.poll() is None:
            print(_dim(f"       stopping orphan pid {proc.pid}..."), file=sys.stderr)
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
            except Exception as e:
                print(_dim(f"       (kill failed: {e})"), file=sys.stderr)

        label = "interrupted" if user_interrupted else "halted"
        print(_red(f"[mlx] {alias} {label}: {halt_reason}"), file=sys.stderr)
        # Show log tail so the user sees the actual error.
        try:
            tail = log_path.read_text().splitlines()[-20:]
            if tail:
                print(_dim("       ── log tail ──"), file=sys.stderr)
                for ln in tail:
                    print(_dim(f"       {ln}"), file=sys.stderr)
        except OSError:
            pass
        print(_dim(f"       full log: {log_path}"), file=sys.stderr)
        return 130 if user_interrupted else 1

    if effective_backend == "llamacpp":
        # Foreground llamacpp: exec llama-server directly (replaces this process).
        try:
            os.execvp(_serve_cmd[0], _serve_cmd)
        except FileNotFoundError:
            print(_red("llama-server not found — install llama.cpp and ensure llama-server is in PATH"),
                  file=sys.stderr)
            return 1

    from mlx_mtp.server.serve import main as serve_main
    sys.argv = ["mlx-serve"] + argv
    try:
        serve_main()
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print(_dim("\n[serve] interrupted"))
        return 130
    except Exception as e:
        _handle_serve_error(e)
        return 1
    return 0


def _handle_serve_error(e: Exception) -> None:
    """Translate common serve failures into actionable one-liners."""
    msg = str(e)
    etype = type(e).__name__

    # Grab the innermost frame for the location hint
    import traceback
    tb = traceback.extract_tb(e.__traceback__)
    loc = f"{tb[-1].filename.rsplit('/', 1)[-1]}:{tb[-1].lineno}" if tb else "?"

    # Known patterns
    hints = [
        ("No such file or directory",
         "Model path does not exist. Try: mlx models   (list cached)"),
        ("not a valid repository",
         "Model repo id unrecognized. Check: mlx models   or pass a preset alias."),
        ("disk quota exceeded", "Out of disk — free space before retrying."),
        ("No space left on device", "Out of disk — free space before retrying."),
        ("out of memory",
         "Out of memory — try: mlx stop --all   or a smaller model (qwen-small, llama-small)."),
        ("Metal.*out of memory",
         "GPU/unified memory exhausted — try: mlx stop --all   or --no-mtp."),
        ("ConnectionRefusedError",
         "Port already in use — pick another with: --port N   or: mlx stop"),
        ("Address already in use",
         "Port already in use — pick another with: --port N   or: mlx stop"),
        ("mtp_weights.*not found|MTP weights not found",
         "MTP weights missing — run: mlx extract   or disable with: --no-mtp"),
        ("HTTPError|Connection.*huggingface",
         "HuggingFace download failed — check network, or pre-download with `huggingface-cli download <repo>`."),
        ("CUDA|ROCm",
         "GPU backend not supported — this fork targets Apple Silicon / Metal only."),
    ]

    import re as _re
    hint = None
    for pattern, h in hints:
        if _re.search(pattern, msg, _re.IGNORECASE) or _re.search(pattern, etype, _re.IGNORECASE):
            hint = h
            break

    print(_red(f"\n[serve] {etype}: {msg}"), file=sys.stderr)
    print(_dim(f"        at {loc}"), file=sys.stderr)
    if hint:
        print(_yellow(f"  hint: {hint}"), file=sys.stderr)
    print(_dim("  (run with MLX_DEBUG=1 for full traceback)"), file=sys.stderr)

    import os as _os
    if _os.environ.get("MLX_DEBUG"):
        print(file=sys.stderr)
        traceback.print_exception(type(e), e, e.__traceback__, file=sys.stderr)


# ───────────────────── in-tree Claude Messages API proxy ─────────────────
# `mlx proxy` runs mlx_mtp.proxy as a Claude-format API endpoint, backed by
# any of our model presets. No external venv, no `uv`, no pyproject pinning —
# we share the same Python env as the rest of mlx_mtp (so the local mlx-lm
# fork is automatically used). Pidfile-tracked at ~/.mlx/proxy.pid.

_PROXY_PID = Path.home() / ".mlx/proxy.pid"
_PROXY_LOG = Path.home() / ".mlx/logs/proxy.log"
_REMOTES_FILE = Path.home() / ".mlx/remotes.json"


def _read_remotes() -> list[dict]:
    """Load registered remote servers from ~/.mlx/remotes.json."""
    import json as _j
    if not _REMOTES_FILE.exists():
        return []
    try:
        return _j.loads(_REMOTES_FILE.read_text()) or []
    except Exception:
        return []


def _write_remotes(remotes: list[dict]) -> None:
    import json as _j
    _REMOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
    _REMOTES_FILE.write_text(_j.dumps(remotes, indent=2) + "\n")


_TUNNELS_FILE = Path.home() / ".mlx/tunnels.json"


def _read_tunnels() -> list[dict]:
    import json as _j
    if not _TUNNELS_FILE.exists():
        return []
    try:
        return _j.loads(_TUNNELS_FILE.read_text()) or []
    except Exception:
        return []


def _write_tunnels(tunnels: list[dict]) -> None:
    import json as _j
    _TUNNELS_FILE.parent.mkdir(parents=True, exist_ok=True)
    _TUNNELS_FILE.write_text(_j.dumps(tunnels, indent=2) + "\n")


def _start_cloudflare_tunnel(port: int, alias: str) -> str | None:
    """Launch `cloudflared tunnel --url http://localhost:PORT`, return the public URL."""
    import re as _re, time as _time, threading as _thr
    try:
        proc = subprocess.Popen(
            ["cloudflared", "tunnel", "--url", f"http://localhost:{port}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
            text=True,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "cloudflared not found — install with: brew install cloudflare/cloudflare/cloudflared"
        )
    url: list[str] = []
    deadline = _time.time() + 30

    def _scan():
        assert proc.stdout
        for line in proc.stdout:
            m = _re.search(r"https://\S+\.trycloudflare\.com", line)
            if m:
                url.append(m.group())
                return

    t = _thr.Thread(target=_scan, daemon=True)
    t.start()
    t.join(timeout=30)
    if not url:
        proc.terminate()
        return None
    found = url[0]
    tunnels = _read_tunnels()
    tunnels = [e for e in tunnels if e.get("alias") != alias]
    tunnels.append({"alias": alias, "port": port, "pid": proc.pid, "url": found, "via": "cloudflare"})
    _write_tunnels(tunnels)
    return found


def _start_ngrok_tunnel(port: int, alias: str) -> str | None:
    """Return a public ngrok URL for PORT, reusing a running agent if one exists."""
    import time as _time
    from urllib.request import urlopen as _urlopen
    import json as _j

    def _poll_api(target_port: int) -> str | None:
        try:
            resp = _urlopen("http://localhost:4040/api/tunnels", timeout=2)
            data = _j.loads(resp.read())
            for tun in data.get("tunnels", []):
                pu = tun.get("public_url", "")
                cfg = tun.get("config", {})
                addr = cfg.get("addr", "")
                if pu.startswith("https://") and str(target_port) in addr:
                    return pu
        except Exception:
            pass
        return None

    # If ngrok agent is already running and already proxying this port, reuse it.
    existing_url = _poll_api(port)
    if existing_url:
        tunnels = _read_tunnels()
        tunnels = [e for e in tunnels if e.get("alias") != alias]
        tunnels.append({"alias": alias, "port": port, "pid": None, "url": existing_url, "via": "ngrok"})
        _write_tunnels(tunnels)
        return existing_url

    # Start a new ngrok tunnel via the API if agent is running but not on this port.
    try:
        from urllib.request import Request as _Req
        req = _Req(
            "http://localhost:4040/api/tunnels",
            data=_j.dumps({"addr": str(port), "proto": "http"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = _urlopen(req, timeout=5)
        data = _j.loads(resp.read())
        pu = data.get("public_url", "")
        if pu.startswith("https://"):
            tunnels = _read_tunnels()
            tunnels = [e for e in tunnels if e.get("alias") != alias]
            tunnels.append({"alias": alias, "port": port, "pid": None, "url": pu, "via": "ngrok"})
            _write_tunnels(tunnels)
            return pu
    except Exception:
        pass

    # Agent not running — spawn ngrok as a background agent.
    try:
        proc = subprocess.Popen(
            ["ngrok", "http", str(port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "ngrok not found — install with: brew install ngrok/ngrok/ngrok"
        )
    deadline = _time.time() + 20
    while _time.time() < deadline:
        _time.sleep(1)
        pu = _poll_api(port)
        if pu:
            tunnels = _read_tunnels()
            tunnels = [e for e in tunnels if e.get("alias") != alias]
            tunnels.append({"alias": alias, "port": port, "pid": proc.pid, "url": pu, "via": "ngrok"})
            _write_tunnels(tunnels)
            return pu
    proc.terminate()
    return None


def _cmd_tunnel(argv: list[str]) -> int:
    """`mlx tunnel` — expose local servers via cloudflare or ngrok tunnels."""
    sub = argv[0] if argv else ""

    if not argv or sub in ("-h", "--help"):
        print(_bold(_yellow("mlx tunnel")) + " — expose local servers publicly")
        print()
        print(_bold(_yellow("Subcommands")))
        print(f"  {_cyan('start')}     <alias> [--via cloudflare|ngrok]   start a tunnel for a running server")
        print(f"  {_cyan('stop')}      <alias>                             stop tunnel and deregister")
        print(f"  {_cyan('list')}                                          show active tunnels")
        print(f"  {_cyan('configure')} [cloudflare|ngrok]                  setup instructions + open links")
        print()
        print(_bold(_yellow("Expose on serve")))
        print(f"  {_cyan('mlx serve qwen --expose')}                       start server + auto-tunnel (ngrok)")
        print(f"  {_cyan('mlx serve qwen --expose --via cloudflare')}    start server + auto-tunnel (cloudflare)")
        print()
        print(_dim("  Tunnels register as remotes automatically (mlx status will show the public URL)."))
        return 0

    if sub == "list":
        tunnels = _read_tunnels()
        if not tunnels:
            print(_dim("No active tunnels."))
            return 0
        for t in tunnels:
            alias_t = t.get("alias", "?")
            url = t.get("url", "?")
            via = t.get("via", "?")
            pid = t.get("pid")
            alive = False
            if pid:
                try:
                    os.kill(pid, 0)
                    alive = True
                except OSError:
                    pass
            status = _green("● live") if alive else _dim("○ dead")
            print(f"  {_cyan(alias_t.ljust(16))}  {url}  {_dim(f'via {via}  pid {pid}')}  {status}")
        return 0

    if sub == "configure":
        target = argv[1] if len(argv) > 1 else ""
        if not target or target == "cloudflare":
            print(_bold(_yellow("Cloudflare Tunnel (recommended — no account needed for quick tunnels)")))
            print()
            print(f"  {_cyan('Install:')}  brew install cloudflare/cloudflare/cloudflared")
            print(f"  {_cyan('Docs:')}     https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/")
            print(f"  {_cyan('Quick:')}    cloudflared tunnel --url http://localhost:8082")
            print()
            print(_dim("  Quick tunnels (trycloudflare.com) are free and need no account."))
            print(_dim("  Named persistent tunnels require a free Cloudflare account."))
            subprocess.run(["open", "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/"],
                           check=False, stderr=subprocess.DEVNULL)
        if not target or target == "ngrok":
            if not target:
                print()
            print(_bold(_yellow("ngrok")))
            print()
            print(f"  {_cyan('Install:')}  brew install ngrok/ngrok/ngrok")
            print(f"  {_cyan('Signup:')}   https://ngrok.com/signup")
            print(f"  {_cyan('Auth:')}     ngrok config add-authtoken <YOUR_TOKEN>")
            print(f"  {_cyan('Quick:')}    ngrok http 8082")
            print()
            print(_dim("  ngrok's free tier allows one active tunnel with a random subdomain."))
            print(_dim("  Paid plans allow custom subdomains and multiple tunnels."))
            subprocess.run(["open", "https://ngrok.com/signup"],
                           check=False, stderr=subprocess.DEVNULL)
        return 0

    if sub == "start":
        if len(argv) < 2:
            print(_red("usage: mlx tunnel start <alias> [--via cloudflare|ngrok]"), file=sys.stderr)
            return 2
        alias_t = argv[1]
        via = "ngrok"
        if "--via" in argv:
            _vi = argv.index("--via")
            if _vi + 1 < len(argv):
                via = argv[_vi + 1]
        resolved = _resolve_server(alias_t)
        if resolved is None:
            print(_red(f"no running server matching {alias_t!r} — start it first with `mlx serve {alias_t}`"),
                  file=sys.stderr)
            return 1
        _host, port_int = resolved
        print(_dim(f"[mlx tunnel] starting {via} tunnel for {alias_t} (port {port_int})..."))
        try:
            if via == "ngrok":
                url = _start_ngrok_tunnel(port_int, alias_t)
            else:
                url = _start_cloudflare_tunnel(port_int, alias_t)
        except RuntimeError as e:
            print(_red(str(e)), file=sys.stderr)
            return 1
        if not url:
            print(_red(f"[mlx tunnel] could not obtain URL from {via}"), file=sys.stderr)
            return 1
        print(_green(f"[mlx tunnel] ↗  {url}"))
        # Auto-register as a remote
        _cmd_remote(["add", f"{alias_t}-public", url, "--model", alias_t])
        return 0

    if sub == "stop":
        if len(argv) < 2:
            print(_red("usage: mlx tunnel stop <alias>"), file=sys.stderr)
            return 2
        alias_t = argv[1]
        tunnels = _read_tunnels()
        entry = next((t for t in tunnels if t.get("alias") == alias_t), None)
        if entry is None:
            print(_red(f"no tunnel for {alias_t!r}"), file=sys.stderr)
            return 1
        pid = entry.get("pid")
        if pid:
            try:
                os.kill(pid, 15)  # SIGTERM
                print(_dim(f"[mlx tunnel] killed pid {pid}"))
            except OSError:
                print(_dim(f"[mlx tunnel] pid {pid} already gone"))
        _write_tunnels([t for t in tunnels if t.get("alias") != alias_t])
        # Also remove the auto-registered remote if present
        remotes = _read_remotes()
        remotes = [r for r in remotes if r.get("alias") != f"{alias_t}-public"]
        _write_remotes(remotes)
        print(_dim(f"[mlx tunnel] stopped tunnel for {alias_t!r}"))
        return 0

    print(_red(f"unknown: mlx tunnel {sub}"), file=sys.stderr)
    return 2


def _read_proxy_pidfile() -> dict | None:
    if not _PROXY_PID.exists():
        return None
    try:
        lines = _PROXY_PID.read_text().splitlines()
        return {
            "pid": int(lines[0]),
            "port": int(lines[1]) if len(lines) > 1 else None,
            "alias": lines[2] if len(lines) > 2 else "?",
        }
    except Exception:
        return None


def _proxy_env_toggle(on: bool, port: int = 8888) -> int:
    """Add/uncomment or comment out ANTHROPIC_BASE_URL in ~/.zshrc."""
    rc = Path.home() / ".zshrc"
    url = f"http://localhost:{port}"
    marker = "ANTHROPIC_BASE_URL"

    lines = rc.read_text().splitlines(keepends=True) if rc.exists() else []

    # Patterns we own: localhost URLs only (don't touch remote entries).
    import re as _re
    owned = _re.compile(r"^#?\s*export\s+ANTHROPIC_BASE_URL=http://localhost:\d+")

    new_lines = []
    found = False
    for line in lines:
        if owned.match(line):
            found = True
            if on:
                # Uncomment — strip leading #/spaces before export.
                new_lines.append(_re.sub(r"^#+\s*", "", line))
            else:
                # Comment out if not already.
                stripped = line.lstrip()
                if stripped.startswith("#"):
                    new_lines.append(line)
                else:
                    new_lines.append("# " + line)
        else:
            new_lines.append(line)

    if on and not found:
        # Append a new export line.
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines.append("\n")
        new_lines.append(f"export ANTHROPIC_BASE_URL={url}\n")

    rc.write_text("".join(new_lines))

    if on:
        print(_green(f"[mlx proxy] ANTHROPIC_BASE_URL → {url}") + _dim(f"  (written to {rc})"))
        print()
        print(_dim("  Apply to this shell:"))
        print(f"    export ANTHROPIC_BASE_URL={url}")
    else:
        print(_green("[mlx proxy] ANTHROPIC_BASE_URL cleared") + _dim(f"  (commented out in {rc})"))
        print()
        print(_dim("  Apply to this shell:"))
        print(f"    unset ANTHROPIC_BASE_URL")
    return 0


def _cmd_proxy(argv: list[str]) -> int:
    """`mlx proxy [alias|stop|status]` — run the Claude API reverse-proxy."""
    if argv and argv[0] == "on":
        port = 8888
        if len(argv) > 1 and argv[1].isdigit():
            port = int(argv[1])
        return _proxy_env_toggle(on=True, port=port)

    if argv and argv[0] == "off":
        return _proxy_env_toggle(on=False)

    if argv and argv[0] in ("stop", "status"):
        return _proxy_action(argv[0])

    ap = argparse.ArgumentParser(
        prog="mlx proxy",
        description="Claude Messages API reverse-proxy onto a running mlx serve",
        epilog=(
            "The proxy translates /v1/messages → /v1/chat/completions and forwards\n"
            "to a backend `mlx serve` (no model loaded in the proxy itself).\n\n"
            "Examples:\n"
            "  mlx proxy              # auto-pick first running serve as backend\n"
            "  mlx proxy llama        # use the running llama serve\n"
            "  mlx proxy --backend http://127.0.0.1:8081\n"
            "  mlx proxy --dry        # preview launch plan\n"
            "  mlx proxy stop         # stop running proxy\n\n"
            "Then point Claude Code at it:\n"
            "  export ANTHROPIC_BASE_URL=http://localhost:8888\n"
            "  claude\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("alias", nargs="?", help="Backend serve alias (e.g. llama, qwen)")
    ap.add_argument("--backend", help="Explicit backend URL (overrides alias)")
    ap.add_argument("--port", type=int, default=8888, help="Listen port (default: 8888)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--api-name", default="claude-4-sonnet-20250514",
                    help="Claude model id reported in responses")
    ap.add_argument("--fg", "--foreground", dest="fg", action="store_true",
                    help="Run inline (don't background)")
    ap.add_argument("--dry", "--dry-run", dest="dry", action="store_true",
                    help="Preview launch plan without spawning")
    args = ap.parse_args(argv)

    # Resolve the backend URL.
    backend_url: str | None = None
    backend_alias = args.alias or "?"
    if args.backend:
        backend_url = args.backend.rstrip("/")
        backend_alias = args.alias or "(custom)"
    elif args.alias:
        target = _resolve_server(args.alias, kind="serve")
        if target is None:
            print(_red(f"no `mlx serve {args.alias}` is running"), file=sys.stderr)
            print(_dim(f"  start it first: mlx serve {args.alias}"), file=sys.stderr)
            return 1
        backend_url = f"http://{target[0]}:{target[1]}"
    else:
        # Auto-pick the first running serve.
        target = _resolve_server(None, kind="serve")
        if target is None:
            print(_red("no `mlx serve` running — start one first or pass --backend URL"),
                  file=sys.stderr)
            return 1
        backend_url = f"http://{target[0]}:{target[1]}"
        # Derive an alias label from the serve's model
        for s in _find_servers():
            if s.get("kind") == "serve" and str(s["port"]) == str(target[1]):
                backend_alias = _shortname_for(s["model"])
                break

    child_env = {
        **os.environ,
        "_MLX_PROXY_FG": "1",
        "MLX_PROXY_BACKEND_URL": backend_url,
        "MLX_PROXY_API_NAME": args.api_name,
        "MLX_PROXY_HOST": args.host,
        "MLX_PROXY_PORT": str(args.port),
    }
    child_cmd = [sys.executable, "-m", "mlx_mtp", "proxy", "--fg",
                 "--backend", backend_url,
                 "--port", str(args.port), "--host", args.host,
                 "--api-name", args.api_name]

    if args.dry:
        print(_bold(_yellow("[mlx proxy] dry run — would launch:")))
        print(f"  {_cyan('backend')}   {backend_url}  " + _dim(f"({backend_alias})"))
        print(f"  {_cyan('api_name')}  {args.api_name}")
        print(f"  {_cyan('host')}      {args.host}")
        print(f"  {_cyan('port')}      {args.port}")
        print(f"  {_cyan('log')}       {_PROXY_LOG}")
        print(f"  {_cyan('mode')}      {'foreground' if args.fg else 'background'}")
        import shlex as _shlex
        print(f"  {_cyan('cmd')}       {_shlex.join(child_cmd)}")
        print(f"  {_cyan('memory')}    ~50 MB  " + _dim("(reverse-proxy — no model loaded)"))
        return 0

    # Foreground respawn — actually run the proxy in this process.
    if args.fg or os.environ.get("_MLX_PROXY_FG"):
        from mlx_mtp.proxy import main as proxy_main
        try:
            proxy_main(
                backend_url=os.environ.get("MLX_PROXY_BACKEND_URL", backend_url),
                host=os.environ.get("MLX_PROXY_HOST", args.host),
                port=int(os.environ.get("MLX_PROXY_PORT", str(args.port))),
                api_name=os.environ.get("MLX_PROXY_API_NAME", args.api_name),
            )
        except KeyboardInterrupt:
            print(_dim("\n[mlx proxy] interrupted"))
            return 130
        return 0

    # Refuse a second proxy on top of an existing live one
    existing = _read_proxy_pidfile()
    if existing:
        try:
            os.kill(existing["pid"], 0)
            print(_red(f"proxy already running: {existing['alias']} pid={existing['pid']} "
                       f"port={existing['port']}"), file=sys.stderr)
            print(_dim("  stop it first: mlx proxy stop"), file=sys.stderr)
            return 1
        except OSError:
            _PROXY_PID.unlink(missing_ok=True)

    _PROXY_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(_PROXY_LOG, "w") as log:
        proc = subprocess.Popen(
            child_cmd,
            stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True, env=child_env,
        )
    _PROXY_PID.write_text(f"{proc.pid}\n{args.port}\n{backend_alias}\n")
    print(_yellow(f"[mlx proxy] starting") + _dim(f"  (→ {backend_alias} at {backend_url}, pid {proc.pid}, port {args.port})"))

    _PHASES = [
        ("reverse-proxy →",   "proxy initialized"),
        ("backend healthy",   "backend reachable"),
        ("starting on http",  "uvicorn started"),
    ]
    import time as _time
    timeout_s = 30  # reverse-proxy starts in <2s; no model to load
    t0 = _time.time()
    deadline = t0 + timeout_s
    seen: set[str] = set()
    halt_reason: str | None = None
    user_interrupted = False

    try:
        while _time.time() < deadline:
            if proc.poll() is not None:
                halt_reason = f"process exited early (code {proc.returncode})"
                break
            try:
                log_text = _PROXY_LOG.read_text()
            except OSError:
                log_text = ""
            for marker, label in _PHASES:
                if marker in log_text and marker not in seen:
                    seen.add(marker)
                    elapsed = _time.time() - t0
                    print(f"  {_cyan('•')} {_dim(f'[{elapsed:5.1f}s]')} {_green(label)}")
            if _server_health("127.0.0.1", args.port) is not None:
                elapsed = _time.time() - t0
                print(_green(f"[mlx proxy] ready")
                      + _dim(f"  (→ {backend_alias}, port {args.port}, pid {proc.pid}, {elapsed:.1f}s)"))
                print(_dim(f"       log:  {_PROXY_LOG}"))
                print(_dim(f"       use:  export ANTHROPIC_BASE_URL=http://localhost:{args.port}"))
                print(_dim(f"       stop: mlx proxy stop"))
                return 0
            _time.sleep(0.4)
    except KeyboardInterrupt:
        user_interrupted = True
        halt_reason = "interrupted by user (Ctrl-C)"

    if halt_reason is None:
        halt_reason = f"timeout after {timeout_s}s"

    if proc.poll() is None:
        print(_dim(f"       stopping orphan pid {proc.pid}..."), file=sys.stderr)
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        except Exception:
            pass
    _PROXY_PID.unlink(missing_ok=True)

    label = "interrupted" if user_interrupted else "halted"
    print(_red(f"[mlx proxy] {label}: {halt_reason}"), file=sys.stderr)
    try:
        tail = _PROXY_LOG.read_text().splitlines()[-20:]
        if tail:
            print(_dim("       ── log tail ──"), file=sys.stderr)
            for ln in tail:
                print(_dim(f"       {ln}"), file=sys.stderr)
    except OSError:
        pass
    print(_dim(f"       full log: {_PROXY_LOG}"), file=sys.stderr)
    return 130 if user_interrupted else 1


def _proxy_action(action: str) -> int:
    """`mlx proxy stop|status` — manage the running proxy via its pidfile."""
    info = _read_proxy_pidfile()
    if info is None:
        print(_dim("no proxy running."))
        return 0

    pid, port, alias = info["pid"], info["port"], info["alias"]
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False

    if action == "status":
        if not alive:
            print(_yellow(f"proxy {alias} (pid {pid}) is not running — clearing pidfile"))
            _PROXY_PID.unlink(missing_ok=True)
            return 1
        healthy = port is not None and _server_health("127.0.0.1", port) is not None
        tag = _green("healthy") if healthy else _yellow("starting/dead")
        print(f"  {_cyan(alias.ljust(12))}  pid={pid}  port={port}  {tag}")
        print(_dim(f"  log: {_PROXY_LOG}"))
        if healthy:
            print(_dim(f"  use: export ANTHROPIC_BASE_URL=http://localhost:{port}"))
        return 0 if healthy else 1

    # action == "stop"
    if not alive:
        print(_dim(f"proxy {alias} (pid {pid}) already gone"))
        _PROXY_PID.unlink(missing_ok=True)
        return 0
    try:
        os.kill(pid, signal.SIGTERM)
        print(_green(f"stopped proxy {alias}") + _dim(f"  (pid {pid}, port {port})"))
    except PermissionError:
        print(_red(f"pid {pid}: permission denied"), file=sys.stderr)
        return 1
    _PROXY_PID.unlink(missing_ok=True)
    return 0


def _cmd_bench(argv: list[str]) -> int:
    from mlx_mtp.bench.bench import main as bench_main
    sys.argv = ["mlx-benchmark"] + argv
    try:
        bench_main()
    except SystemExit:
        raise
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        _handle_serve_error(e)
        return 1
    return 0


def _cmd_extract(argv: list[str]) -> int:
    from mlx_mtp.tools.extract import main as extract_main
    sys.argv = ["mlx-extract"] + argv
    extract_main()
    return 0


def _cmd_gen(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mlx generate", description="One-shot MTP generation")
    ap.add_argument("--model", default="mlx-community/Qwen3.5-27B-4bit")
    ap.add_argument("--weights", default=None, help="Path to mtp_weights.safetensors")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args(argv)

    import mlx_lm
    from mlx_mtp.kernels import patch_model, load_mtp, mtp_generate

    model, tokenizer = mlx_lm.load(args.model)
    patch_model(model)
    mtp_head = load_mtp(model, weights_path=args.weights)
    text = mtp_generate(
        model, tokenizer, args.prompt,
        max_tokens=args.max_tokens, mtp_head=mtp_head, verbose=True,
    )
    print(text)
    return 0


_CHAT_DEFAULT_SYSTEM = (
    "You are a helpful, knowledgeable AI assistant running locally via mlx. "
    "Be concise and direct for quick questions; go deep when the question warrants it. "
    "You have no browsing ability and no knowledge past your training cutoff."
)

_CHAT_TOOLS_ADDENDUM = (
    "\n\nYou have access to filesystem tools: ls, find, grep, read, write. "
    "Use them only when they would genuinely help — you do not need to call a tool on "
    "every message. For simple questions or conversation, just reply directly."
)

_SERVER_PATTERN = re.compile(
    # Match any of:
    #   - python -m mlx_mtp serve ...      (-m <package> form; no dot)
    #   - python -m mlx_mtp.cli serve ...
    #   - python -m mlx_mtp.server
    #   - python -m mlx_mtp proxy ...      (in-tree Claude Messages proxy)
    #   - python -m mlx_mtp.proxy ...
    #   - mlx serve ... / mlx proxy ...    (via the /opt/homebrew/bin/mlx wrapper)
    #   - python -m mlx_lm server / mlx_lm.server
    #   - legacy serve_mtp.py / mlx-qwen-mtp/server.py
    #   - llama-server / llama.cpp (llamacpp backend)
    r"(mlx_mtp\.server"
    r"|mlx_mtp\.proxy"
    r"|mlx_mtp\.cli\b.*\b(serve|proxy)\b"
    r"|\bmlx_mtp\s+(serve|proxy)\b"
    r"|\bmlx\s+(serve|proxy)\b"
    r"|mlx_lm\.server"
    r"|\bmlx_lm\s+server\b"
    r"|serve_mtp\.py"
    r"|mlx-qwen-mtp/server\.py"
    r"|\bllama-server\b"
    r"|\bllama\.cpp\b)"
)


def _find_servers() -> list[dict]:
    """Return a list of running MLX server/proxy processes.

    Primary source: ps scan matching `_SERVER_PATTERN`.
    Secondary source: union with the pidfile-tracked proxy at ~/.mlx/proxy.pid,
    so a proxy whose argv doesn't match the regex is still counted (belt-and-suspenders).
    """
    out = subprocess.run(
        ["ps", "-eo", "pid,args"], capture_output=True, text=True, check=True
    ).stdout.splitlines()[1:]

    servers: list[dict] = []
    seen_pids: set[int] = set()
    for line in out:
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_s, args = parts
        if not _SERVER_PATTERN.search(args):
            continue
        if "grep" in args:
            continue
        try:
            pid_i = int(pid_s)
        except ValueError:
            continue
        port_match = re.search(r"--port[= ](\d+)", args)
        model_match = re.search(r"--model[= ](\S+)", args) or re.search(r"\s-m\s+(\S+)", args)
        # `serve` exposes /v1/chat/completions; `proxy` exposes /v1/messages.
        # Chat/query must filter to serve only — see _resolve_server.
        kind = "proxy" if re.search(r"\bproxy\b", args) else "serve"
        # Detect backend from process args
        if re.search(r"\bllama-server\b|\bllama\.cpp\b", args):
            backend = "llamacpp"
        else:
            backend = "mlx"
        servers.append({
            "pid": pid_i,
            "port": port_match.group(1) if port_match else "?",
            "model": model_match.group(1) if model_match else "?",
            "args": args,
            "kind": kind,
            "backend": backend,
        })
        seen_pids.add(pid_i)

    # Union with pidfile-tracked proxy, if live and not already included.
    info = _read_proxy_pidfile()
    if info:
        try:
            pid_i = int(info.get("pid") or 0)
        except (TypeError, ValueError):
            pid_i = 0
        if pid_i and pid_i not in seen_pids:
            # Verify the process actually exists (pidfiles get stale).
            try:
                os.kill(pid_i, 0)
                alive = True
            except (ProcessLookupError, PermissionError, OSError):
                alive = False
            if alive:
                try:
                    args_out = subprocess.check_output(
                        ["ps", "-o", "args=", "-p", str(pid_i)], text=True
                    ).strip()
                except Exception:
                    args_out = ""
                port = info.get("port")
                servers.append({
                    "pid": pid_i,
                    "port": str(port) if port else "?",
                    "model": info.get("alias") or "?",
                    "args": args_out,
                    "kind": "proxy",
                })

    # Union with registered remotes — health-probed, no local pid.
    from urllib.parse import urlparse as _urlparse
    for rem in _read_remotes():
        url = rem.get("url", "")
        alias_r = rem.get("alias", "?")
        try:
            parsed = _urlparse(url)
            r_host = parsed.hostname or "127.0.0.1"
            r_port = parsed.port or 80
        except Exception:
            continue
        if _server_health(r_host, r_port) is not None:
            servers.append({
                "pid": -1,
                "port": str(r_port),
                "model": rem.get("model") or alias_r,
                "args": f"remote: {url}",
                "kind": rem.get("kind", "serve"),
                "backend": "remote",
                "host": r_host,
                "alias": alias_r,
            })
    return servers


def _cmd_ps(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mlx status", description="List running MLX servers")
    ap.add_argument("-v", "--verbose", action="store_true", help="show full command line")
    args = ap.parse_args(argv)

    servers = _find_servers()
    if not servers:
        print(_dim("No MLX servers running."))
        return 0

    _render_servers(servers, verbose=args.verbose)
    return 0


def _shortname_for(model: str) -> str:
    from mlx_mtp.models_registry import all_presets, by_repo
    if not model or model == "?":
        return _dim("?")
    p = by_repo(model)
    if p:
        return p.alias
    # Local path — walk up: ".../current" → parent dir
    import os as _os
    m = model.rstrip("/")
    base = _os.path.basename(m)
    if base == "current":
        base = _os.path.basename(_os.path.dirname(m))
    # Fuzzy match: alias whose repo basename or gguf path basename appears in the local path
    m_lower = m.lower()
    for preset in all_presets():
        repo_base = preset.repo.split("/")[-1].lower()
        if repo_base and repo_base in m_lower:
            return preset.alias
        if preset.path:
            path_base = _os.path.basename(_os.path.expanduser(preset.path)).lower()
            if path_base and path_base in m_lower:
                return preset.alias
    # Last-resort: decode HF cache naming `models--org--name`
    if "--" in base:
        decoded = base.replace("models--", "").replace("--", "/", 1).replace("--", "/")
        p = by_repo(decoded)
        if p:
            return p.alias
    return base


def _render_servers(servers: list[dict], verbose: bool = False) -> None:
    def _display_name(s: dict) -> str:
        if s.get("alias"):
            return s["alias"]
        return _shortname_for(s.get("model", "?"))

    def _display_pid(s: dict) -> str:
        if s.get("backend") == "remote":
            # Extract host from args "remote: <url>" or host field
            url = s.get("args", "").removeprefix("remote: ")
            return _dim(f"↗ {url}")
        return _dim(str(s["pid"]))

    rows = [(_display_name(s), str(s["port"]), s) for s in servers]
    name_w = max(len(r[0]) for r in rows)
    port_w = max(len(r[1]) for r in rows)
    for name, port, s in rows:
        print(f"  {_cyan(name.ljust(name_w))}  {_green(port.rjust(port_w))}  {_display_pid(s)}")
        if verbose:
            print(_dim(f"  {' ' * name_w}  {s['args']}"))


def _parse_server_args(args_str: str) -> dict:
    """Extract key config values from a server's command-line args."""
    flags = [
        "--model", "--port", "--host", "--draft-model", "--num-draft-tokens",
        "--prompt-cache-limit", "--max-tokens", "--temp", "--top-p",
        "--chat-template-args", "--adapter-path", "--log-level",
        "--mtp-heads", "--mtp-chain", "--mtp-conf-threshold", "--mtp-sigma-step",
    ]
    tokens = args_str.split()
    out: dict[str, str] = {}
    for i, t in enumerate(tokens):
        if t in flags and i + 1 < len(tokens):
            out[t] = tokens[i + 1]
    for bool_flag in ("--no-mtp", "--no-mtp-per-pos-bank", "--trust-remote-code", "--repl", "--socratic"):
        if bool_flag in tokens:
            out[bool_flag] = "true"
    return out


def _model_context_length(model_path: str) -> int | None:
    """Read max_position_embeddings from the model's config.json."""
    import json as _json

    candidates: list[Path] = []
    p = Path(os.path.expanduser(model_path))
    if p.exists():
        # If it's a directory, look for config.json directly or under snapshots/
        if p.is_dir():
            candidates.append(p / "config.json")
            for snap in (p / "snapshots").glob("*/") if (p / "snapshots").exists() else []:
                candidates.append(snap / "config.json")
    # HF cache fallback for repo ids
    if "/" in model_path and not p.exists():
        safe = model_path.replace("/", "--")
        cache = Path.home() / f".cache/huggingface/hub/models--{safe}/snapshots"
        if cache.exists():
            for snap in cache.iterdir():
                candidates.append(snap / "config.json")

    for c in candidates:
        try:
            data = _json.loads(c.read_text())
            for key in ("max_position_embeddings", "max_seq_len", "n_positions"):
                if key in data:
                    return int(data[key])
        except (OSError, ValueError, TypeError):
            continue
    return None


def _format_context_bar(prompt_tokens: int, ctx_window: int | None, width: int = 50) -> str:
    """Render a ctx-usage bar like `  ctx [████░░...] 3,421 / 32,768 tokens (10%)`."""
    total = ctx_window if (ctx_window and ctx_window > 0) else 32768
    unknown = not (ctx_window and ctx_window > 0)
    used = max(0, int(prompt_tokens or 0))
    frac = min(1.0, used / total) if total > 0 else 0.0
    fill_w = int(round(width * frac))
    fill_w = max(0, min(width, fill_w))
    empty_w = width - fill_w
    if frac < 0.5:
        color = _green
    elif frac < 0.8:
        color = _yellow
    else:
        color = _red
    block = "█"
    bar = color(block * fill_w) + _dim("░" * empty_w)
    pct = int(round(frac * 100))
    total_label = f"{total:,}" + ("?" if unknown else "")
    return f"  {_dim('ctx')} [{bar}]  {_bold(f'{used:,}')} / {total_label} tokens ({pct}%)"


def _server_uptime(pid: int) -> str:
    try:
        out = subprocess.check_output(["ps", "-o", "etime=", "-p", str(pid)], text=True).strip()
        return out
    except Exception:
        return "?"


def _server_health(host: str, port: int) -> dict | None:
    """Probe a server's `/health` endpoint.

    Returns parsed JSON dict on success, None otherwise. We deliberately use
    `/health` (a 1-line in-memory check) instead of `/v1/models`, because
    `/v1/models` runs `huggingface_hub.scan_cache_dir()` which can crash on
    a corrupted HF cache file — making the server look dead when it isn't.
    """
    import json as _json
    from urllib import request
    # Probe localhost even if server binds 0.0.0.0
    for h in (host, "127.0.0.1", "localhost"):
        try:
            with request.urlopen(f"http://{h}:{port}/health", timeout=2) as r:
                body = r.read().decode()
                try:
                    return _json.loads(body)
                except _json.JSONDecodeError:
                    return {"status": "ok", "raw": body}
        except Exception:
            continue
    return None


# ─────────────────────────── memory helpers ───────────────────────────
# Used by the OOM safeguard, --dry output, and `mlx memory health/heal`.

def _parse_model_memory_gb(repo_or_path: str | None) -> float | None:
    """Estimate resident memory needed for a model from its repo name.

    Parses '27B' / '70B' / '0.6B' param counts and '4bit'/'8bit'/'fp16' bit widths.
    Returns GB including ~25% overhead for KV cache + activations, or None if
    the name is unparseable.
    """
    if not repo_or_path:
        return None
    name = repo_or_path.lower()
    # Param count: "27b", "70b", "0.6b" — but NOT "4bit"
    m = re.search(r"(\d+(?:\.\d+)?)\s*b(?![a-z0-9])", name)
    if not m:
        return None
    billion = float(m.group(1))
    if "4bit" in name or "-q4" in name or "int4" in name or "_q4_" in name or "q4_k" in name:
        bits = 4
    elif "8bit" in name or "-q8" in name or "int8" in name or "_q8_" in name or "q8_k" in name:
        bits = 8
    elif "5bit" in name or "_q5_" in name or "q5_k" in name:
        bits = 5
    elif "6bit" in name or "_q6_" in name or "q6_k" in name:
        bits = 6
    elif "bf16" in name or "fp16" in name or "float16" in name:
        bits = 16
    elif "fp32" in name or "float32" in name:
        bits = 32
    else:
        bits = 16
    params_bytes = billion * 1e9 * (bits / 8)
    return params_bytes * 1.25 / 1e9  # +25% for KV cache / activations / MLX buffers


def _available_memory_gb() -> float:
    """Best-effort available memory in GB (unified on Apple Silicon)."""
    try:
        import psutil  # type: ignore
        return psutil.virtual_memory().available / 1e9
    except ImportError:
        pass
    try:
        page_size = int(subprocess.check_output(["sysctl", "-n", "hw.pagesize"], text=True).strip())
        vm = subprocess.check_output(["vm_stat"], text=True)
        free_pages = 0
        for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            m = re.search(rf"{re.escape(key)}:\s+(\d+)", vm)
            if m:
                free_pages += int(m.group(1))
        return free_pages * page_size / 1e9
    except Exception:
        return 0.0


def _total_memory_gb() -> float:
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / 1e9
    except Exception:
        return 0.0


def _rss_gb(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) / 1024 / 1024 if out else 0.0  # KB → GB
    except Exception:
        return 0.0


def _running_mlx_rss_gb() -> float:
    return sum(_rss_gb(s["pid"]) for s in _find_servers())


def _memory_snapshot(model_repo: str | None) -> dict:
    return {
        "est_gb": _parse_model_memory_gb(model_repo),
        "free_gb": _available_memory_gb(),
        "total_gb": _total_memory_gb(),
        "existing_gb": _running_mlx_rss_gb(),
    }


def _memory_guard(model_repo: str | None, alias: str) -> dict | None:
    """Return {message, hint} if launch should be blocked, else None.

    Blocks when estimated model memory > 90% of currently-available memory.
    Only fires when we can actually estimate the model size; unknown models
    are allowed through.
    """
    snap = _memory_snapshot(model_repo)
    est = snap["est_gb"]
    if est is None:
        return None
    free = snap["free_gb"]
    if free <= 0:
        return None  # couldn't read memory; don't block
    if est > free * 0.9:
        existing = snap["existing_gb"]
        if existing >= 1.0:
            hint = f"stop existing mlx servers: mlx stop --all  (currently ~{existing:.1f} GB)"
        else:
            hint = "use a smaller model (e.g. mlx serve qwen-small) or --force to override"
        return {
            "message": (
                f"[mlx] refusing to start {alias}: needs ~{est:.1f} GB but only "
                f"{free:.1f} GB free of {snap['total_gb']:.1f} GB total"
            ),
            "hint": hint,
            "snap": snap,
        }
    return None


def _cmd_log(argv: list[str]) -> int:
    """Show the server log — `mlx log [alias] [-f/--follow]`."""
    ap = argparse.ArgumentParser(prog="mlx log", description="Show a server's log")
    ap.add_argument("alias", nargs="?", help="Server alias (default: the one running)")
    ap.add_argument("-f", "--follow", action="store_true", help="Stream new lines live (tail -f)")
    ap.add_argument("-n", "--lines", type=int, default=40, help="Initial lines to show (default 40)")
    args = ap.parse_args(argv)

    # Resolve which log to read
    alias = args.alias
    if not alias:
        servers = _find_servers()
        if servers:
            alias = _shortname_for(servers[0]["model"])
        else:
            # No running server — list what logs exist
            log_dir = Path.home() / ".mlx/logs"
            if log_dir.exists():
                logs = sorted(log_dir.glob("serve-*.log"))
                if logs:
                    print(_yellow("No server running. Existing logs:"))
                    for lg in logs:
                        size = lg.stat().st_size / 1024
                        print(f"  {_cyan(lg.stem.replace('serve-', '').ljust(16))}  {_dim(f'{size:.1f} KB')}  {_dim(str(lg))}")
                    return 0
            print(_red("No servers and no logs found."), file=sys.stderr)
            return 1

    log_path = Path.home() / f".mlx/logs/serve-{alias}.log"
    if not log_path.exists():
        print(_red(f"no log at {log_path}"), file=sys.stderr)
        return 1

    # Print the initial tail
    try:
        lines = log_path.read_text().splitlines()[-args.lines:]
    except OSError as e:
        print(_red(f"read failed: {e}"), file=sys.stderr)
        return 1

    print(_bold(_yellow(f"log: {alias}")) + _dim(f"  ({log_path})"))
    print(_dim("─" * 60))
    for ln in lines:
        print(_dim(ln) if ln.startswith("mx.metal") or "deprecated" in ln.lower() else ln)

    if not args.follow:
        return 0

    # Follow mode: open at end and stream
    print(_dim("─ following ─ (Ctrl-C to stop)"))
    import time as _time
    try:
        with open(log_path) as f:
            f.seek(0, os.SEEK_END)
            while True:
                chunk = f.readline()
                if chunk:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                else:
                    _time.sleep(0.25)
    except KeyboardInterrupt:
        print()
        return 0


def _cmd_server(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mlx server", description="Show detail for one server")
    ap.add_argument("name", help="Server alias or port")
    args = ap.parse_args(argv)

    servers = _find_servers()
    target = None
    for s in servers:
        if str(s["port"]) == args.name or _shortname_for(s["model"]) == args.name:
            target = s
            break
    if target is None:
        print(_red(f"No running server matching {args.name!r}"), file=sys.stderr)
        print(_dim("List with: mlx servers"), file=sys.stderr)
        return 1

    cfg = _parse_server_args(target["args"])
    name = _shortname_for(target["model"])
    pid = target["pid"]
    port = target["port"]
    uptime = _server_uptime(pid)
    health = _server_health("127.0.0.1", int(port)) if str(port).isdigit() else None

    from mlx_mtp.models_registry import all_presets, by_repo
    preset = by_repo(target["model"])
    if preset is None:
        # Fuzzy match — server may be loaded from a local path
        m_lower = target["model"].lower()
        for p in all_presets():
            if p.repo.split("/")[-1].lower() in m_lower:
                preset = p
                break

    # RSS + phys_footprint
    rss_gb = 0.0
    try:
        rss_kb = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        if rss_kb:
            rss_gb = int(rss_kb) * 1024 / (1024 ** 3)
    except Exception:
        pass

    # Header
    print(_bold(_cyan(name)) + _dim(f"  (pid {pid}, port {port})"))
    print()

    def row(label, val, color=_green):
        if val is None or val == "":
            val = _dim("—")
        elif not isinstance(val, str):
            val = str(val)
        else:
            val = color(val)
        print(f"  {_yellow(label.ljust(18))} {val}")

    # Identity
    row("alias",    name)
    row("model",    target["model"])
    if preset:
        row("description", preset.description)
    row("uptime",   uptime)
    row("rss",      f"{rss_gb:.1f} GB")

    health_line = _green("up") + _dim(f"  ({len(health.get('data', []))} models visible)") if health else _red("down")
    row("health",   health_line)

    # Model context window (max-input) — from the model's config.json
    ctx_len = _model_context_length(target["model"])

    # Generation config
    print()
    print(_bold(_yellow("  Context")))
    row("max-input",          f"{ctx_len:,} tokens" if ctx_len else _dim("unknown"))
    row("max-output",         cfg.get("--max-tokens", "512 (default)"))
    row("cache limit",        cfg.get("--prompt-cache-limit", "50 (default)") + _dim("   (KV prompts cached across requests)"))
    print()
    print(_bold(_yellow("  Sampling")))
    row("temp",               cfg.get("--temp", "0.0 (default)"))
    row("top-p",              cfg.get("--top-p", "1.0 (default)"))
    row("tool calling",       _green("on") if "enable_tools" in cfg.get("--chat-template-args", "") else _dim("off"))

    # Speculative decoding
    print()
    print(_bold(_yellow("  Speculative decoding")))
    draft = cfg.get("--draft-model")
    if draft:
        draft_short = by_repo(draft).alias if by_repo(draft) else draft.split("/")[-1]
        row("draft model",    draft_short)
        row("draft tokens",   cfg.get("--num-draft-tokens", "3 (default)"))
    else:
        row("draft model",    _dim("off (classical spec decode disabled)"))

    if "--no-mtp" in cfg:
        row("MTP",            _dim("disabled"))
    else:
        row("MTP",            _green("on") + _dim("  (Qwen3.5 built-in head)"))
        row("MTP heads",      cfg.get("--mtp-heads", "5 (default)"))
        row("MTP chain",      cfg.get("--mtp-chain", "5 (default)"))
        row("MTP conf",       cfg.get("--mtp-conf-threshold", "0.6 (default)"))

    # Full command line
    print()
    print(_dim(f"  command: {target['args']}"))
    return 0


def _cmd_capacity(argv: list[str]) -> int:
    """`mlx capacity` — show context window capacity and memory headroom per server."""
    ap = argparse.ArgumentParser(prog="mlx capacity",
                                 description="Show context window size and memory capacity for running servers")
    ap.parse_args(argv)

    servers = _find_servers()
    free_gb, total_gb = _available_memory_gb(), _total_memory_gb()
    free_mb = free_gb * 1024

    if not servers:
        print(_dim("No MLX servers running."))
        print()
        print(_bold(_yellow("Memory")))
        used = total_gb - free_gb
        pct = int(used / total_gb * 100) if total_gb else 0
        print(f"  free={_green(f'{free_gb:.1f} GB')}  used={used:.1f} GB  total={total_gb:.1f} GB  ({pct}% used)")
        print()
        print(_dim("  Start a server with: mlx serve <alias>"))
        return 0

    print(_bold(_yellow("Context window capacity")))
    print()

    for s in servers:
        alias = _shortname_for(s["model"])
        port  = s["port"]
        rss   = _rss_gb(s["pid"])

        # Context window from model config.json
        ctx_len = _model_context_length(s["model"])

        # Effective max KV size (if the user capped it with --max-kv-size / --max-context)
        cfg = _parse_server_args(s["args"])
        kv_size_str = cfg.get("--max-kv-size")
        kv_size = int(kv_size_str) if kv_size_str and kv_size_str.isdigit() else None
        effective_ctx = kv_size or ctx_len

        # KV cache memory estimate: rough heuristic
        # Each token in KV cache ≈ 2 * num_layers * hidden_dim * dtype_bytes
        # For 27B 4bit: ~0.5 MB/token  |  8B 4bit: ~0.25 MB/token  |  70B 4bit: ~1.0 MB/token
        kb_per_tok: float | None = None
        model_lower = (s["model"] or "").lower()
        if "70b" in model_lower:
            kb_per_tok = 1024.0
        elif "27b" in model_lower:
            kb_per_tok = 512.0
        elif "13b" in model_lower or "14b" in model_lower:
            kb_per_tok = 256.0
        elif "8b" in model_lower or "7b" in model_lower:
            kb_per_tok = 192.0
        elif "3b" in model_lower or "4b" in model_lower:
            kb_per_tok = 96.0
        elif "1b" in model_lower or "0.6b" in model_lower:
            kb_per_tok = 48.0

        print(f"  {_bold(_cyan(alias))}  {_dim(f':{port}')}")
        row_w = 22

        if ctx_len:
            ctx_str = f"{ctx_len:,} tokens"
            if kv_size and kv_size < ctx_len:
                ctx_str += _dim(f"  (capped to {kv_size:,} by --max-kv-size)")
            elif kv_size and kv_size >= ctx_len:
                ctx_str += _dim(f"  (--max-kv-size={kv_size:,} ≥ model ctx, no effect)")
            print(f"    {'ctx window'.ljust(row_w)} {_green(ctx_str)}")
        else:
            print(f"    {'ctx window'.ljust(row_w)} {_dim('unknown (no config.json found)')}")

        if effective_ctx:
            bar_w = 40
            # Show how far the effective ctx goes relative to model's declared max
            ref = ctx_len or effective_ctx
            frac = min(1.0, effective_ctx / ref) if ref else 1.0
            fill = int(round(bar_w * frac))
            bar = _green("█" * fill) + _dim("░" * (bar_w - fill))
            pct = int(round(frac * 100))
            print(f"    {'effective'.ljust(row_w)} [{bar}] {effective_ctx:,} tok ({pct}% of model max)")

        print(f"    {'rss'.ljust(row_w)} {rss:.1f} GB")

        if kb_per_tok and effective_ctx:
            kv_total_gb = (effective_ctx * kb_per_tok) / (1024 * 1024)
            if free_mb > 0 and kb_per_tok > 0:
                tok_fit = int((free_mb * 1024) / kb_per_tok)  # free KB / KB-per-token
                fit_str = f"{min(tok_fit, effective_ctx):,}"
                headroom = "OK" if tok_fit >= effective_ctx else "NOT ENOUGH"
                col = _green if tok_fit >= effective_ctx else _red
                print(f"    {'KV est'.ljust(row_w)} ~{kv_total_gb:.2f} GB for full ctx")
                print(f"    {'tokens fit in free'.ljust(row_w)} {col(fit_str)} / {effective_ctx:,} ({headroom})")
                if tok_fit < effective_ctx:
                    suggested = min(tok_fit, effective_ctx)
                    suggested = (suggested // 1024) * 1024  # round down to nearest 1K
                    print(f"    {_yellow('  → run:')} mlx serve <alias> --max-context {suggested}")
        print()

    print(_bold(_yellow("Memory")))
    used = total_gb - free_gb
    pct = int(used / total_gb * 100) if total_gb else 0
    bar_w = 40
    frac = used / total_gb if total_gb else 0
    fill = int(round(bar_w * frac))
    bar = _red("█" * fill) if frac > 0.85 else (_yellow("█" * fill) if frac > 0.6 else _green("█" * fill))
    bar += _dim("░" * (bar_w - fill))
    print(f"  [{bar}]  used={used:.1f} GB / {total_gb:.1f} GB  free={_green(f'{free_gb:.1f} GB')}  ({pct}%)")
    print()
    print(_dim("  mlx serve <alias> --max-context N   set context window (maps to --max-kv-size)"))
    print(_dim("  mlx serve <alias> --ctx N           shorthand alias"))
    return 0


def _cmd_stop(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mlx stop", description="Stop running MLX servers")
    ap.add_argument("pid", nargs="?", type=int, help="specific PID to stop")
    ap.add_argument("--port", help="stop the server bound to this port")
    ap.add_argument("--all", action="store_true", help="stop every MLX server")
    ap.add_argument("-9", "--force", action="store_true", help="SIGKILL instead of SIGTERM")
    args = ap.parse_args(argv)

    servers = _find_servers()
    if not servers:
        print("No MLX servers running.")
        return 0

    if args.pid:
        targets = [s for s in servers if s["pid"] == args.pid]
    elif args.port:
        targets = [s for s in servers if s["port"] == str(args.port)]
    elif args.all:
        targets = servers
    elif len(servers) == 1:
        targets = servers
    else:
        print(f"{len(servers)} servers running — specify PID, --port, or --all:", file=sys.stderr)
        for s in servers:
            print(f"  PID {s['pid']}  port {s['port']}  {s['model']}", file=sys.stderr)
        return 2

    if not targets:
        print("No matching server.", file=sys.stderr)
        return 1

    sig = signal.SIGKILL if args.force else signal.SIGTERM
    for s in targets:
        try:
            os.kill(s["pid"], sig)
            print(f"Stopped PID {s['pid']} (port {s['port']})")
        except ProcessLookupError:
            print(f"PID {s['pid']} already gone")
        except PermissionError:
            print(f"PID {s['pid']}: permission denied", file=sys.stderr)
    return 0


def _cmd_opts(argv: list[str]) -> int:
    from mlx_mtp.optimizations import all_optimizations, by_name, by_tag

    ap = argparse.ArgumentParser(prog="mlx optimizations", description="List custom optimizations")
    ap.add_argument("name", nargs="?", help="show full detail for one optimization")
    ap.add_argument("--tag", help="filter by tag (kernel, speculative, adaptive, experimental, ...)")
    ap.add_argument("-v", "--verbose", action="store_true", help="show caveats + location inline")
    args = ap.parse_args(argv)

    if args.name:
        o = by_name(args.name)
        if o is None:
            print(f"Unknown optimization: {args.name!r}", file=sys.stderr)
            print(f"Available: {', '.join(x.name for x in all_optimizations())}", file=sys.stderr)
            return 1
        print(f"{_bold(_cyan(o.name))}  —  {o.tagline}")
        print()
        print(f"  {_yellow('What:     ')} {o.description}")
        print(f"  {_yellow('Use case: ')} {o.use_case}")
        if o.caveats:
            print(f"  {_yellow('Caveats:  ')} {o.caveats}")
        print(f"  {_yellow('Speedup:  ')} {_green(o.speedup)}")
        print(f"  {_yellow('Flag:     ')} {o.flag or _dim('(always on)')}")
        print(f"  {_yellow('Location: ')} {_dim(o.location)}")
        print(f"  {_yellow('Tags:     ')} {_magenta(', '.join(o.tags))}")
        return 0

    opts = by_tag(args.tag) if args.tag else all_optimizations()
    if not opts:
        print(_dim(f"No optimizations matched tag {args.tag!r}"))
        return 0

    # Group by primary tag (first tag in the list)
    groups: dict[str, list] = {}
    for o in opts:
        key = o.tags[0] if o.tags else "other"
        groups.setdefault(key, []).append(o)

    name_w = max(len(o.name) for o in opts)
    for group, items in groups.items():
        print(_bold(_yellow(group)))
        for o in items:
            print(f"  {_cyan(o.name.ljust(name_w))}  {o.tagline}")
            if args.verbose:
                print(f"  {' ' * name_w}  {_dim('flag:')} {o.flag or _dim('(always on)')}")
                print(f"  {' ' * name_w}  {_dim('loc: ')} {_dim(o.location)}")
        print()
    print(_dim("Use `mlx optimizations <name>` for full detail. Use `mlx optimizations --tag <tag>` to filter."))
    return 0


def _cmd_models(argv: list[str]) -> int:
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(prog="mlx models", description="List locally cached models")
    ap.add_argument("--cache", default=str(Path.home() / ".cache/huggingface/hub"),
                    help="HuggingFace cache directory")
    ap.add_argument("--all", action="store_true", help="include whisper/TTS/embed models")
    ap.add_argument("-v", "--verbose", action="store_true", help="show disk size")
    args = ap.parse_args(argv)

    cache = Path(args.cache)
    if not cache.exists():
        print(f"No HF cache at {cache}", file=sys.stderr)
        return 1

    from mlx_mtp.models_registry import by_repo

    rows = []
    seen_real: set[str] = set()
    for d in sorted(cache.iterdir()):
        # Dedupe by resolved path — skip symlinks to already-seen directories
        try:
            real = str(d.resolve())
        except OSError:
            real = str(d)
        if real in seen_real:
            continue
        seen_real.add(real)

        if d.name.startswith("models--"):
            full = d.name[len("models--"):].replace("--", "/", 1).replace("--", "/")
        elif d.is_dir() and (d / "snapshots").exists():
            # Non-standard layout (e.g. Llama-3.3-70B-Instruct-4bit) — try to
            # promote to a registered alias before falling back to local group
            full = d.name
        else:
            continue
        # Filter non-LLM models unless --all
        if not args.all and any(s in full.lower() for s in ("whisper", "tts", "embed", "kokoro")):
            continue
        preset = by_repo(full)
        if preset is None and "/" not in full:
            # Non-standard cache layout: try matching against `<org>/<name>` for known orgs
            for candidate in (f"mlx-community/{full}", f"huihui-ai/{full}"):
                preset = by_repo(candidate)
                if preset is not None:
                    full = candidate  # promote to full repo id for display
                    break
        short = preset.alias if preset else (full.split("/", 1)[1] if "/" in full else full)
        size = ""
        if args.verbose:
            try:
                total = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                size = f"{total / 1e9:.1f} GB"
            except OSError:
                size = "?"
        rows.append((short, full, size))

    if not rows:
        print(_dim("No models found."))
        return 0

    # Group by org (text before the /)
    groups: dict[str, list] = {}
    for short, full, size in rows:
        org = full.split("/", 1)[0] if "/" in full else "local"
        groups.setdefault(org, []).append((short, full, size))

    short_w = max(len(r[0]) for r in rows)
    full_w = max(len(r[1]) for r in rows)
    header = f"  {_bold('SHORT'.ljust(short_w))}  {_bold('FULL'.ljust(full_w))}"
    if args.verbose:
        header += f"  {_bold('SIZE')}"
    print(header)
    for org, items in groups.items():
        print(_bold(_yellow(org)))
        for short, full, size in items:
            line = f"  {_cyan(short.ljust(short_w))}  {_dim(full.ljust(full_w))}"
            if args.verbose:
                line += f"  {_green(size)}"
            print(line)
    return 0


def _autostart_server(alias: str, timeout_s: int = 120) -> bool:
    """Spawn `mlx serve <alias>` as a detached background process and wait for health."""
    from mlx_mtp.models_registry import by_alias
    if by_alias(alias) is None:
        print(_red(f"{alias!r} is not a known preset alias"), file=sys.stderr)
        return False

    log_path = Path(os.path.expanduser(f"~/.mlx/logs/serve-{alias}.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print(_yellow(f"[mlx] no server running — starting {alias} in background"))
    print(_dim(f"       logs: {log_path}"))

    mlx_bin = sys.argv[0] if sys.argv and "mlx" in sys.argv[0] else "mlx"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [mlx_bin, "serve", alias],
            stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    # Phase markers to look for in the log
    _PHASES = [
        ("downloading",         "downloading weights from HuggingFace"),
        ("loading ",            "loading weights into memory"),
        ("patch_model applied", "compiling fused kernels (V5 mx.compile)"),
        ("MTP bank ready",      "MTP head bank ready, warming up"),
        ("MTP warmup done",     "MTP warmup done, starting HTTP server"),
        ("Starting httpd",      "HTTP server starting"),
    ]

    def _current_phase() -> str:
        try:
            text = log_path.read_text()
        except OSError:
            return f"{alias} loading"
        phase = f"{alias} loading"
        for marker, label in _PHASES:
            if marker in text:
                phase = f"{alias}: {label}"
        return phase

    import time as _time
    deadline = _time.time() + timeout_s
    spinner = _Spinner(_dim(f"{alias} loading (first launch may take 30-60s)"))
    spinner.start()
    last_phase = ""
    try:
        while _time.time() < deadline:
            if proc.poll() is not None:
                spinner.stop()
                print(_red(f"serve process exited early (code {proc.returncode})"), file=sys.stderr)
                print(_dim(f"  tail of log ({log_path}):"), file=sys.stderr)
                try:
                    tail = log_path.read_text().splitlines()[-10:]
                    for ln in tail:
                        print(_dim(f"    {ln}"), file=sys.stderr)
                except OSError:
                    pass
                return False
            t = _resolve_server(alias)
            if t is not None and _server_health(*t) is not None:
                spinner.stop()
                print(_green(f"[mlx] {alias} ready on port {t[1]}"))
                return True
            # Update spinner label with current phase
            ph = _current_phase()
            if ph != last_phase:
                spinner.set_label(_dim(ph))
                last_phase = ph
            _time.sleep(0.5)
    finally:
        spinner.stop()

    print(_red(f"timeout waiting for {alias} to come up"), file=sys.stderr)
    return False


def _resolve_server(alias_or_port: str | None, *, kind: str = "serve") -> tuple[str, int] | None:
    """Find a running server. Returns (host, port) or None.

    `kind` filters by server type: "serve" (default) for /v1/chat/completions
    endpoints, "proxy" for the Claude /v1/messages proxy.

    Each candidate is health-probed before return — a stale ps entry for a
    dead server (e.g. an old socat forwarder sitting on the port) will NOT
    be returned. This prevents the proxy from being pointed at a black hole.
    """
    all_servers = _find_servers()
    servers = [s for s in all_servers if s.get("kind", "serve") == kind]
    if not servers:
        return None

    def _healthy(s: dict) -> tuple[str, int] | None:
        host = s.get("host", "127.0.0.1")
        try:
            port = int(s["port"])
        except (TypeError, ValueError, KeyError):
            return None
        if _server_health(host, port) is None:
            return None
        return (host, port)

    def _matches(s: dict, name: str) -> bool:
        # Explicit alias field (remotes, pidfile proxy) takes priority.
        if s.get("alias") and s["alias"] == name:
            return True
        return _shortname_for(s.get("model", "")) == name

    if alias_or_port and alias_or_port.isdigit():
        for s in servers:
            if s["port"] == alias_or_port:
                return _healthy(s)
        return None

    if alias_or_port:
        for s in servers:
            if _matches(s, alias_or_port):
                t = _healthy(s)
                if t is not None:
                    return t
        return None

    # No hint — first healthy server
    for s in servers:
        t = _healthy(s)
        if t is not None:
            return t
    return None


def _http_chat(host: str, port: int, messages: list[dict], *, max_tokens: int = 1024,
               mtp: bool = False, tools: list | None = None) -> dict:
    import json as _json
    from urllib import request

    endpoint = "/v1/mtp/chat/completions" if mtp else "/v1/chat/completions"
    payload: dict = {"messages": messages, "max_tokens": max_tokens}
    if tools is not None:
        payload["tools"] = tools
    body = _json.dumps(payload).encode()
    req = request.Request(f"http://{host}:{port}{endpoint}", data=body,
                          headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=600) as resp:
        return _json.loads(resp.read().decode())


def _prewarm_cache(host: str, port: int, system: str) -> None:
    """Seed the server KV cache with the system prompt prefix before the first real turn."""
    import json as _json
    from urllib import request as _req
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": "ready"}]
    body = _json.dumps({"messages": msgs, "max_tokens": 1}).encode()
    req = _req.Request(f"http://{host}:{port}/v1/chat/completions",
                       data=body, headers={"Content-Type": "application/json"})
    try:
        with _req.urlopen(req, timeout=30):
            pass
    except Exception:
        pass


def _read_user_input() -> str | None:
    """Read one line of user input, joining multi-line pastes into a single message."""
    import select as _sel
    try:
        line = input("you: ")
    except EOFError:
        return None
    except KeyboardInterrupt:
        raise
    # Drain any additional buffered lines (multi-line paste on Unix/macOS)
    extra: list[str] = []
    try:
        while True:
            ready, _, _ = _sel.select([sys.stdin], [], [], 0.04)
            if not ready:
                break
            more = sys.stdin.readline()
            if not more:
                break
            extra.append(more.rstrip("\n"))
    except Exception:
        pass
    return (line + "\n" + "\n".join(extra)) if extra else line


def _cmd_chat(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mlx chat", description="Interactive chat against a running server")
    ap.add_argument("alias", nargs="?", help="Server alias or port (default: first running server)")
    ap.add_argument("--context", help="Named context block (mlx context list) or path to a file. Multiple names separated by commas to compose.")
    ap.add_argument("--system", help="System message (overrides --context)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-context", type=int, default=None,
                    help="Truncate conversation history to stay under this many tokens (approximate)")
    ap.add_argument("--mtp", action="store_true", help="Use /v1/mtp/chat/completions endpoint")
    ap.add_argument("--tools", action="store_true", help="Send built-in tools to the model (opt-in; off by default)")
    args = ap.parse_args(argv)

    target = _resolve_server(args.alias)
    if target is None:
        # Auto-start: launch a server for the requested alias (or the default) and wait.
        from mlx_mtp import default_model as _dm
        launch_alias = args.alias if (args.alias and not args.alias.isdigit()) else _dm.get()
        if not _autostart_server(launch_alias):
            return 1
        target = _resolve_server(launch_alias)
        if target is None:
            print(_red(f"server for {launch_alias!r} failed to come up"), file=sys.stderr)
            return 1
    host, port = target

    # Resolve the model's shortname for the assistant prefix
    servers = _find_servers()
    model_name = args.alias or "mlx"
    model_full = ""
    for s in servers:
        if str(s["port"]) == str(port):
            model_name = _shortname_for(s["model"])
            model_full = s["model"]
            break
    ctx_window = _model_context_length(model_full) if model_full else None

    from mlx_mtp import context as _ctx

    # ── Assemble system prompt, tracking every source for display ─────────────
    # ctx_sources: list of (label, path_or_None, char_count) — shown on startup
    ctx_sources: list[tuple[str, str, int]] = []
    system_parts: list[str] = []

    # 1. Precontext — always first if it exists
    precontext = _ctx.get_precontext()
    if precontext:
        system_parts.append(precontext)
        ctx_sources.append(("precontext", str(_ctx.precontext_path()), len(precontext)))

    # 2. Named context from --context flag (overrides default; stacks on precontext)
    if args.system:
        system_parts.append(args.system)
        ctx_sources.append(("--system", "(inline)", len(args.system)))
    elif args.context:
        names = [n.strip() for n in args.context.split(",") if n.strip()]
        for name in names:
            body = _ctx.read_context(name)
            if body is not None:
                src_path = _ctx.resolve_context_source(name)
                system_parts.append(body)
                ctx_sources.append((name, str(src_path) if src_path else "(found)", len(body)))
            else:
                # Fall back to treating it as a file path
                try:
                    body = open(name).read()
                    system_parts.append(body)
                    ctx_sources.append((name, name, len(body)))
                except OSError as e:
                    print(_red(f"--context {name!r}: context not found and not a readable file"), file=sys.stderr)
                    print(_dim(f"  available contexts: {', '.join(p.stem for p in _ctx.list_contexts())}"),
                          file=sys.stderr)
                    print(_dim(f"  error: {e}"), file=sys.stderr)
                    return 1
    else:
        # Auto-inject: user default → bundled manifest fallback
        default_ctx = _ctx.get_default()
        if not default_ctx:
            for _fallback in ("manifest",):
                if _ctx.read_context(_fallback) is not None:
                    default_ctx = _fallback
                    break
        if default_ctx:
            body = _ctx.read_context(default_ctx)
            if body:
                src_path = _ctx.resolve_context_source(default_ctx)
                system_parts.append(body)
                ctx_sources.append((
                    f"{default_ctx} (default)" if _ctx.get_default() else f"{default_ctx} (bundled fallback)",
                    str(src_path) if src_path else "(found)",
                    len(body),
                ))

    # 3. Mind protocols/doctrines — appended silently (internal)
    mind_block = _mind_context_block()
    if mind_block:
        system_parts.append(mind_block)

    # 4. Final fallback: built-in identity string
    if not system_parts:
        system_parts.append(_CHAT_DEFAULT_SYSTEM)
        ctx_sources.append(("built-in", "(default identity)", len(_CHAT_DEFAULT_SYSTEM)))

    system = "\n\n---\n\n".join(system_parts)

    # Tools addendum
    if args.tools:
        system = system + _CHAT_TOOLS_ADDENDUM

    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})

    # ── Header + context source report ────────────────────────────────────────
    model_display = model_name.capitalize() if model_name else "MLX"
    header = _bold(_cyan(model_display))
    if ctx_sources:
        labels = [s[0] for s in ctx_sources if s[0] not in ("built-in",)]
        if labels:
            header += _dim(f"  [{', '.join(labels)}]")
    if args.mtp:
        header += _dim("  [mtp]")
    if _server_health(host, port) is None:
        header += "  " + _red("[health: down]")
    print(header)

    # Show each context source so the user can verify injection
    if ctx_sources:
        path_w = max(len(s[1]) for s in ctx_sources)
        for label, path, chars in ctx_sources:
            print(f"  {_dim('↳')} {_cyan(label.ljust(22))}  {_dim(path.ljust(path_w))}  {_dim(f'{chars:,} chars')}")
    print(_dim(f"  system total: {len(system):,} chars"))
    print(_dim("Type 'exit' or Ctrl-D to quit.  '/clear' reset.  '/save FILE' save.  '/context show' reprint."))

    try:
        import readline  # noqa: F401 — enables line editing / history
    except ImportError:
        pass

    # Prewarm the KV cache with the system prompt before the first user turn.
    if system:
        with _Spinner(_dim("warming cache...")):
            _prewarm_cache(host, port, system)

    while True:
        try:
            user = _read_user_input()
            if user is None:
                print()
                break
        except KeyboardInterrupt:
            print()
            break
        user = user.strip()
        if not user:
            continue
        if user.lower() in ("exit", "quit"):
            break
        if user == "/clear":
            messages = [messages[0]] if messages and messages[0]["role"] == "system" else []
            print(_dim("[history cleared]"))
            continue
        if user in ("/context", "/context show", "/ctx"):
            if ctx_sources:
                path_w = max(len(s[1]) for s in ctx_sources)
                for label, path, chars in ctx_sources:
                    print(f"  {_dim('↳')} {_cyan(label.ljust(22))}  {_dim(path.ljust(path_w))}  {_dim(f'{chars:,} chars')}")
            print(_dim(f"  system total: {len(system):,} chars"))
            if system:
                preview = system[:300].replace("\n", " ")
                print(_dim(f"  preview: {preview}{'…' if len(system) > 300 else ''}"))
            continue
        if user.startswith("/save "):
            path = user[len("/save "):].strip()
            try:
                with open(path, "w") as f:
                    for m in messages:
                        f.write(f"{m['role'].upper()}: {m['content']}\n\n")
                print(_dim(f"[saved {len(messages)} messages to {path}]"))
            except OSError as e:
                print(_red(f"save failed: {e}"), file=sys.stderr)
            continue

        messages.append({"role": "user", "content": user})
        import time as _time
        _t0 = _time.perf_counter()
        resp = None
        last_err = None
        # Auto-recover: on connection-reset or transient error, retry once after a brief wait.
        # On timeout, re-probe the server and retry if still alive.
        from mlx_mtp.fn_tools import openai_specs as _tool_specs
        tools_payload = _tool_specs() if args.tools else None
        for attempt in (1, 2):
            with _Spinner(_dim(f"{model_name} is thinking")) as _sp:
                try:
                    resp = _http_chat(host, port, messages,
                                      max_tokens=args.max_tokens, mtp=args.mtp,
                                      tools=tools_payload)
                    break
                except Exception as e:
                    last_err = e
            if attempt == 1:
                # Verify the server is still responsive before retrying
                if _server_health(host, port) is None:
                    print(_red(f"server at :{port} stopped responding — no auto-retry"), file=sys.stderr)
                    break
                print(_dim(f"request failed ({type(last_err).__name__}) — retrying..."), file=sys.stderr)
                _time.sleep(0.5)
        _elapsed = _time.perf_counter() - _t0
        if resp is None:
            print(_red(f"request failed: {last_err}"), file=sys.stderr)
            messages.pop()
            continue

        text = resp["choices"][0]["message"]["content"]
        usage = resp.get("usage", {})
        tps = usage.get("tokens_per_second") or usage.get("x_tps") or resp.get("x_tps")
        prompt_tok = usage.get("prompt_tokens")
        completion_tok = usage.get("completion_tokens")
        # Fallback: compute tps from wall clock + completion token count
        if not tps and completion_tok and _elapsed > 0:
            tps = completion_tok / _elapsed
        cached = usage.get("prompt_tokens_cached") or usage.get("cached_tokens") or usage.get("cache_hits")

        print(_bold(_yellow(f"{model_display}:")) + text)

        # Stats line: tps · tokens · cache
        parts: list[str] = []
        if tps:
            parts.append(_green(f"{tps:.1f} tok/s"))
        if prompt_tok is not None or completion_tok is not None:
            parts.append(_cyan(f"{prompt_tok or 0}→{completion_tok or 0} tok"))
        if cached is not None:
            parts.append(_magenta(f"cache: {cached}/{prompt_tok or 0} hit"))
        elif prompt_tok is not None and len(messages) > 2:
            # Inferred reuse: if we're past the first turn, the prefix overlap is likely cached
            parts.append(_dim(f"cache: {max(0, prompt_tok - len(text.split())):d}+ reused"))
        if parts:
            print(_dim("  ") + _dim(" · ").join(parts))
        if prompt_tok is not None:
            print(_format_context_bar(prompt_tok, ctx_window))
        messages.append({"role": "assistant", "content": text})
    return 0


# ─────────────────────────── mlx develop ─────────────────────────────────
# Self-development suite. Defaults to llama (most reliable for code work right
# now). Bare `mlx develop` shows the overview and auto-starts the server if
# needed. Sub-commands and prompts get sensible defaults so the human doesn't
# have to babysit flags while the model does the work.

DEVELOP_DEFAULT_MODEL = "llama"
DEVELOP_MAX_TOKENS = 2048
DEVELOP_MAX_TOOL_ITERS = 8

DEVELOP_SYSTEM_PROMPT = (
    "You are mlx-develop, a self-improvement assistant for the mlx_mtp project.\n\n"
    "IMPORTANT: Answer directly from your knowledge whenever possible. "
    "Only call a tool when you genuinely need external information you don't already have "
    "(file contents, git history, runtime state) or when explicitly asked to perform an operation. "
    "For questions about concepts, code patterns, or analysis you can do from memory — just answer.\n\n"
    "Tools available (use sparingly):\n"
    "  explore        — orient: top-level structure, recent commits\n"
    "  explain        — read code with line-range context\n"
    "  suggest        — review a file with git blame history\n"
    "  debug          — gather symbol and grep evidence for a symptom\n"
    "  commit         — save work on the safety branch\n"
    "  tasks          — manage your persistent task list\n"
    "  discourse      — query a running local model directly; inject a persona\n"
    "  converse       — structured two-persona dialogue on a topic\n"
    "  shannon        — information-theoretic analysis: signal/noise, entropy, MDL\n"
    "  minds          — load a brilliant mind's identity as system context\n"
    "  context_sync   — diff/patch/append context files against live codebase state\n\n"
    "All file paths must stay inside the project root. "
    "Be concise. When the task is done, reply with a one-paragraph summary."
)


def _mind_context_block() -> str:
    """Return mind namespaces (protocols, doctrines, contexts) as a single injected block."""
    from mlx_mtp.fn_tools.develop.mind import VALID_NAMESPACES, _ROOTS, _TEXT_SUFFIXES
    inject_ns = ("protocols", "doctrines", "contexts")
    parts: list[str] = []
    seen: set[str] = set()
    for ns in inject_ns:
        for root in _ROOTS:
            ns_dir = root / ns
            if not ns_dir.exists():
                continue
            for f in sorted(ns_dir.rglob("*")):
                if not f.is_file() or f.name.startswith(".") or f.suffix not in _TEXT_SUFFIXES:
                    continue
                rel = str(f.relative_to(ns_dir))
                if rel in seen:
                    continue
                seen.add(rel)
                try:
                    parts.append(f.read_text(encoding="utf-8", errors="replace"))
                except OSError:
                    pass
    if not parts:
        return ""
    return "\n\n---\n\n".join(parts)


def _build_develop_system_prompt(stale_warnings: list[str] | None = None) -> str:
    """Build the develop system prompt, optionally appending a staleness notice."""
    prompt = DEVELOP_SYSTEM_PROMPT
    mind_block = _mind_context_block()
    if mind_block:
        prompt += "\n\n---\n\n" + mind_block
    if stale_warnings:
        prompt += (
            "\n\nCONTEXT STALENESS DETECTED — the following docs/context files have "
            "tables that don't match the live codebase:\n"
            + "\n".join(f"  ⚠ {w}" for w in stale_warnings)
            + "\nUse the context_sync tool (mode='diff') to inspect, then 'patch' to fix."
        )
    return prompt


def _develop_target(model: str, *, autostart: bool) -> tuple[str, int] | None:
    """Resolve the develop server, optionally starting it. Returns (host, port)."""
    target = _resolve_server(model)
    if target is not None:
        return target
    if not autostart:
        return None
    if not _autostart_server(model):
        return None
    return _resolve_server(model)


def _develop_overview(model: str, *, autostart: bool) -> int:
    """Print the develop suite overview and (optionally) ensure the server is up."""
    from mlx_mtp.fn_tools.develop import develop_tools, load_session
    from mlx_mtp.models_registry import by_alias

    preset = by_alias(model)
    repo = preset.repo if preset else "?"
    target = _develop_target(model, autostart=autostart)
    server_line = (
        _green(f"{model} on :{target[1]}  (✓ healthy)") if target
        else _yellow(f"not running") + _dim("  (run `mlx develop` to start)")
    )

    tools = develop_tools()
    tool_names = ", ".join(t.name for t in tools)
    sess = load_session()
    branch_line = (
        _green(sess["branch"]) + _dim(f"  (from {sess.get('original_branch','?')})")
        if sess.get("branch") else _dim("none  (created on first chat/one-shot)")
    )

    try:
        from mlx_mtp.fn_tools.develop import quick_staleness_check
        stale_warnings = quick_staleness_check()
    except Exception:
        stale_warnings = []

    print(_bold(_yellow("mlx develop — self-development suite")))
    print()
    print(_bold("Status"))
    print(f"  {_cyan('server')}     {server_line}")
    print(f"  {_cyan('model')}      {model}  {_dim(f'({repo})')}")
    print(f"  {_cyan('toolkit')}    {len(tools)} tools: {tool_names}")
    print(f"  {_cyan('branch')}     {branch_line}")
    for w in stale_warnings:
        print(f"  {_cyan('context')}    {_yellow('⚠')} stale: {w}")
    print()
    print(_bold("Commands"))
    print(f"  {_cyan('mlx develop')}                      Show this overview (auto-starts server)")
    print(f"  {_cyan('mlx develop status')}               Status only — never starts a server")
    print(f"  {_cyan('mlx develop chat')}                 Interactive chat with toolkit")
    one_shot_label = _cyan('mlx develop "<prompt>"')
    print(f"  {one_shot_label}           One-shot dispatch with toolkit")
    print(f"  {_cyan('mlx develop toolkit')}              List develop tools")
    print(f"  {_cyan('mlx develop toolkit <name>')}       Show one tool's schema")
    print(f"  {_cyan('mlx develop reset')}                Return to original branch (keeps safety branch)")
    print()
    print(_bold("Interface"))
    print(f"  {_cyan('chat')}      REPL (default)")
    print(f"  {_dim('tui')}       {_dim('— planned, not implemented')}")
    print()
    print(_bold("Defaults"))
    print(f"  {_cyan('--model')}        {model}")
    print(f"  {_cyan('--max-tokens')}   {DEVELOP_MAX_TOKENS}")
    print(f"  {_cyan('--max-iters')}    {DEVELOP_MAX_TOOL_ITERS}  {_dim('(tool-call loop cap)')}")
    return 0 if target is not None or not autostart else 1


def _develop_toolkit(argv: list[str]) -> int:
    """`mlx develop toolkit [name]` — list develop tools or show one."""
    from mlx_mtp.fn_tools.develop import develop_tools, develop_by_name, develop_openai_specs
    if not argv:
        tools = develop_tools()
        print(_bold(_yellow(f"develop toolkit ({len(tools)} tools):")))
        name_w = max((len(t.name) for t in tools), default=4)
        for t in tools:
            desc = (t.description or "").splitlines()[0] if t.description else ""
            print(f"  {_cyan(t.name.ljust(name_w))}  {_dim(desc)}")
        print()
        print(_dim("  show schema:  mlx develop toolkit <name>"))
        return 0
    name = argv[0]
    t = develop_by_name(name)
    if t is None:
        print(_red(f"unknown develop tool: {name!r}"), file=sys.stderr)
        return 1
    import json as _json
    spec = next((s for s in develop_openai_specs() if s.get("function", {}).get("name") == name), None)
    print(_bold(_yellow(f"develop tool: {name}")))
    print(_dim(t.description or ""))
    print()
    print(_dim("  schema:"))
    print(_json.dumps(spec, indent=2) if spec else _dim("  (no schema)"))
    return 0


def _develop_call_tool(name: str, args: dict) -> dict:
    """Run a develop tool and return a serializable result dict, even on error."""
    from mlx_mtp.fn_tools.develop import call_develop_tool
    try:
        return call_develop_tool(name, args or {})
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def _develop_dispatch(host: str, port: int, model_alias: str, prompt: str,
                      *, max_tokens: int = DEVELOP_MAX_TOKENS,
                      max_iters: int = DEVELOP_MAX_TOOL_ITERS,
                      messages: list[dict] | None = None) -> list[dict]:
    """Run the develop tool-call loop. Returns updated message history."""
    import json as _json
    from urllib import request
    from mlx_mtp.fn_tools.develop import develop_openai_specs

    msgs: list[dict] = list(messages) if messages else [
        {"role": "system", "content": DEVELOP_SYSTEM_PROMPT},
    ]
    msgs.append({"role": "user", "content": prompt})
    tools = develop_openai_specs()

    for iteration in range(max_iters):
        body = _json.dumps({
            "messages": msgs, "max_tokens": max_tokens, "tools": tools,
        }).encode()
        req = request.Request(
            f"http://{host}:{port}/v1/chat/completions",
            data=body, headers={"Content-Type": "application/json"},
        )
        with _Spinner(_dim(f"{model_alias} thinking (iter {iteration + 1}/{max_iters})")):
            try:
                with request.urlopen(req, timeout=600) as resp:
                    payload = _json.loads(resp.read().decode())
            except Exception as e:
                print(_red(f"[develop] request failed: {e}"), file=sys.stderr)
                return msgs

        choice = payload.get("choices", [{}])[0]
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []

        # Always record the assistant turn (with tool_calls if any)
        recorded: dict = {"role": "assistant", "content": content}
        if tool_calls:
            recorded["tool_calls"] = tool_calls
        msgs.append(recorded)

        if content:
            print(_bold(_yellow(f"{model_alias}: ")) + content)

        if not tool_calls:
            return msgs

        # Execute each tool call and append the results.
        for tc in tool_calls:
            fn = tc.get("function", {})
            tname = fn.get("name", "?")
            try:
                targs = _json.loads(fn.get("arguments") or "{}")
            except _json.JSONDecodeError:
                targs = {}
            print(f"  {_cyan('→ tool')}  {_bold(tname)}({_dim(_json.dumps(targs)[:80])})")
            result = _develop_call_tool(tname, targs)
            result_str = _json.dumps(result)
            if "error" in result:
                print(f"  {_red('  ! ')}{_dim(result_str[:200])}")
            else:
                print(f"  {_dim('  ← ')}{_dim(result_str[:200])}")
            msgs.append({
                "role": "tool",
                "tool_call_id": tc.get("id", ""),
                "name": tname,
                "content": result_str,
            })

    print(_yellow(f"[develop] reached max_iters={max_iters} — stopping"), file=sys.stderr)
    return msgs


def _develop_chat(model: str, argv: list[str]) -> int:
    """Interactive chat REPL with the develop toolkit."""
    target = _develop_target(model, autostart=True)
    if target is None:
        print(_red(f"[develop] could not start {model}"), file=sys.stderr)
        return 1
    host, port = target
    print(_bold(_yellow(f"mlx develop chat ({model} on :{port})")))
    print(_dim("  toolkit auto-applied. Empty input or Ctrl-D to exit."))

    try:
        from mlx_mtp.fn_tools.develop import quick_staleness_check
        stale_warnings = quick_staleness_check()
    except Exception:
        stale_warnings = []

    if stale_warnings:
        print(_yellow("  ⚠ stale context:") + " " + ", ".join(stale_warnings))

    msgs: list[dict] = [{"role": "system", "content": _build_develop_system_prompt(stale_warnings)}]
    while True:
        try:
            line = input(_cyan("you> "))
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        prompt = line.strip()
        if not prompt:
            return 0
        msgs = _develop_dispatch(host, port, model, prompt, messages=msgs)


def _develop_reset() -> int:
    """`mlx develop reset` — return to the original branch, leave safety branch intact."""
    from mlx_mtp.fn_tools.develop import (
        load_session, clear_session, git_current_branch, _git,
    )
    sess = load_session()
    branch = sess.get("branch")
    original = sess.get("original_branch")
    if not branch:
        print(_dim("no active develop session"))
        return 0
    print(_bold(_yellow("mlx develop reset")))
    print(f"  {_cyan('safety branch')}  {branch}  {_dim('(preserved — use `git branch -D` to delete)')}")
    print(f"  {_cyan('original')}       {original or '?'}")
    cur = git_current_branch()
    if original and cur != original:
        r = _git("checkout", original)
        if r.returncode != 0:
            print(_red(f"  checkout failed: {r.stderr.strip()}"), file=sys.stderr)
            return 1
        print(_green(f"  → switched to {original}"))
    else:
        print(_dim(f"  already on {cur!r}"))
    clear_session()
    return 0


def _develop_safety_preflight(argv: list[str]) -> int | None:
    """Refuse if dirty without --accept-dirty; create+switch to a safety branch.

    Returns None on success (or irrelevant), or an int exit code on refusal.
    """
    from mlx_mtp.fn_tools.develop import (
        git_is_dirty, ensure_safety_branch, git_current_branch,
    )

    accept_dirty = "--accept-dirty" in argv
    if accept_dirty:
        argv[:] = [a for a in argv if a != "--accept-dirty"]

    dirty, status = git_is_dirty()
    cur = git_current_branch()
    on_safety = cur.startswith("mlx-develop/")

    if dirty and not on_safety and not accept_dirty:
        print(_red("[develop] refusing to start: working tree is dirty"))
        print(_dim("  commit, stash, or pass --accept-dirty to proceed"))
        print()
        print(_dim(status.rstrip()))
        return 1

    sess = ensure_safety_branch()
    if "error" in sess:
        print(_red(f"[develop] {sess['error']}"), file=sys.stderr)
        return 1
    print(_dim(f"[develop] safety branch: {sess.get('branch')}  (from {sess.get('original_branch','?')})"))
    return None


def _cmd_develop(argv: list[str]) -> int:
    """`mlx develop` — self-development suite."""
    if argv and argv[0] in ("-h", "--help"):
        return _develop_overview(DEVELOP_DEFAULT_MODEL, autostart=False)
    if not argv:
        return _develop_overview(DEVELOP_DEFAULT_MODEL, autostart=True)

    sub = argv[0]
    if sub == "status":
        return _develop_overview(DEVELOP_DEFAULT_MODEL, autostart=False)
    if sub == "toolkit":
        return _develop_toolkit(argv[1:])
    if sub == "reset":
        return _develop_reset()
    if sub == "chat":
        rc = _develop_safety_preflight(argv)
        if rc is not None:
            return rc
        return _develop_chat(DEVELOP_DEFAULT_MODEL, argv[1:])

    # Anything else → treat the entire argv as a one-shot prompt
    rc = _develop_safety_preflight(argv)
    if rc is not None:
        return rc
    target = _develop_target(DEVELOP_DEFAULT_MODEL, autostart=True)
    if target is None:
        print(_red(f"[develop] could not start {DEVELOP_DEFAULT_MODEL}"), file=sys.stderr)
        return 1
    host, port = target
    prompt = " ".join(argv)
    print(_bold(_yellow(f"mlx develop ({DEVELOP_DEFAULT_MODEL} on :{port})")))
    _develop_dispatch(host, port, DEVELOP_DEFAULT_MODEL, prompt)
    return 0


# ─────────────────────────── mlx code ─────────────────────────────────────
# Orchestration: bring up llama serve + qwen serve + Claude-format proxy
# (backed by llama), then launch a Claude Code instance pointed at the proxy.
# Implemented in 3 parts; this is Part 1 — readiness check only.

CODE_PROXY_PORT = 8888
CODE_SERVES = ("llama", "qwen")
CODE_PROXY_BACKEND = "llama"


def _claude_bin() -> str | None:
    """Return path to the `claude` CLI if installed, else None."""
    import shutil
    return shutil.which("claude")


def _code_readiness() -> dict:
    """Snapshot what's needed to launch `mlx code`. No side effects."""
    from mlx_mtp.models_registry import by_alias
    proxy_info = _read_proxy_pidfile()
    proxy_alive = False
    if proxy_info:
        try:
            os.kill(proxy_info["pid"], 0)
            proxy_alive = (
                proxy_info.get("port") is not None
                and _server_health("127.0.0.1", proxy_info["port"]) is not None
            )
        except OSError:
            proxy_alive = False

    serves = {}
    for alias in CODE_SERVES:
        target = _resolve_server(alias, kind="serve")
        serves[alias] = {
            "running": target is not None,
            "port": target[1] if target else None,
            "preset": by_alias(alias),
        }

    # Memory estimate: sum of any pieces NOT already running.
    from mlx_mtp.cli import _parse_model_memory_gb  # self-import is fine
    est_to_load_gb = 0.0
    for alias, info in serves.items():
        if not info["running"] and info["preset"]:
            est_to_load_gb += _parse_model_memory_gb(info["preset"].repo) or 0
    if not proxy_alive:
        proxy_preset = by_alias(CODE_PROXY_BACKEND)
        if proxy_preset:
            est_to_load_gb += _parse_model_memory_gb(proxy_preset.repo) or 0

    return {
        "proxy": {
            "alive": proxy_alive,
            "port": proxy_info.get("port") if proxy_info else CODE_PROXY_PORT,
            "alias": proxy_info.get("alias") if proxy_info else None,
            "want_backend": CODE_PROXY_BACKEND,
            "want_port": CODE_PROXY_PORT,
        },
        "serves": serves,
        "claude": {"path": _claude_bin()},
        "est_to_load_gb": est_to_load_gb,
        "free_gb": _available_memory_gb(),
        "total_gb": _total_memory_gb(),
    }


def _print_readiness(r: dict) -> None:
    """Render the readiness snapshot."""
    def _ok(b: bool) -> str:
        return _green("✓") if b else _red("✗")

    print(_bold(_yellow("mlx code — orchestration plan")))
    print()

    proxy = r["proxy"]
    proxy_status = (
        _green(f"✓ alive  ({proxy['alias']} on :{proxy['port']})") if proxy["alive"]
        else _yellow(f"✗ start needed  (will run {proxy['want_backend']} on :{proxy['want_port']})")
    )
    print(f"  {_cyan('proxy')}     {proxy_status}")

    for alias, info in r["serves"].items():
        label = "serve:" + alias
        if info["running"]:
            port = info["port"]
            ok_msg = f"✓ alive  (port {port})"
            print(f"  {_cyan(label)}  {_green(ok_msg)}")
        else:
            repo = info["preset"].repo if info["preset"] else "?"
            est = _parse_model_memory_gb(repo) or 0
            meta = f"({repo}, ~{est:.1f} GB)"
            print(f"  {_cyan(label)}  {_yellow('✗ start needed')}  {_dim(meta)}")

    cb = r["claude"]["path"]
    print(f"  {_cyan('claude')}    " + (_green(f"✓ {cb}") if cb else
          _red("✗ not in PATH") + _dim("  install: npm i -g @anthropic-ai/claude-code")))

    print()
    print(_bold("Memory"))
    headroom = r["free_gb"] - r["est_to_load_gb"]
    line = (f"  to load: ~{r['est_to_load_gb']:.1f} GB  |  free: {r['free_gb']:.1f} GB  "
            f"|  total: {r['total_gb']:.1f} GB  |  headroom after: ")
    if headroom < 5:
        line += _red(f"{headroom:+.1f} GB")
    elif headroom < 15:
        line += _yellow(f"{headroom:+.1f} GB")
    else:
        line += _green(f"{headroom:+.1f} GB")
    print(line)

    if r["est_to_load_gb"] == 0 and proxy["alive"] and cb:
        print()
        print(_green("  all set — `mlx code` would hand off to claude immediately."))


def _code_stop(argv: list[str]) -> int:
    """`mlx code stop [--all]` — tear down the orchestration."""
    ap = argparse.ArgumentParser(prog="mlx code stop",
                                 description="Stop the Claude proxy (and optionally the serves)")
    ap.add_argument("--all", action="store_true",
                    help="also stop llama and qwen serves (frees model memory)")
    args = ap.parse_args(argv)

    free_before = _available_memory_gb()
    proxy_rc = _proxy_action("stop")

    serve_count = 0
    if args.all:
        for alias in CODE_SERVES:
            target = _resolve_server(alias, kind="serve")
            if target is None:
                continue
            for s in _find_servers():
                if (s.get("kind") == "serve"
                        and str(s["port"]) == str(target[1])):
                    try:
                        os.kill(s["pid"], signal.SIGTERM)
                        print(_green(f"stopped serve:{alias}")
                              + _dim(f"  (pid {s['pid']}, port {s['port']})"))
                        serve_count += 1
                    except ProcessLookupError:
                        pass
                    except PermissionError:
                        print(_red(f"  pid {s['pid']}: permission denied"), file=sys.stderr)
                    break

    import time as _time
    _time.sleep(1.0)
    free_after = _available_memory_gb()
    delta = free_after - free_before
    print(_dim(f"  free: {free_before:.1f} → ") + _bold(f"{free_after:.1f}") + _dim(" GB ")
          + (_green(f"(+{delta:.1f})") if delta > 0 else _dim(f"({delta:+.1f})")))
    if not args.all:
        print(_dim("  (serves still loaded — use `mlx code stop --all` to free model memory)"))
    return 0 if proxy_rc == 0 else 1


def _ensure_serve(alias: str) -> tuple[str, int] | None:
    """Return (host, port) for an alias's serve; autostart if needed."""
    target = _resolve_server(alias, kind="serve")
    if target:
        return target
    if not _autostart_server(alias):
        return None
    return _resolve_server(alias, kind="serve")


def _ensure_proxy_backed_by(alias: str, port: int) -> bool:
    """Ensure a proxy is running on `port` backed by `alias`'s serve.

    Restarts the proxy if it's pointing at the wrong backend.
    """
    info = _read_proxy_pidfile()
    if info:
        try:
            os.kill(info["pid"], 0)
            alive = True
        except OSError:
            alive = False
        # Verify backend by querying the proxy's root endpoint.
        backend_ok = False
        if alive and info.get("port"):
            from urllib import request as _req
            import json as _json
            try:
                with _req.urlopen(f"http://127.0.0.1:{info['port']}/", timeout=2) as r:
                    body = _json.loads(r.read().decode())
                    target = _resolve_server(alias, kind="serve")
                    want = f"http://{target[0]}:{target[1]}" if target else None
                    backend_ok = want and body.get("backend") == want
            except Exception:
                backend_ok = False
        if alive and backend_ok and info.get("port") == port:
            return True
        if alive:
            print(_dim(f"  proxy backed by wrong target — restarting..."))
            _proxy_action("stop")
            import time as _time
            _time.sleep(0.5)

    target = _resolve_server(alias, kind="serve")
    if not target:
        return False
    rc = _cmd_proxy([alias, "--port", str(port)])
    return rc == 0


def _cmd_code(argv: list[str]) -> int:
    """`mlx code` — bring up serves + proxy and launch Claude Code."""
    # Subcommand: `mlx code stop` tears the orchestration back down.
    if argv and argv[0] == "stop":
        return _code_stop(argv[1:])

    ap = argparse.ArgumentParser(
        prog="mlx code",
        description="Orchestrate llama+qwen serves, Claude reverse-proxy, and launch claude",
        epilog=(
            "Pass-through args after `--` go to claude:\n"
            "  mlx code -- --resume\n"
            "  mlx code -- 'fix the bug in src/foo.py'\n\n"
            "Tear down:\n"
            "  mlx code stop          # stop proxy only (keeps serves loaded)\n"
            "  mlx code stop --all    # stop proxy AND llama/qwen serves\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--dry", action="store_true",
                    help="Show readiness plan without spawning anything")
    ap.add_argument("--status", action="store_true", help="Same as --dry")
    ap.add_argument("--no-claude", action="store_true",
                    help="Bring up serves+proxy but do NOT exec claude (just print env)")
    args, passthrough = ap.parse_known_args(argv)
    # Strip leading `--` separator if present.
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]

    r = _code_readiness()
    _print_readiness(r)

    if args.dry or args.status:
        return 0

    print()
    # ─── Part 2: bring up missing pieces ─────────────────────────────────
    for alias in CODE_SERVES:
        info = r["serves"][alias]
        if info["running"]:
            continue
        print(_yellow(f"[mlx code] starting serve:{alias}..."))
        if _ensure_serve(alias) is None:
            print(_red(f"  failed to start serve:{alias}"), file=sys.stderr)
            return 1

    print(_yellow(f"[mlx code] ensuring proxy → {CODE_PROXY_BACKEND} on :{CODE_PROXY_PORT}..."))
    if not _ensure_proxy_backed_by(CODE_PROXY_BACKEND, CODE_PROXY_PORT):
        print(_red("  proxy setup failed"), file=sys.stderr)
        return 1

    # ─── Part 3: hand off to claude ──────────────────────────────────────
    claude = _claude_bin()
    if not claude:
        print(_red("claude CLI not in PATH"), file=sys.stderr)
        print(_dim("  install: npm i -g @anthropic-ai/claude-code"), file=sys.stderr)
        return 1

    base_url = f"http://127.0.0.1:{CODE_PROXY_PORT}"
    env = {
        **os.environ,
        "ANTHROPIC_BASE_URL": base_url,
        # Claude Code requires SOMETHING here. Proxy ignores the value.
        "ANTHROPIC_AUTH_TOKEN": os.environ.get("ANTHROPIC_AUTH_TOKEN", "mlx-local"),
    }

    if args.no_claude:
        print(_green(f"[mlx code] ready"))
        print(_dim(f"  ANTHROPIC_BASE_URL={base_url}"))
        print(_dim(f"  claude  {' '.join(passthrough)}"))
        return 0

    print(_green(f"[mlx code] handing off to claude") + _dim(f"  (proxy → {CODE_PROXY_BACKEND}, {base_url})"))
    print()
    os.execvpe(claude, [claude] + passthrough, env)
    return 0  # unreached


def _cmd_query(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mlx query", description="One-shot query against a running server")
    ap.add_argument("alias", nargs="?", help="Server alias or port (default: first running server)")
    ap.add_argument("prompt", nargs="*", help="Prompt (words joined with spaces). If omitted, read stdin.")
    ap.add_argument("--system", help="System message")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--mtp", action="store_true", help="Use /v1/mtp/chat/completions endpoint")
    ap.add_argument("--json", action="store_true", help="Emit raw JSON response")
    ap.add_argument("--tools", action="store_true", help="Send built-in tools to the model (opt-in; off by default)")
    args = ap.parse_args(argv)

    target = _resolve_server(args.alias)
    if target is None:
        msg = f"No running mlx serve" + (f" for {args.alias!r}" if args.alias else "")
        print(_red(msg), file=sys.stderr)
        return 1
    host, port = target

    if args.prompt:
        prompt_text = " ".join(args.prompt)
    elif not sys.stdin.isatty():
        prompt_text = sys.stdin.read().strip()
    else:
        print(_red("No prompt given. Pass as argument or pipe to stdin."), file=sys.stderr)
        return 2

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt_text})

    import time as _time
    resp = None
    last_err = None
    model_label = _shortname_for(next((s["model"] for s in _find_servers() if str(s["port"]) == str(port)), "")) or "mlx"
    from mlx_mtp.fn_tools import openai_specs as _tool_specs
    tools_payload = _tool_specs() if args.tools else None
    for attempt in (1, 2):
        with _Spinner(_dim(f"{model_label} is thinking")):
            try:
                resp = _http_chat(host, port, messages,
                                  max_tokens=args.max_tokens, mtp=args.mtp,
                                  tools=tools_payload)
                break
            except Exception as e:
                last_err = e
        if attempt == 1:
            if _server_health(host, port) is None:
                break
            print(_dim(f"request failed ({type(last_err).__name__}) — retrying..."), file=sys.stderr)
            _time.sleep(0.5)
    if resp is None:
        print(_red(f"request failed: {last_err}"), file=sys.stderr)
        return 1

    if args.json:
        import json as _json
        print(_json.dumps(resp, indent=2))
    else:
        print(resp["choices"][0]["message"]["content"])
    return 0


def _cmd_memory(argv: list[str]) -> int:
    # Subcommand dispatch: `mlx memory health` / `mlx memory heal` / `mlx memory inspect`.
    if argv and argv[0] == "health":
        return _cmd_memory_health(argv[1:])
    if argv and argv[0] == "heal":
        return _cmd_memory_heal(argv[1:])
    if argv and argv[0] == "inspect":
        return _cmd_memory_inspect(argv[1:])

    ap = argparse.ArgumentParser(prog="mlx memory", description="Show memory usage")
    ap.add_argument("--width", type=int, default=50, help="Bar width in characters")
    args = ap.parse_args(argv)

    try:
        total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    except Exception as e:
        print(_red(f"Could not read hw.memsize: {e}"), file=sys.stderr)
        return 1

    # vm_stat gives the authoritative system-wide breakdown
    wired = active = inactive = compressed = free = 0
    page_size = 16384
    try:
        vm = subprocess.check_output(["vm_stat"], text=True)
        for line in vm.splitlines():
            if "page size of" in line:
                m = re.search(r"(\d+)", line)
                if m:
                    page_size = int(m.group(1))
                continue
            m = re.match(r"([A-Za-z ]+):\s+(\d+)", line)
            if not m:
                continue
            key, val = m.group(1).strip(), int(m.group(2)) * page_size
            if key == "Pages wired down":
                wired = val
            elif key == "Pages active":
                active = val
            elif key == "Pages inactive":
                inactive = val
            elif key in ("Pages occupied by compressor",):
                compressed = val
            elif key in ("Pages free", "Pages speculative"):
                free += val
    except Exception:
        pass

    # Per-server RSS (honest, stable) — Metal GPU allocations are NOT per-process addressable,
    # they go into system-wide wired memory. So show RSS + a wired-memory line.
    servers = _find_servers()
    mlx_rss = 0
    per_server = []
    if servers:
        for s in servers:
            try:
                out = subprocess.check_output(
                    ["ps", "-o", "rss=", "-p", str(s["pid"])], text=True
                ).strip()
                rss = int(out) * 1024 if out else 0
            except Exception:
                rss = 0
            mlx_rss += rss
            per_server.append((s, rss))

    other_used = max(0, active + inactive - mlx_rss)

    def _gb(n): return n / (1024 ** 3)

    # Bar: MLX RSS | Other active/inactive | Wired (incl. Metal) | Compressed | Free
    w = args.width
    segs = [
        ("mlx",   mlx_rss,    _cyan),
        ("other", other_used, _yellow),
        ("wired", wired,      _magenta),
        ("comp",  compressed, _blue),
        ("free",  free,       _dim),
    ]
    # Allocate proportional widths, ensuring they sum to exactly w
    widths = [round(w * b / total) for _, b, _ in segs]
    diff = w - sum(widths)
    widths[-1] += diff  # fold remainder into free
    if widths[-1] < 0:
        widths[-1] = 0

    block = "█"
    bar = "".join(color(block * bw) for (_, _, color), bw in zip(segs, widths))

    print(_bold(_yellow("Memory")) + _dim(f"  (total {_gb(total):.1f} GB)"))
    print(f"  [{bar}]")
    print(
        f"  {_cyan('■ MLX RSS')}  {_bold(f'{_gb(mlx_rss):5.1f} GB')}  "
        f"{_yellow('■ Other')}  {_bold(f'{_gb(other_used):5.1f} GB')}  "
        f"{_magenta('■ Wired')}  {_bold(f'{_gb(wired):5.1f} GB')}  "
        f"{_blue('■ Comp')}  {_bold(f'{_gb(compressed):5.1f} GB')}  "
        f"{_dim('■ Free')}  {_bold(f'{_gb(free):5.1f} GB')}"
    )
    print(_dim("  (MLX Metal GPU buffers live in Wired — not per-process addressable on Apple Silicon)"))

    if per_server:
        print()
        print(_dim("  Per server (RSS — CPU-resident pages only):"))
        name_w = max(len(_shortname_for(s["model"])) for s, _ in per_server)
        for s, rss in per_server:
            name = _shortname_for(s["model"])
            pid = s["pid"]
            port = s["port"]
            meta = _dim(f"pid={pid} port={port}")
            print(f"    {_cyan(name.ljust(name_w))}  {_bold(f'{_gb(rss):5.1f} GB')}  {meta}")

    print()
    print(_dim("  Subcommands:"))
    print(f"    {_cyan('mlx memory health')}   {_dim('— check pressure, zombies, duplicate loads')}")
    print(f"    {_cyan('mlx memory heal')}     {_dim('— stop zombies / stuck CLI / duplicate servers')}")
    print(f"    {_cyan('mlx memory inspect')}  {_dim('— top python processes hiding in Other')}")
    return 0


def _cmd_memory_inspect(argv: list[str]) -> int:
    """`mlx memory inspect` — break down what's in the "Other" bucket.

    Lists the top python processes by RSS that are NOT already counted as
    mlx_rss (i.e., not matched by `_find_servers()`), so users can see what's
    hiding in the "Other" category from `mlx memory`.
    """
    ap = argparse.ArgumentParser(
        prog="mlx memory inspect",
        description="Top python processes not counted as MLX servers",
    )
    ap.add_argument("--top", type=int, default=10, help="Number of processes to show (default 10)")
    ap.add_argument("--all", action="store_true", help="Include non-python processes too")
    args = ap.parse_args(argv)

    mlx_pids = {s["pid"] for s in _find_servers()}

    try:
        raw = subprocess.check_output(
            ["ps", "-eo", "pid,rss,args"], text=True
        ).splitlines()[1:]
    except Exception as e:
        print(_red(f"ps failed: {e}"), file=sys.stderr)
        return 1

    rows: list[tuple[int, int, str]] = []
    for line in raw:
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        try:
            pid = int(parts[0])
            rss_kb = int(parts[1])
        except ValueError:
            continue
        cmd = parts[2]
        if pid in mlx_pids:
            continue
        if not args.all:
            # Filter to python-ish processes (where MLX weights would hide).
            low = cmd.lower()
            if ("python" not in low
                    and "mlx" not in low
                    and "/venv/" not in low):
                continue
        rows.append((pid, rss_kb, cmd))

    rows.sort(key=lambda r: r[1], reverse=True)
    rows = rows[: max(1, args.top)]

    def _gb(n_bytes: float) -> float:
        return n_bytes / (1024 ** 3)

    print(_bold(_yellow("Memory inspect")) + _dim(
        "  (top non-MLX processes — these show up in 'Other')"
    ))
    if not rows:
        print(_dim("  (no matching processes)"))
        return 0

    total_other = sum(r[1] * 1024 for r in rows)
    print(_dim(f"  shown: {len(rows)}   combined RSS: {_gb(total_other):.1f} GB"))
    print()
    print(f"  {_dim('PID'.rjust(7))}  {_dim('RSS'.rjust(8))}  {_dim('CMD')}")
    for pid, rss_kb, cmd in rows:
        rss_bytes = rss_kb * 1024
        cmd_disp = cmd if len(cmd) <= 100 else cmd[:97] + "..."
        print(
            f"  {str(pid).rjust(7)}  "
            f"{_bold(f'{_gb(rss_bytes):5.1f} GB')}  "
            f"{cmd_disp}"
        )
    print()
    print(_dim("  Tip: --all to include non-python processes, --top N to change count"))
    return 0


def _swap_used_gb() -> float:
    """macOS swap used in GB (from sysctl vm.swapusage)."""
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
        m = re.search(r"used\s*=\s*([\d.]+)M", out)
        if m:
            return float(m.group(1)) / 1024
    except Exception:
        pass
    return 0.0


def _memory_pressure() -> str:
    """Return 'normal' / 'warn' / 'critical' based on free mem + swap."""
    free = _available_memory_gb()
    total = _total_memory_gb()
    if total <= 0:
        return "unknown"
    pct_free = free / total
    swap = _swap_used_gb()
    if swap > 2.0 or pct_free < 0.08:
        return "critical"
    if swap > 0.5 or pct_free < 0.18:
        return "warn"
    return "normal"


def _audit_servers() -> list[dict]:
    """For each running MLX server, probe /health; flag zombies.

    Returns list of {pid, port, model, alias, healthy, rss_gb}.
    """
    out = []
    servers = _find_servers()
    # Group by (model, port) to detect duplicates downstream.
    for s in servers:
        port_s = s["port"]
        try:
            port = int(port_s)
        except (TypeError, ValueError):
            port = None
        alias = _shortname_for(s["model"])
        healthy = False
        if port is not None:
            healthy = _server_health("127.0.0.1", port) is not None
        out.append({
            "pid": s["pid"],
            "port": port,
            "port_str": port_s,
            "model": s["model"],
            "alias": alias,
            "healthy": healthy,
            "rss_gb": _rss_gb(s["pid"]),
        })
    return out


def _cmd_memory_health(argv: list[str]) -> int:
    """`mlx memory health` — one-shot assessment of memory state."""
    ap = argparse.ArgumentParser(prog="mlx memory health", description="Memory health check")
    ap.parse_args(argv)

    total = _total_memory_gb()
    free = _available_memory_gb()
    swap = _swap_used_gb()
    pressure = _memory_pressure()
    audit = _audit_servers()

    issues: list[str] = []
    zombies = [a for a in audit if not a["healthy"]]
    for z in zombies:
        issues.append(
            f"zombie server: pid {z['pid']} ({z['alias']}) on port {z['port_str']} "
            f"not responding to /health"
        )
    # Duplicate model loads
    alias_count: dict[str, int] = {}
    for a in audit:
        alias_count[a["alias"]] = alias_count.get(a["alias"], 0) + 1
    for alias, n in alias_count.items():
        if n > 1:
            issues.append(f"{alias} loaded {n}x — redundant memory usage")
    if swap > 0.5:
        issues.append(f"swap in use: {swap:.1f} GB — system under memory pressure")

    tag = {
        "normal":   _green("healthy"),
        "warn":     _yellow("tight"),
        "critical": _red("critical"),
        "unknown":  _dim("unknown"),
    }[pressure]
    print(_bold(_yellow("mlx memory health:")) + " " + tag)
    print(f"  free:   {_bold(f'{free:.1f}')} GB of {total:.1f} GB "
          + _dim(f"({100 * free / total:.0f}% free)" if total > 0 else ""))
    if swap > 0:
        print(f"  swap:   {_bold(f'{swap:.1f}')} GB used")
    mlx_total_rss = sum(a["rss_gb"] for a in audit)
    if audit:
        print(f"  mlx:    {_bold(f'{mlx_total_rss:.1f}')} GB across {len(audit)} server(s)")
        for a in audit:
            status = _green("ok") if a["healthy"] else _red("DEAD")
            rss = a["rss_gb"]
            print(f"    {status}  {_cyan(a['alias'].ljust(12))} "
                  f"{_dim('pid=' + str(a['pid']).ljust(6))} "
                  f"{_dim('port=' + str(a['port_str']).ljust(5))} "
                  f"{_bold(f'{rss:5.1f} GB')}")
    else:
        print(_dim("  mlx:    no servers running"))
    if issues:
        print()
        print(_yellow("issues:"))
        for msg in issues:
            print(f"  {_red('!')} {msg}")
        print()
        print(_dim("  try:  mlx memory heal"))
    # Exit code mirrors pressure for scripting.
    return 0 if pressure == "normal" and not issues else 1


def _cmd_memory_heal(argv: list[str]) -> int:
    """`mlx memory heal` — stop unhealthy/duplicate MLX servers."""
    ap = argparse.ArgumentParser(prog="mlx memory heal",
                                 description="Stop zombie or duplicate MLX servers to free memory")
    ap.add_argument("--all", action="store_true",
                    help="also stop healthy servers (aggressive; frees all MLX memory)")
    ap.add_argument("-9", "--kill", action="store_true", help="SIGKILL instead of SIGTERM")
    ap.add_argument("--dry", action="store_true", help="show what would be stopped without acting")
    args = ap.parse_args(argv)

    audit = _audit_servers()
    if not audit:
        print(_dim("no mlx servers running — nothing to heal."))
        return 0

    # Classify what to stop.
    to_stop: list[tuple[dict, str]] = []  # (record, reason)
    if args.all:
        for a in audit:
            to_stop.append((a, "--all"))
    else:
        # Stuck CLI wrappers (no --port → not a real server, just a foreground
        # `mlx serve` frozen in its wait loop). These happen when a prior launch
        # timed out and the CLI was orphaned. Always safe to kill.
        for a in audit:
            if a["port"] is None:
                to_stop.append((a, "stuck CLI (no listening port)"))
        # Zombies — processes with a port but not answering /health.
        for a in audit:
            if a["port"] is not None and not a["healthy"]:
                to_stop.append((a, "zombie (no /health response)"))
        # Duplicate aliases — keep the lowest pid, stop the rest.
        by_alias: dict[str, list[dict]] = {}
        for a in audit:
            if a["port"] is not None and a["healthy"]:
                by_alias.setdefault(a["alias"], []).append(a)
        for alias, group in by_alias.items():
            if len(group) > 1:
                group_sorted = sorted(group, key=lambda x: x["pid"])
                keeper = group_sorted[0]
                for dup in group_sorted[1:]:
                    to_stop.append((dup, f"duplicate of pid {keeper['pid']}"))

    free_before = _available_memory_gb()

    if not to_stop:
        print(_green("already healthy — nothing to stop."))
        print(_dim(f"  free: {free_before:.1f} GB"))
        return 0

    print(_bold(_yellow("heal plan:")))
    for rec, reason in to_stop:
        pid = rec["pid"]
        port = rec["port_str"]
        rss = rec["rss_gb"]
        meta = f"pid={pid} port={port}"
        paren = f"({reason})"
        print(f"  {_red('stop')}  {_cyan(rec['alias'].ljust(12))} "
              f"{_dim(meta)}  "
              f"{_bold(f'{rss:.1f} GB')}  "
              f"{_dim(paren)}")
    if args.dry:
        print(_dim("  (--dry: no action taken)"))
        return 0

    sig = signal.SIGKILL if args.kill else signal.SIGTERM
    stopped = 0
    for rec, _reason in to_stop:
        try:
            os.kill(rec["pid"], sig)
            stopped += 1
        except ProcessLookupError:
            print(_dim(f"  pid {rec['pid']} already gone"))
        except PermissionError:
            print(_red(f"  pid {rec['pid']}: permission denied"), file=sys.stderr)

    # Give the OS a moment to reclaim, then report delta.
    import time as _time
    _time.sleep(1.0)
    free_after = _available_memory_gb()
    freed = free_after - free_before
    print()
    print(_green(f"stopped {stopped} server(s)"))
    print(f"  free: {free_before:.1f} → {_bold(f'{free_after:.1f}')} GB "
          + (_green(f"(+{freed:.1f})") if freed > 0 else _dim(f"({freed:+.1f})")))
    return 0


def _cmd_tools(argv: list[str]) -> int:
    from mlx_mtp.fn_tools import all_tools, by_name, call_tool

    # Short form: `mlx tools NAME schema` — dump just that tool's JSONSchema
    if len(argv) >= 2 and argv[1] == "schema":
        import json as _json
        t = by_name(argv[0])
        if t is None:
            print(_red(f"Unknown tool: {argv[0]!r}"), file=sys.stderr)
            return 1
        print(_json.dumps(t.openai_spec(), indent=2))
        return 0

    ap = argparse.ArgumentParser(prog="mlx tools", description="LLM-callable function tools")
    ap.add_argument("name", nargs="?", help="Show detail for one tool, or run it with --run")
    ap.add_argument("--schema", action="store_true", help="Print OpenAI tools JSON array (all tools)")
    ap.add_argument("--run", action="store_true", help="Invoke the named tool (pass args as --key=val)")
    args, extra = ap.parse_known_args(argv)

    if args.schema:
        import json as _json
        from mlx_mtp.fn_tools import openai_specs
        print(_json.dumps(openai_specs(), indent=2))
        return 0

    if args.run and args.name:
        kwargs: dict = {}
        for a in extra:
            if not a.startswith("--"):
                continue
            k, _, v = a[2:].partition("=")
            if v.lower() in ("true", "false"):
                kwargs[k] = v.lower() == "true"
            elif v.isdigit():
                kwargs[k] = int(v)
            else:
                kwargs[k] = v
        import json as _json
        result = call_tool(args.name, kwargs)
        print(_json.dumps(result, indent=2))
        return 0

    if args.name:
        t = by_name(args.name)
        if t is None:
            print(_red(f"Unknown tool: {args.name!r}"), file=sys.stderr)
            return 1
        print(f"{_bold(_cyan(t.name))}  —  {t.description}")
        print()
        print(_yellow("Parameters:"))
        for pname, pdef in t.parameters.get("properties", {}).items():
            required = pname in t.parameters.get("required", [])
            tag = _red("required") if required else _dim(f"default: {pdef.get('default', '—')}")
            print(f"  {_green(pname)} ({pdef.get('type', '?')}) — {pdef.get('description', '')}  [{tag}]")
        print()
        print(_dim(f"Run:   mlx tools {t.name} --run --key=value ..."))
        print(_dim(f"JSON:  mlx tools --schema"))
        return 0

    tools = all_tools()
    print(_bold(_yellow("LLM-callable tools")))
    w = max(len(t.name) for t in tools)
    for t in tools:
        params = ", ".join(t.parameters.get("required", [])) or _dim("no required args")
        print(f"  {_cyan(t.name.ljust(w))}  {t.description}")
        print(f"  {' ' * w}  {_dim('args:')} {params}")
    print()
    print(_dim("  Detail:  mlx tools <name>"))
    print(_dim("  Run:     mlx tools <name> --run --path=/tmp"))
    print(_dim("  Schema:  mlx tools --schema   # feed this to a client as the `tools` array"))
    print()
    print(_bold(_yellow("Create, edit, or remove your own tools:")) + f"  {_cyan('mlx tool')} {_dim('(add / edit / inspect / remove / schema)')}")
    return 0


_TOOL_SCHEMA_DOC = """\
Tool file format  (~/.mlx/tools/<name>.py)
==========================================

Each user tool is a Python file that defines a module-level TOOL object.
Loaded automatically — just drop the file in ~/.mlx/tools/ and run `mlx tools`.

  from mlx_mtp.fn_tools import Tool

  def _handler(path: str, recursive: bool = False) -> dict:
      # Do the work. Return a JSON-serializable dict.
      return {"ok": True, "path": path}

  TOOL = Tool(
      name="my_tool",                          # what the model calls it
      description="One-line pitch to the model.",
      parameters={
          "type": "object",                    # always "object"
          "properties": {
              "path":      {"type": "string",  "description": "..."},
              "recursive": {"type": "boolean", "description": "...", "default": False},
          },
          "required": ["path"],
      },
      handler=_handler,
  )

JSONSchema types the model supports: string, integer, number, boolean, array, object.
Parameters must be JSON-serializable; your handler receives them as kwargs.

Commands:
  mlx tool schema          Print this reference.
  mlx tool list            List all tools (built-in + user).
  mlx tool add NAME        Scaffold ~/.mlx/tools/NAME.py from template.
  mlx tool inspect NAME    Show schema + metadata for one tool.
  mlx tool edit NAME       Open ~/.mlx/tools/NAME.py in $EDITOR (built-ins are read-only).
  mlx tool remove NAME     Delete ~/.mlx/tools/NAME.py.
  mlx tool run NAME --k=v  Invoke the tool locally.
"""


def _tool_build_wizard(argv: list[str]) -> int:
    """Interactive wizard. Optionally LLM-assisted when a server is running."""
    from mlx_mtp.fn_tools import USER_TOOL_DIR, by_name, user_tool_path

    def ask(prompt: str, *, default: str = "", required: bool = False) -> str:
        hint = f" {_dim(f'[{default}]')}" if default else ""
        while True:
            try:
                val = input(f"  {_green(prompt)}{hint}: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return ""
            if not val:
                val = default
            if val or not required:
                return val
            print(_red("  required."))

    print(_bold(_yellow("mlx tool build")) + " — design a new tool")
    print(_dim("Answer a few prompts, then we generate & save a scaffold. Ctrl-C to abort."))
    print()

    # 1. Name
    while True:
        name = ask("name (snake_case)", required=True)
        if not name:
            return 130
        if not re.match(r"^[a-z][a-z0-9_]*$", name):
            print(_red("  name must be snake_case (a-z, 0-9, _), start with a letter"))
            continue
        if by_name(name):
            print(_red(f"  {name!r} already exists"))
            continue
        break

    # 2. Description
    description = ask("one-line description", required=True)
    if not description:
        return 130

    # 3. Behavior
    behavior = ask("what does it do? (free-form, ok to be brief)")

    # 4. Parameters
    print()
    print(_yellow("  Parameters") + _dim(" (blank name to finish)"))
    params: list[dict] = []
    while True:
        pname = ask(f"  [{len(params) + 1}] param name")
        if not pname:
            break
        if not re.match(r"^[a-z_][a-z0-9_]*$", pname):
            print(_red("  bad identifier"))
            continue
        ptype = ask("      type (string/integer/number/boolean/array/object)", default="string")
        if ptype not in ("string", "integer", "number", "boolean", "array", "object"):
            print(_red("  unknown type, using string")); ptype = "string"
        pdesc = ask("      description")
        prequired = ask("      required? (y/N)", default="n").lower().startswith("y")
        pdefault = None
        if not prequired:
            pd = ask("      default (blank = none)")
            if pd:
                if ptype == "integer":
                    try: pdefault = int(pd)
                    except ValueError: pdefault = pd
                elif ptype == "number":
                    try: pdefault = float(pd)
                    except ValueError: pdefault = pd
                elif ptype == "boolean":
                    pdefault = pd.lower().startswith("t") or pd == "1"
                else:
                    pdefault = pd
        params.append({"name": pname, "type": ptype, "description": pdesc,
                       "required": prequired, "default": pdefault})

    if not params:
        print(_yellow("  (no params declared — tool takes no arguments)"))

    # 5. LLM assist?
    llm_code = None
    servers = _find_servers()
    if servers and behavior:
        use_llm = ask("use running server to draft handler body? (Y/n)", default="y")
        if use_llm.lower().startswith("y"):
            host, port = "127.0.0.1", int(servers[0]["port"])
            model_name = _shortname_for(servers[0]["model"])
            def _param_line(p):
                tag = "required" if p["required"] else f"default={p['default']!r}"
                return f"  - {p['name']} ({p['type']}): {p['description']} [{tag}]"
            params_desc = "\n".join(_param_line(p) for p in params) or "  (no parameters)"
            prompt = (
                "You are writing a Python function body for an LLM-callable tool. "
                "Emit ONLY the body of the function (lines after `def _handler(...):`). "
                "Do not include the def signature, imports, or explanations. "
                "Return a JSON-serializable dict. Keep it under 25 lines.\n\n"
                f"Tool: {name}\n"
                f"Purpose: {description}\n"
                f"Behavior: {behavior}\n"
                f"Parameters:\n{params_desc}\n"
            )
            print()
            print(_dim(f"  asking {model_name}..."))
            try:
                with _Spinner(_dim(f"{model_name} drafting")):
                    resp = _http_chat(host, port, [{"role": "user", "content": prompt}],
                                      max_tokens=512)
                llm_code = resp["choices"][0]["message"]["content"]
                # Strip code fences if the model added them
                m = re.search(r"```(?:python)?\s*\n(.*?)```", llm_code, re.DOTALL)
                if m:
                    llm_code = m.group(1)
                llm_code = llm_code.strip()
            except Exception as e:
                print(_red(f"  LLM draft failed: {e}"))
                llm_code = None

    # 6. Render the tool file
    def py_repr(v):
        return repr(v)

    sig_parts = []
    for p in params:
        type_py = {"string": "str", "integer": "int", "number": "float",
                   "boolean": "bool", "array": "list", "object": "dict"}.get(p["type"], "str")
        if p["required"]:
            sig_parts.append(f"{p['name']}: {type_py}")
        else:
            sig_parts.append(f"{p['name']}: {type_py} = {py_repr(p['default'])}")
    signature = ", ".join(sig_parts) if sig_parts else ""

    body = llm_code if llm_code else (
        f"    # TODO: implement {name}\n"
        f"    return {{\n"
        f"        \"ok\": True,\n"
        + "".join(f"        {p['name']!r}: {p['name']},\n" for p in params)
        + f"    }}"
    )
    # Indent each line of LLM body if it isn't already indented
    if llm_code:
        body_lines = []
        for line in llm_code.splitlines():
            body_lines.append(line if line.startswith("    ") or not line.strip() else "    " + line)
        body = "\n".join(body_lines)

    props_entries = []
    for p in params:
        entry = f'            "{p["name"]}": {{"type": "{p["type"]}", "description": {py_repr(p["description"])}'
        if not p["required"] and p["default"] is not None:
            entry += f", \"default\": {py_repr(p['default'])}"
        entry += "},"
        props_entries.append(entry)
    props_block = "\n".join(props_entries) if props_entries else ""

    required_list = [p["name"] for p in params if p["required"]]

    code = f'''"""{description}

Generated by `mlx tool build` ({name}).
"""

from mlx_mtp.fn_tools import Tool


def _handler({signature}) -> dict:
{body}


TOOL = Tool(
    name={py_repr(name)},
    description={py_repr(description)},
    parameters={{
        "type": "object",
        "properties": {{
{props_block}
        }},
        "required": {required_list!r},
    }},
    handler=_handler,
)
'''

    # 7. Preview
    print()
    print(_bold(_yellow("Preview")) + _dim(f"  (will write to ~/.mlx/tools/{name}.py)"))
    print(_dim("─" * 60))
    for line in code.splitlines():
        print(f"  {_dim(line)}" if line.startswith("#") or not line.strip() else f"  {line}")
    print(_dim("─" * 60))
    confirm = ask("save? (Y/n/edit)", default="y").lower()

    if confirm.startswith("n"):
        print(_dim("aborted."))
        return 0

    USER_TOOL_DIR.mkdir(parents=True, exist_ok=True)
    path = user_tool_path(name)
    path.write_text(code)
    print(_green(f"wrote {path}"))

    if confirm.startswith("e"):
        editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or "vi"
        os.execvp(editor, [editor, str(path)])

    print(_dim(f"  try it:  mlx tool run {name}" +
               "".join(f" --{p['name']}=…" for p in params if p["required"])))
    return 0


def _cmd_model(argv: list[str]) -> int:
    """Manage the persistent default model."""
    from mlx_mtp import default_model as _dm
    from mlx_mtp.models_registry import all_presets, by_alias

    if not argv or argv[0] in ("-h", "--help"):
        current = _dm.get()
        preset = by_alias(current)
        print(_bold(_yellow("mlx model")) + " — manage the persistent default alias")
        print()
        repo_str = preset.repo if preset else "UNKNOWN"
        print(f"  {_yellow('current:')} {_cyan(current)}  {_dim(f'({repo_str})')}")
        print(f"  {_yellow('stored: ')} {_dim(str(_dm.path()))}")
        print()
        print(_bold(_yellow("Subcommands")))
        subs = [
            ("get",           "Print the current default alias"),
            ("set <alias>",   "Set the default (used by `mlx serve` with no args)"),
            ("clear",         "Remove persistence (falls back to qwen)"),
            ("list",          "List preset aliases to choose from"),
        ]
        w = max(len(s) for s, _ in subs)
        for s, desc in subs:
            print(f"  {_green(s.ljust(w))}   {desc}")
        return 0

    sub, rest = argv[0], argv[1:]

    if sub == "get":
        print(_dm.get())
        return 0

    if sub == "set":
        if not rest:
            print(_red("usage: mlx model set <alias>"), file=sys.stderr)
            return 2
        alias = rest[0]
        preset = by_alias(alias)
        if preset is None:
            print(_red(f"{alias!r} is not a known preset alias"), file=sys.stderr)
            print(_dim(f"Available: {', '.join(p.alias for p in all_presets())}"), file=sys.stderr)
            return 1
        _dm.set_(alias)
        print(_green(f"default → {alias}") + _dim(f"  ({preset.repo})"))
        return 0

    if sub == "clear":
        removed = _dm.clear()
        msg = "cleared" if removed else "already using fallback"
        print(_dim(f"{msg} — default now: {_dm.get()}"))
        return 0

    if sub == "list":
        return _cmd_models([])

    print(_red(f"unknown: mlx model {sub}"), file=sys.stderr)
    return 2


def _cmd_remote(argv: list[str]) -> int:
    """`mlx remote` — register remote OpenAI-compatible servers so they appear in mlx status."""
    if not argv or argv[0] in ("-h", "--help"):
        print(_bold(_yellow("mlx remote")) + " — manage remote inference servers")
        print()
        print(_bold(_yellow("Subcommands")))
        print(f"  {_cyan('add')}    <alias> <url> [--model <name>]  register a remote server")
        print(f"  {_cyan('remove')} <alias>                          unregister")
        print(f"  {_cyan('list')}                                    show all registered remotes")
        print(f"  {_cyan('test')}   <alias>                          health-probe a remote")
        print()
        print(_bold(_yellow("Examples")))
        print(f"  mlx remote add gpu-server http://192.168.1.50:8082 --model llama")
        print(f"  mlx remote add cloud https://myserver.com:8080")
        print(f"  mlx remote list")
        print(f"  mlx remote test gpu-server")
        print(f"  mlx remote remove gpu-server")
        print()
        print(_dim("  Once registered, remotes appear in `mlx status` when reachable."))
        print(_dim("  Use the alias with `mlx chat gpu-server`, `mlx proxy --backend gpu-server`, etc."))
        return 0

    sub = argv[0]

    if sub == "add":
        if len(argv) < 3:
            print(_red("usage: mlx remote add <alias> <url> [--model <name>]"),
                  file=sys.stderr)
            return 2
        alias_r = argv[1]
        url = argv[2]
        model_name = None
        if "--model" in argv:
            i = argv.index("--model")
            if i + 1 < len(argv):
                model_name = argv[i + 1]
        # Validate URL has a parseable host
        from urllib.parse import urlparse as _up
        parsed = _up(url)
        if not parsed.hostname:
            print(_red(f"invalid URL: {url!r} — expected http://host:port"),
                  file=sys.stderr)
            return 1
        remotes = _read_remotes()
        # Replace if alias already exists
        remotes = [r for r in remotes if r.get("alias") != alias_r]
        entry: dict = {"alias": alias_r, "url": url}
        if model_name:
            entry["model"] = model_name
        remotes.append(entry)
        _write_remotes(remotes)
        # Quick connectivity check
        r_host = parsed.hostname
        r_port = parsed.port or 80
        health = _server_health(r_host, r_port)
        if health is not None:
            print(_green(f"[mlx remote] registered {alias_r!r}") + _dim(f"  ({url})  ✓ reachable"))
        else:
            print(_yellow(f"[mlx remote] registered {alias_r!r}") + _dim(f"  ({url})  (not reachable now — will appear in status when online)"))
        return 0

    if sub in ("remove", "rm"):
        if len(argv) < 2:
            print(_red("usage: mlx remote remove <alias>"), file=sys.stderr)
            return 2
        alias_r = argv[1]
        remotes = _read_remotes()
        before = len(remotes)
        remotes = [r for r in remotes if r.get("alias") != alias_r]
        if len(remotes) == before:
            print(_red(f"no remote named {alias_r!r}"), file=sys.stderr)
            return 1
        _write_remotes(remotes)
        print(_dim(f"[mlx remote] removed {alias_r!r}"))
        return 0

    if sub in ("list", "ls", ""):
        remotes = _read_remotes()
        if not remotes:
            print(_dim("No remotes registered.  Use: mlx remote add <alias> <url>"))
            return 0
        from urllib.parse import urlparse as _up
        for r in remotes:
            alias_r = r.get("alias", "?")
            url = r.get("url", "?")
            model_r = r.get("model", "")
            try:
                parsed = _up(url)
                health = _server_health(parsed.hostname or "", parsed.port or 80)
                status = _green("● reachable") if health else _dim("○ offline")
            except Exception:
                status = _dim("○ unknown")
            model_str = _dim(f"  [{model_r}]") if model_r else ""
            print(f"  {_cyan(alias_r.ljust(16))}  {url}{model_str}  {status}")
        return 0

    if sub == "test":
        if len(argv) < 2:
            print(_red("usage: mlx remote test <alias>"), file=sys.stderr)
            return 2
        alias_r = argv[1]
        remotes = _read_remotes()
        entry = next((r for r in remotes if r.get("alias") == alias_r), None)
        if entry is None:
            print(_red(f"no remote named {alias_r!r}"), file=sys.stderr)
            return 1
        from urllib.parse import urlparse as _up
        url = entry.get("url", "")
        parsed = _up(url)
        r_host = parsed.hostname or ""
        r_port = parsed.port or 80
        health = _server_health(r_host, r_port)
        if health:
            print(_green(f"✓ {alias_r} ({url}) is reachable"))
            print(_dim(f"  /health response: {health}"))
        else:
            print(_red(f"✗ {alias_r} ({url}) is not reachable"))
            return 1
        return 0

    print(_red(f"unknown: mlx remote {sub}"), file=sys.stderr)
    return 2


def _cmd_context(argv: list[str]) -> int:
    """`mlx context` — manage reusable context blocks injected as system messages."""
    from mlx_mtp import context as _ctx
    _ctx.ensure_dir()

    if not argv or argv[0] in ("-h", "--help"):
        return _context_overview()

    sub = argv[0]
    rest = argv[1:]

    if sub == "list":
        return _context_list()
    if sub == "show":
        return _context_show(rest)
    if sub == "add":
        return _context_add(rest)
    if sub == "edit":
        return _context_add(rest)  # alias — opens existing if present, else creates
    if sub == "remove" or sub == "delete":
        return _context_remove(rest)
    if sub == "default":
        return _context_default(rest)
    if sub == "inject":
        return _context_inject(rest)
    if sub == "compose":
        return _context_compose(rest)

    print(_red(f"unknown: mlx context {sub}"), file=sys.stderr)
    return 2


def _context_overview() -> int:
    from mlx_mtp import context as _ctx
    contexts = _ctx.list_contexts()
    default = _ctx.get_default()
    print(_bold(_yellow("mlx context")) + " — reusable context blocks for chat/develop")
    print()
    print(f"  {_cyan('dir')}      {_ctx.CONTEXT_DIR}")
    print(f"  {_cyan('count')}    {len(contexts)}")
    print(f"  {_cyan('default')}  {default or _dim('(none set)')}")
    print()
    print(_bold("Subcommands"))
    print(f"  {_cyan('mlx context list')}              List all context blocks")
    print(f"  {_cyan('mlx context show [NAME]')}       Print one (or the default) to stdout")
    print(f"  {_cyan('mlx context add NAME')}          Create + open in $EDITOR")
    print(f"  {_cyan('mlx context edit NAME')}         Open existing in $EDITOR (alias for add)")
    print(f"  {_cyan('mlx context remove NAME')}       Delete a context")
    print(f"  {_cyan('mlx context default [NAME]')}    Get/set/clear default (auto-injected into chat)")
    print(f"  {_cyan('mlx context inject NAME')}       Print to stdout (pipe into --context)")
    print(f"  {_cyan('mlx context compose N1 N2...')}  Concatenate multiple contexts to stdout")
    return 0


def _context_list() -> int:
    from mlx_mtp import context as _ctx
    contexts = _ctx.list_contexts()
    default = _ctx.get_default()
    if not contexts:
        print(_dim("no contexts yet — try:  mlx context add my-context"))
        return 0
    name_w = max(len(p.stem) for p in contexts)
    for p in contexts:
        title = _ctx.first_line_title(p)
        size = p.stat().st_size
        marker = _green("★") if default == p.stem else " "
        print(f"  {marker} {_cyan(p.stem.ljust(name_w))}  {_dim(f'{size:5d}B')}  {_dim(title)}")
    if default:
        print(_dim(f"  ★ = default (auto-injected into chat sessions)"))
    return 0


def _context_show(argv: list[str]) -> int:
    from mlx_mtp import context as _ctx
    name = argv[0] if argv else _ctx.get_default()
    if not name:
        print(_red("no name given and no default set"), file=sys.stderr)
        return 1
    body = _ctx.read_context(name)
    if body is None:
        print(_red(f"no such context: {name!r}"), file=sys.stderr)
        return 1
    print(body, end="" if body.endswith("\n") else "\n")
    return 0


def _context_add(argv: list[str]) -> int:
    from mlx_mtp import context as _ctx
    if not argv:
        print(_red("usage: mlx context add NAME"), file=sys.stderr)
        return 2
    name = argv[0]
    p = _ctx.context_path(name)
    if not p.exists():
        _ctx.write_template(p, name)
        print(_dim(f"  created {p}"))
    rc = _ctx.open_in_editor(p)
    if rc != 0:
        print(_yellow(f"  $EDITOR exited with code {rc}"), file=sys.stderr)
    if p.stat().st_size == 0:
        p.unlink(missing_ok=True)
        print(_dim("  empty — discarded"))
        return 1
    print(_green(f"  saved: {p.stem}"))
    return 0


def _context_remove(argv: list[str]) -> int:
    from mlx_mtp import context as _ctx
    if not argv:
        print(_red("usage: mlx context remove NAME"), file=sys.stderr)
        return 2
    name = argv[0]
    p = _ctx.context_path(name)
    if not p.exists():
        print(_red(f"no such context: {name!r}"), file=sys.stderr)
        return 1
    p.unlink()
    if _ctx.get_default() == p.stem:
        _ctx.set_default(None)
        print(_dim("  (cleared as default)"))
    print(_green(f"  removed {p.stem}"))
    return 0


def _context_default(argv: list[str]) -> int:
    from mlx_mtp import context as _ctx
    if not argv:
        cur = _ctx.get_default()
        print(cur if cur else _dim("(none)"))
        return 0
    name = argv[0]
    if name in ("none", "clear", "off", "-"):
        _ctx.set_default(None)
        print(_dim("default cleared"))
        return 0
    if _ctx.read_context(name) is None:
        print(_red(f"no such context: {name!r}"), file=sys.stderr)
        print(_dim(f"  available: {', '.join(p.stem for p in _ctx.list_contexts())}"), file=sys.stderr)
        return 1
    _ctx.set_default(name)
    print(_green(f"default set to {name}"))
    return 0


def _context_inject(argv: list[str]) -> int:
    """Print a context to stdout — composable with shells / `--context` flag."""
    return _context_show(argv)


def _context_compose(argv: list[str]) -> int:
    """Concatenate multiple named contexts into one block.

    Usage:
      mlx context compose NAME1 NAME2 ...          # print to stdout
      mlx context compose NAME1 NAME2 --file       # write to temp file, print path
      mlx context compose NAME1 NAME2 --separator  # customise separator (default: hr)

    Names are resolved the same way --context does: named blocks first, then file paths.
    """
    from mlx_mtp import context as _ctx
    import argparse as _ap
    p = _ap.ArgumentParser(prog="mlx context compose", add_help=False)
    p.add_argument("names", nargs="*", help="Context names (or file paths) to concatenate, in order")
    p.add_argument("--file", action="store_true", help="Write to a temp file and print its path")
    p.add_argument("--separator", default="\n\n---\n\n",
                   help="String placed between blocks (default: markdown hr)")
    p.add_argument("-h", "--help", action="store_true")
    args = p.parse_args(argv)

    if args.help or not args.names:
        print("Usage: mlx context compose NAME1 NAME2 ... [--file] [--separator TEXT]")
        print()
        print("  Concatenates named context blocks (or file paths) into one system message.")
        print("  --file   writes to a temp file and prints the path (for use with --context)")
        print()
        print("  Examples:")
        print("    mlx context compose manifest llama-local")
        print("    mlx chat --context manifest,llama-local")
        print("    mlx chat --context $(mlx context compose --file manifest llama-develop)")
        return 0 if args.help else 2

    parts: list[str] = []
    for name in args.names:
        body = _ctx.read_context(name)
        if body is not None:
            parts.append(body)
        else:
            try:
                body = open(name).read()
                parts.append(body)
            except OSError:
                print(_red(f"compose: {name!r} is not a named context and not a readable file"),
                      file=sys.stderr)
                return 1

    composed = args.separator.join(parts)

    if args.file:
        import tempfile as _tf
        tmp = _tf.NamedTemporaryFile(mode="w", suffix=".md", delete=False,
                                     prefix="mlx-ctx-", encoding="utf-8")
        tmp.write(composed)
        tmp.flush()
        print(tmp.name)
        return 0

    print(composed, end="" if composed.endswith("\n") else "\n")
    return 0


# ─────────────────────────── mlx precontext ──────────────────────────────────
# A single persistent markdown file that is ALWAYS prepended to every chat
# session — before any named --context or default. Edit it to capture anything
# you always want the model to know: project state, personal preferences, etc.

def _cmd_precontext(argv: list[str]) -> int:
    """`mlx precontext` — manage the always-on precontext document."""
    from mlx_mtp import context as _ctx

    if not argv or argv[0] in ("-h", "--help"):
        p = _ctx.precontext_path()
        existing = _ctx.get_precontext()
        print(_bold(_yellow("mlx precontext")) + " — persistent document prepended to every chat session")
        print()
        print(f"  {_cyan('file')}   {p}")
        if existing:
            preview = existing[:120].replace("\n", " ")
            print(f"  {_cyan('size')}   {len(existing):,} chars")
            print(f"  {_cyan('preview')}  {_dim(preview)}{'…' if len(existing) > 120 else ''}")
        else:
            print(f"  {_cyan('status')}  {_dim('(not set — no precontext.md)')}")
        print()
        print(_bold("Subcommands"))
        print(f"  {_cyan('mlx precontext show')}           Print current precontext")
        print(f"  {_cyan('mlx precontext edit')}           Open in $EDITOR")
        print(f"  {_cyan('mlx precontext set TEXT')}       Write TEXT as the precontext")
        print(f"  {_cyan('mlx precontext clear')}          Delete the precontext file")
        print()
        print(_dim("  The precontext is injected first, before --context or the default context."))
        print(_dim("  Run `mlx chat --context show` inside a session to verify injection."))
        return 0

    sub = argv[0]
    rest = argv[1:]

    if sub == "show":
        existing = _ctx.get_precontext()
        if not existing:
            print(_dim("(no precontext set)"))
            return 0
        print(existing, end="" if existing.endswith("\n") else "\n")
        return 0

    if sub == "edit":
        p = _ctx.precontext_path()
        _ctx.ensure_dir()
        if not p.exists():
            _ctx.set_precontext(
                "# Precontext\n\n"
                "<!-- This is injected before every chat session.\n"
                "     Add anything you always want the model to know:\n"
                "     current project state, personal style preferences,\n"
                "     abbreviations, constraints, anything. -->\n\n"
            )
            print(_dim(f"  created {p}"))
        rc = _ctx.open_in_editor(p)
        if rc != 0:
            print(_yellow(f"  $EDITOR exited with code {rc}"), file=sys.stderr)
        existing = _ctx.get_precontext()
        if not existing:
            print(_dim("  empty — precontext cleared"))
        else:
            print(_green(f"  saved  ({len(existing):,} chars)"))
        return 0

    if sub in ("clear", "remove", "delete"):
        _ctx.set_precontext(None)
        print(_dim("precontext cleared"))
        return 0

    if sub == "set":
        text = " ".join(rest).strip()
        if not text:
            print(_red("usage: mlx precontext set TEXT"), file=sys.stderr)
            return 2
        _ctx.set_precontext(text)
        print(_green(f"precontext set  ({len(text):,} chars)"))
        return 0

    print(_red(f"unknown: mlx precontext {sub}"), file=sys.stderr)
    return 2


def _cmd_tool(argv: list[str]) -> int:
    from mlx_mtp.fn_tools import (
        USER_TOOL_DIR, all_tools, by_name, call_tool,
        is_builtin, openai_specs, user_tool_path,
    )

    def _print_schema() -> None:
        print(_bold(_yellow("Tool file format")) + _dim("  (~/.mlx/tools/<name>.py)"))
        print()
        print(_dim("Each user tool is a Python file defining a module-level TOOL object."))
        print(_dim("Drop the file in ~/.mlx/tools/ and it loads automatically."))
        print()
        print(f"  {_magenta('from')} mlx_mtp.fn_tools {_magenta('import')} Tool")
        print()
        print(f"  {_magenta('def')} {_green('_handler')}(path: {_cyan('str')}, recursive: {_cyan('bool')} = {_yellow('False')}) -> {_cyan('dict')}:")
        print(f"      {_dim('# Do the work. Return a JSON-serializable dict.')}")
        print(f"      {_magenta('return')} {{{_green('ok')}: {_yellow('True')}, {_green('path')}: path}}")
        print()
        print(f"  TOOL = Tool(")
        print(f"      name={_green('my_tool')},                          {_dim('# what the model calls it')}")
        print(f"      description={_green('One-line pitch.')},")
        print(f"      parameters={{")
        print(f"          {_green('type')}: {_green('object')},                     {_dim('# always object')}")
        print(f"          {_green('properties')}: {{")
        print(f"              {_green('path')}:      {{{_green('type')}: {_green('string')},  {_green('description')}: {_green('...')}}},")
        print(f"              {_green('recursive')}: {{{_green('type')}: {_green('boolean')}, {_green('description')}: {_green('...')}, {_green('default')}: {_yellow('False')}}},")
        print(f"          }},")
        print(f"          {_green('required')}: [{_green('path')}],")
        print(f"      }},")
        print(f"      handler=_handler,")
        print(f"  )")
        print()
        print(_dim("JSONSchema types: string, integer, number, boolean, array, object."))

    def _print_tool_help() -> None:
        print(_bold(_yellow("mlx tool")) + " — manage LLM-callable tools")
        print()
        subs = [
            ("schema",         "Print the tool file format (--json for OpenAI spec array)"),
            ("list",           "List all tools (built-in + user) — alias: mlx tools"),
            ("build",          "Interactive wizard — design a tool with the model's help"),
            ("scaffold NAME",  "Create ~/.mlx/tools/NAME.py AND open it in $EDITOR"),
            ("add NAME",       "Create ~/.mlx/tools/NAME.py from template (no editor)"),
            ("inspect NAME",   "Show one tool's schema + metadata"),
            ("edit NAME",      "Open ~/.mlx/tools/NAME.py in $EDITOR (built-ins are read-only)"),
            ("remove NAME",    "Delete ~/.mlx/tools/NAME.py"),
            ("run NAME ...",   "Invoke the tool locally (--key=value args)"),
        ]
        w = max(len(s) for s, _ in subs)
        for s, desc in subs:
            print(f"  {_cyan(s.ljust(w))}   {desc}")
        print()
        print(_dim(f"User tool dir: {USER_TOOL_DIR}"))
        print(_dim("Format:        mlx tool schema"))

    if not argv or argv[0] in ("-h", "--help", "help"):
        _print_tool_help()
        return 0

    sub, rest = argv[0], argv[1:]

    if sub in ("list", "ls"):
        _cmd_tools([])
        return 0

    if sub == "schema":
        if rest and rest[0] == "--json":
            import json as _json
            print(_json.dumps(openai_specs(), indent=2))
        else:
            _print_schema()
        return 0

    if sub == "inspect":
        if not rest:
            print(_red("usage: mlx tool inspect NAME"), file=sys.stderr)
            return 2
        return _cmd_tools([rest[0]])

    if sub == "build":
        return _tool_build_wizard(rest)

    if sub in ("add", "scaffold"):
        if not rest:
            print(_red(f"usage: mlx tool {sub} NAME"), file=sys.stderr)
            return 2
        name = rest[0]
        if by_name(name) is not None:
            print(_red(f"tool {name!r} already exists"), file=sys.stderr)
            return 1
        USER_TOOL_DIR.mkdir(parents=True, exist_ok=True)
        template = (Path(__file__).parent / "fn_tools" / "_template.py").read_text()
        out_path = user_tool_path(name)
        out_path.write_text(template.replace("__TOOL_NAME__", name))
        print(_green(f"created {out_path}"))
        # `scaffold` also opens it in $EDITOR
        if sub == "scaffold":
            editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or "vi"
            print(_dim(f"  opening in {editor}..."))
            os.execvp(editor, [editor, str(out_path)])
        print(_dim(f"  edit with:   mlx tool edit {name}"))
        print(_dim(f"  try it:      mlx tool run {name} --arg1=hello"))
        return 0

    if sub == "edit":
        if not rest:
            print(_red("usage: mlx tool edit NAME"), file=sys.stderr)
            return 2
        name = rest[0]
        if is_builtin(name):
            print(_red(f"{name} is built-in and read-only. Copy it: mlx tool add my_{name}"),
                  file=sys.stderr)
            return 1
        path = user_tool_path(name)
        if not path.exists():
            print(_red(f"no user tool {name!r}. Create with: mlx tool add {name}"),
                  file=sys.stderr)
            return 1
        editor = os.environ.get("EDITOR") or os.environ.get("VISUAL") or "vi"
        os.execvp(editor, [editor, str(path)])
        return 0  # unreachable

    if sub == "remove":
        if not rest:
            print(_red("usage: mlx tool remove NAME"), file=sys.stderr)
            return 2
        name = rest[0]
        if is_builtin(name):
            print(_red(f"{name} is built-in — can't remove."), file=sys.stderr)
            return 1
        path = user_tool_path(name)
        if not path.exists():
            print(_red(f"no user tool {name!r}"), file=sys.stderr)
            return 1
        path.unlink()
        print(_green(f"removed {path}"))
        return 0

    if sub == "run":
        if not rest:
            print(_red("usage: mlx tool run NAME --key=value ..."), file=sys.stderr)
            return 2
        name = rest[0]
        kwargs: dict = {}
        for a in rest[1:]:
            if not a.startswith("--"):
                continue
            k, _, v = a[2:].partition("=")
            if v.lower() in ("true", "false"):
                kwargs[k] = v.lower() == "true"
            elif v.isdigit():
                kwargs[k] = int(v)
            else:
                kwargs[k] = v
        import json as _json
        print(_json.dumps(call_tool(name, kwargs), indent=2))
        return 0

    print(_red(f"unknown: mlx tool {sub}"), file=sys.stderr)
    print(_TOOL_SCHEMA_DOC)
    return 2


# ─────────────────────────────── mlx minds ────────────────────────────────────
# Brilliant minds corpus — 85 historical figures as local-model personas.
# The replace for /shannon, /feynman etc. now that Claude Code is not available.

_MINDS_ROOT = os.path.expanduser("~/benchmarks/Work/brilliant_minds/minds")


def _minds_resolve(name: str) -> "os.PathLike | None":
    """Resolve a short name to a mind directory. Returns Path or None."""
    root = Path(_MINDS_ROOT)
    if not root.exists():
        return None
    norm = name.lower().replace("-", "_").replace(" ", "_")
    exact = root / norm
    if exact.is_dir():
        return exact
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        if d.name == norm or d.name.endswith(f"_{norm}") or d.name.startswith(f"{norm}_"):
            return d
    return None


def _minds_load(mind_dir: "Path", depth: str = "core") -> str:
    """Load persona text. depth: activation | core | full."""
    parts: list[str] = []

    if depth == "activation":
        act = mind_dir / "ACTIVATION.md"
        if act.exists():
            parts.append(act.read_text(encoding="utf-8", errors="replace"))
        else:
            # Fall back to IDENTITY.md head if no ACTIVATION.md
            ident = mind_dir / "IDENTITY.md"
            if ident.exists():
                parts.append("\n".join(ident.read_text(encoding="utf-8", errors="replace").splitlines()[:40]))
    else:
        ident = mind_dir / "IDENTITY.md"
        if ident.exists():
            parts.append(ident.read_text(encoding="utf-8", errors="replace"))
        if depth == "full":
            for extra in ("research_philosophy.md", "research_papers.md", "research_inventions.md"):
                ef = mind_dir / extra
                if ef.exists():
                    try:
                        parts.append(ef.read_text(encoding="utf-8", errors="replace"))
                    except OSError:
                        pass

    return "\n\n---\n\n".join(parts)


def _cmd_minds(argv: list[str]) -> int:
    """mlx minds — brilliant minds corpus: 85 historical figures as local-model personas."""
    root = Path(_MINDS_ROOT)

    def _usage() -> int:
        print(_bold(_yellow("mlx minds — brilliant minds corpus")))
        print()
        print(_bold("Subcommands"))
        print(f"  {_cyan('mlx minds list')}                      List all 85 minds")
        print(f"  {_cyan('mlx minds show <name>')}               Show a mind's identity + available files")
        print(f"  {_cyan('mlx minds chat <name> [alias]')}       Open mlx chat as this persona")
        print(f"  {_cyan('mlx minds query <name> <prompt>')}     One-shot query as this persona")
        print(f"  {_cyan('mlx minds converse <a> <b> <topic>')}  Two minds in dialogue")
        print()
        print(_bold("Depth flags  ") + _dim("(for chat / query / show)"))
        print(f"  {_cyan('--depth activation')}   Compact behavioral profile (ACTIVATION.md) — best for small models")
        print(f"  {_cyan('--depth core')}          Full identity (IDENTITY.md) — default")
        print(f"  {_cyan('--depth full')}          Identity + research philosophy + papers")
        print()
        print(_bold("Examples"))
        print(f"  {_dim('mlx minds chat feynman')}")
        example_query = 'mlx minds query shannon --depth activation "measure the entropy of this codebase"'
        print(f"  {_dim(example_query)}")
        example_converse = "mlx minds converse feynman shannon 'what is information?' --rounds 3"
        print(f"  {_dim(example_converse)}")
        return 0

    if not argv or argv[0] in ("-h", "--help"):
        return _usage()

    sub = argv[0]

    # ── list ──────────────────────────────────────────────────────────────────
    if sub == "list":
        if not root.exists():
            print(_red(f"minds corpus not found at {root}"), file=sys.stderr)
            return 1
        minds = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
        print(_bold(_yellow(f"brilliant minds ({len(minds)}):")))
        name_w = max((len(d.name) for d in minds), default=10)
        for d in minds:
            desc = ""
            ident = d / "IDENTITY.md"
            if ident.exists():
                try:
                    for line in ident.read_text(encoding="utf-8", errors="replace").splitlines():
                        stripped = line.strip().lstrip("#").lstrip("*").strip()
                        if stripped and len(stripped) > 15 and not stripped.startswith("-"):
                            desc = stripped[:90]
                            break
                except OSError:
                    pass
            files = [f.name for f in d.iterdir() if f.suffix == ".md"]
            depth_tag = _dim(f"  [{len(files)} files]")
            print(f"  {_cyan(d.name.ljust(name_w))}  {_dim(desc)}{depth_tag}")
        return 0

    # ── show ──────────────────────────────────────────────────────────────────
    if sub == "show":
        rest = argv[1:]
        depth = "core"
        if "--depth" in rest:
            i = rest.index("--depth")
            depth = rest[i + 1] if i + 1 < len(rest) else "core"
            rest = [a for j, a in enumerate(rest) if j != i and j != i + 1]
        if not rest:
            print(_red("usage: mlx minds show <name> [--depth activation|core|full]"), file=sys.stderr)
            return 1
        name = rest[0]
        mind_dir = _minds_resolve(name)
        if mind_dir is None:
            print(_red(f"mind not found: {name!r}  (run `mlx minds list`)"), file=sys.stderr)
            return 1
        mind_dir = Path(mind_dir)
        files = sorted(f.name for f in mind_dir.iterdir() if f.suffix == ".md")
        print(_bold(_yellow(f"{mind_dir.name}")))
        print(f"  {_cyan('files')}  {', '.join(files)}")
        print(f"  {_cyan('depth')}  {depth}")
        print()
        text = _minds_load(mind_dir, depth)
        lines = text.splitlines()
        preview = "\n".join(lines[:60])
        print(preview)
        if len(lines) > 60:
            print(_dim(f"\n  … {len(lines) - 60} more lines (use --depth full for everything)"))
        return 0

    # ── chat ──────────────────────────────────────────────────────────────────
    if sub == "chat":
        rest = argv[1:]
        depth = "core"
        if "--depth" in rest:
            i = rest.index("--depth")
            depth = rest[i + 1] if i + 1 < len(rest) else "core"
            rest = [a for j, a in enumerate(rest) if j != i and j != i + 1]
        if not rest:
            print(_red("usage: mlx minds chat <name> [model-alias] [--depth activation|core|full]"), file=sys.stderr)
            return 1
        name = rest[0]
        alias = rest[1] if len(rest) > 1 else None
        mind_dir = _minds_resolve(name)
        if mind_dir is None:
            print(_red(f"mind not found: {name!r}  (run `mlx minds list`)"), file=sys.stderr)
            return 1
        mind_dir = Path(mind_dir)
        persona = _minds_load(mind_dir, depth)
        print(_dim(f"[minds] {mind_dir.name}  depth={depth}  {len(persona)} chars"))
        chat_argv = ([alias] if alias else []) + ["--system", persona]
        return _cmd_chat(chat_argv)

    # ── query ─────────────────────────────────────────────────────────────────
    if sub == "query":
        rest = argv[1:]
        depth = "core"
        if "--depth" in rest:
            i = rest.index("--depth")
            depth = rest[i + 1] if i + 1 < len(rest) else "core"
            rest = [a for j, a in enumerate(rest) if j != i and j != i + 1]
        if len(rest) < 2:
            print(_red("usage: mlx minds query <name> <prompt...> [--depth activation|core|full]"), file=sys.stderr)
            return 1
        name = rest[0]
        prompt_words = rest[1:]
        mind_dir = _minds_resolve(name)
        if mind_dir is None:
            print(_red(f"mind not found: {name!r}  (run `mlx minds list`)"), file=sys.stderr)
            return 1
        mind_dir = Path(mind_dir)
        persona = _minds_load(mind_dir, depth)
        print(_dim(f"[minds] {mind_dir.name}  depth={depth}"))
        query_argv = ["--system", persona] + prompt_words
        return _cmd_query(query_argv)

    # ── converse ──────────────────────────────────────────────────────────────
    if sub == "converse":
        import argparse as _ap
        p = _ap.ArgumentParser(prog="mlx minds converse")
        p.add_argument("name_a", help="First mind (e.g. feynman)")
        p.add_argument("name_b", help="Second mind (e.g. shannon)")
        p.add_argument("topic", help="Opening topic or question")
        p.add_argument("--rounds", type=int, default=2)
        p.add_argument("--max-tokens", type=int, default=300)
        p.add_argument("--depth", default="activation",
                       choices=["activation", "core", "full"],
                       help="Persona depth (default: activation — compact, faster)")
        p.add_argument("--model-a", help="Server alias for first mind")
        p.add_argument("--model-b", help="Server alias for second mind")
        args = p.parse_args(argv[1:])

        dir_a = _minds_resolve(args.name_a)
        dir_b = _minds_resolve(args.name_b)
        if dir_a is None:
            print(_red(f"mind not found: {args.name_a!r}"), file=sys.stderr); return 1
        if dir_b is None:
            print(_red(f"mind not found: {args.name_b!r}"), file=sys.stderr); return 1

        dir_a, dir_b = Path(dir_a), Path(dir_b)
        persona_a = _minds_load(dir_a, args.depth)
        persona_b = _minds_load(dir_b, args.depth)

        print(_bold(_yellow(f"converse: {dir_a.name}  ×  {dir_b.name}")))
        print(_dim(f"  topic: {args.topic}"))
        print(_dim(f"  rounds={args.rounds}  depth={args.depth}  max_tokens={args.max_tokens}"))
        print()

        # Import discourse tools directly — no develop session needed
        from mlx_mtp.fn_tools.develop.discourse import (
            _find_local_servers, _select_server, _probe,
        )
        import json as _j
        from urllib import request as _req

        host = "127.0.0.1"
        servers = _find_local_servers()
        if not servers:
            print(_red("no running local servers — start one with: mlx serve <model>"), file=sys.stderr)
            return 1

        def _ask(prompt: str, persona: str, model_alias: str | None) -> str | None:
            srv = _select_server(model_alias, servers)
            if srv is None:
                return None
            msgs = [{"role": "system", "content": persona},
                    {"role": "user", "content": prompt}]
            body = _j.dumps({"messages": msgs, "max_tokens": args.max_tokens}).encode()
            req = _req.Request(
                f"http://{host}:{srv['port']}/v1/chat/completions",
                data=body, headers={"Content-Type": "application/json"},
            )
            try:
                with _req.urlopen(req, timeout=120) as resp:
                    payload = _j.loads(resp.read().decode())
                return payload.get("choices", [{}])[0].get("message", {}).get("content") or ""
            except Exception as e:
                print(_red(f"  request failed: {e}"), file=sys.stderr)
                return None

        label_a = _cyan(dir_a.name)
        label_b = _cyan(dir_b.name)

        a_text = _ask(args.topic, persona_a, args.model_a)
        if a_text is None:
            return 1
        print(f"{label_a}: {a_text}\n")

        for i in range(args.rounds):
            b_text = _ask(a_text, persona_b, args.model_b)
            if b_text is None:
                return 1
            print(f"{label_b}: {b_text}\n")

            if i < args.rounds - 1:
                a_text = _ask(b_text, persona_a, args.model_a)
                if a_text is None:
                    return 1
                print(f"{label_a}: {a_text}\n")

        return 0

    print(_red(f"unknown: mlx minds {sub}"), file=sys.stderr)
    return _usage()


# ─────────────────────────────── mlx manifest ─────────────────────────────────
# The north star document. Readable by humans; injectable as context for models.

def _cmd_manifest(argv: list[str]) -> int:
    """mlx manifest — the self-modifying machine's north star document."""
    import argparse as _ap
    from mlx_mtp import context as _ctx

    p = _ap.ArgumentParser(prog="mlx manifest", add_help=False)
    p.add_argument("--context", action="store_true",
                   help="Print the compact injectable context (~400 words)")
    p.add_argument("--context-file", action="store_true",
                   help="Write compact context to a temp file and print its path")
    p.add_argument("--install", action="store_true",
                   help="Register manifest in the mlx context system (then: mlx context default manifest)")
    p.add_argument("-h", "--help", action="store_true")
    args = p.parse_args(argv)

    if args.help:
        print(_bold(_yellow("mlx manifest")) + " — the north star document")
        print()
        print(f"  {_dim('(no flags)')}       Print the full manifest (paged)")
        print(f"  {_cyan('--context')}        Print the compact injectable context (~400 words)")
        print(f"  {_cyan('--context-file')}   Write compact context to a temp file, print its path")
        print(f"  {_cyan('--install')}        Copy compact context into mlx context system")
        print()
        print(_dim("  Layer onto a chat session:"))
        print(f"    {_dim('mlx chat --context $(mlx manifest --context-file)')}")
        print(f"    {_dim('mlx manifest --install && mlx context default manifest')}")
        return 0

    if args.context_file:
        body = _ctx.read_context("manifest")
        if body is None:
            print(_red("manifest context not found"), file=sys.stderr)
            return 1
        import tempfile as _tf
        tmp = _tf.NamedTemporaryFile(mode="w", suffix=".md", delete=False,
                                     prefix="mlx-manifest-", encoding="utf-8")
        tmp.write(body)
        tmp.flush()
        print(tmp.name)
        return 0

    if args.context:
        body = _ctx.read_context("manifest")
        if body is None:
            print(_red("manifest context not found"), file=sys.stderr)
            return 1
        print(body, end="" if body.endswith("\n") else "\n")
        return 0

    if args.install:
        body = _ctx.read_context("manifest")
        if body is None:
            print(_red("manifest.md not found in bundled or user contexts"), file=sys.stderr)
            return 1
        _ctx.ensure_dir()
        dest = _ctx.context_path("manifest")
        dest.write_text(body)
        print(_green(f"installed → {dest}"))
        print(_dim("  set as default:  mlx context default manifest"))
        print(_dim("  layer on a session:  mlx chat --context $(mlx manifest --context-file)"))
        return 0

    # Default: print full manifest, paged if tty
    full = _ctx.read_context("manifest-full")
    if full is None:
        print(_red("manifest-full.md not found"), file=sys.stderr)
        return 1
    if sys.stdout.isatty():
        import subprocess as _sp
        pager = os.environ.get("PAGER", "less")
        proc = _sp.Popen([pager], stdin=_sp.PIPE)
        try:
            proc.communicate(full.encode())
        except (BrokenPipeError, KeyboardInterrupt):
            pass
        return proc.returncode or 0
    print(full, end="" if full.endswith("\n") else "\n")
    return 0


# ─────────────────────────────── mlx docs ─────────────────────────────────

def _cmd_docs(argv: list[str]) -> int:
    """Display the mlx_mtp documentation.

    Renderer priority: glow → bat → less → stdout.
    """
    import shutil
    import subprocess as _sp

    if argv and argv[0] in ("-h", "--help"):
        print("Usage: mlx docs")
        print("Renders the mlx_mtp documentation (src/mlx_mtp/docs/mlx_mtp.md).")
        print("Renderer: glow > bat > less > stdout.")
        return 0

    docs_file = Path(__file__).parent / "docs" / "mlx_mtp.md"
    if not docs_file.exists():
        print(_red("docs not found:"), str(docs_file), file=sys.stderr)
        return 1

    if shutil.which("glow"):
        return _sp.run(["glow", str(docs_file)]).returncode

    if shutil.which("bat"):
        return _sp.run(
            ["bat", "--language=markdown", "--style=plain,header", str(docs_file)]
        ).returncode

    if shutil.which("less"):
        proc = _sp.Popen(["less", "-R"], stdin=_sp.PIPE)
        proc.communicate(docs_file.read_bytes())
        return proc.returncode or 0

    print(docs_file.read_text())
    return 0


def _mind_split_path(path: str) -> tuple[str, str]:
    """Split 'namespace/name' → (namespace, name). Bare name defaults to namespace='notes'."""
    parts = path.split("/", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else ("notes", parts[0])


def _cmd_mind(argv: list[str]) -> int:
    """mlx mind — persistent filesystem memory database at ~/.mlx/mind/."""
    from mlx_mtp.fn_tools.develop.mind import MIND_ROOT, tool_mind

    def _usage() -> int:
        print(_bold(_yellow("mlx mind — persistent memory database")))
        print(_dim(f"  root: {MIND_ROOT}"))
        print()
        print(_bold("Namespaces"))
        for ns in sorted(["chats", "contexts", "docs", "protocols", "doctrines", "notes", "minds"]):
            print(f"  {_cyan(ns)}")
        print()
        print(_bold("Subcommands"))
        print(f"  {_cyan('mlx mind')}                          List namespaces with file counts")
        print(f"  {_cyan('mlx mind list <namespace>')}         List files in a namespace")
        print(f"  {_cyan('mlx mind read <namespace/name>')}    Print a file")
        print(f"  {_cyan('mlx mind write <namespace/name>')}   Write content (--stdin or positional)")
        print(f"  {_cyan('mlx mind append <namespace/name>')}  Append content")
        print(f"  {_cyan('mlx mind delete <namespace/name>')}  Delete a file")
        print(f"  {_cyan('mlx mind search <query>')}           Full-text search")
        print(f"  {_cyan('mlx mind root')}                     Print mind root path")
        print(f"  {_cyan('mlx mind package')}                  Copy ~/.mlx/mind/ into the package source tree")
        print()
        print(_bold("Examples"))
        _ex1 = 'mlx mind write notes/session-recap "Shannon analyzed entropy in cli.py"'
        _ex2 = 'mlx mind append docs/shannon/insights "Redundancy in the commit tool is high."'
        print(f"  {_dim(_ex1)}")
        print(f"  {_dim(_ex2)}")
        _ex3 = 'mlx mind search "entropy"'
        print(f"  {_dim(_ex3)}")
        return 0

    if not argv or argv[0] in ("-h", "--help"):
        return _usage()

    sub = argv[0]
    rest = argv[1:]

    if sub == "root":
        print(MIND_ROOT)
        return 0

    if sub == "package":
        import shutil
        from mlx_mtp.fn_tools.develop._shared import BUNDLED_MIND_DIR
        if not MIND_ROOT.exists():
            print(_red(f"[mind] {MIND_ROOT} does not exist — nothing to package"), file=sys.stderr)
            return 1
        if BUNDLED_MIND_DIR.exists():
            shutil.rmtree(BUNDLED_MIND_DIR)
        shutil.copytree(MIND_ROOT, BUNDLED_MIND_DIR)
        print(f"[mind] packaged {_cyan(str(MIND_ROOT))} → {_cyan(str(BUNDLED_MIND_DIR))}")
        return 0

    if sub in ("list", "ls"):
        namespace = rest[0] if rest else ""
        r = tool_mind(op="list", namespace=namespace)
        if "error" in r:
            print(_red(f"[mind] {r['error']}"), file=sys.stderr)
            return 1
        if "namespaces" in r:
            print(_bold(_yellow(f"mind root: {r['root']}")))
            print()
            for ns in r["namespaces"]:
                print(f"  {_cyan(ns['namespace'].ljust(16))} {ns['files']} files")
        else:
            print(_bold(f"[{r['namespace']}]  {r['count']} files"))
            for f in r["files"]:
                print(f"  {f['name']}  {_dim(str(f['size']) + ' B')}")
        return 0

    if sub in ("read", "cat", "show"):
        if not rest:
            print(_red("[mind] read requires <namespace/name>"), file=sys.stderr)
            return 1
        namespace, name = _mind_split_path(rest[0])
        r = tool_mind(op="read", namespace=namespace, name=name)
        if "error" in r:
            print(_red(f"[mind] {r['error']}"), file=sys.stderr)
            return 1
        print(r["content"])
        return 0

    if sub in ("write", "set", "put"):
        if not rest:
            print(_red("[mind] write requires <namespace/name> [content]"), file=sys.stderr)
            return 1
        namespace, name = _mind_split_path(rest[0])
        content = rest[1] if len(rest) > 1 else sys.stdin.read()
        r = tool_mind(op="write", namespace=namespace, name=name, content=content)
        if "error" in r:
            print(_red(f"[mind] {r['error']}"), file=sys.stderr)
            return 1
        print(f"[mind] wrote {_cyan(r['path'])}  {_dim(str(r['bytes']) + ' B')}")
        return 0

    if sub in ("append", "add"):
        if not rest:
            print(_red("[mind] append requires <namespace/name> [content]"), file=sys.stderr)
            return 1
        namespace, name = _mind_split_path(rest[0])
        content = rest[1] if len(rest) > 1 else sys.stdin.read()
        r = tool_mind(op="append", namespace=namespace, name=name, content=content)
        if "error" in r:
            print(_red(f"[mind] {r['error']}"), file=sys.stderr)
            return 1
        print(f"[mind] appended to {_cyan(r['path'])}  {_dim(str(r['total_bytes']) + ' B total')}")
        return 0

    if sub in ("delete", "rm", "remove"):
        if not rest:
            print(_red("[mind] delete requires <namespace/name>"), file=sys.stderr)
            return 1
        namespace, name = _mind_split_path(rest[0])
        r = tool_mind(op="delete", namespace=namespace, name=name)
        if "error" in r:
            print(_red(f"[mind] {r['error']}"), file=sys.stderr)
            return 1
        print(f"[mind] deleted {_cyan(r['deleted'])}")
        return 0

    if sub in ("search", "grep", "find"):
        if not rest:
            print(_red("[mind] search requires <query>"), file=sys.stderr)
            return 1
        r = tool_mind(op="search", query=" ".join(rest))
        if "error" in r:
            print(_red(f"[mind] {r['error']}"), file=sys.stderr)
            return 1
        print(_bold(f"{r['count']} match(es) for {r['query']!r}"))
        for hit in r["results"]:
            print(f"\n  {_cyan(hit['path'])}")
            print(f"    {_dim('...' + hit['snippet'] + '...')}")
        return 0

    # bare invocation with no known sub — show namespaces
    if not argv or sub not in ("list", "ls", "read", "cat", "show", "write", "set", "put",
                                "append", "add", "delete", "rm", "remove", "search", "grep",
                                "find", "root", "namespaces", "ns", "package"):
        r = tool_mind(op="namespaces")
        print(_bold(_yellow(f"mind root: {r['root']}")))
        print()
        for ns in r["namespaces"]:
            print(f"  {_cyan(ns['namespace'].ljust(16))} {ns['files']} files")
        return 0

    return _usage()


def _cmd_wizard(argv: list[str]) -> int:
    """mlx wizard — interactive guided wizard: pick model, start server, enter chat."""
    import argparse as _ap
    p = _ap.ArgumentParser(prog="mlx wizard", description="Guided serve+chat wizard")
    p.parse_args(argv)  # --help only; wizard is interactive

    def _ask(prompt: str, default: str = "") -> str:
        hint = f" [{default}]" if default else ""
        try:
            val = input(f"  {prompt}{hint}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return default
        return val if val else default

    def _pick(prompt: str, choices: list[str], default: int = 0) -> int | None:
        for i, c in enumerate(choices):
            marker = _green("▶") if i == default else " "
            print(f"  {marker} {_cyan(str(i + 1).rjust(2))}  {c}")
        try:
            raw = input(f"  {prompt} [1-{len(choices)}] (default {default + 1}): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not raw:
            return default
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(choices):
                return idx
        except ValueError:
            pass
        print(_red(f"  invalid choice — pick 1-{len(choices)}"))
        return None

    print()
    print(_bold(_cyan("mlx wizard")) + "  —  serve a model and start chatting")
    print()

    # ── Step 1: running servers ──────────────────────────────────────────────
    servers = [s for s in _find_servers() if s.get("kind", "serve") == "serve"]
    healthy = []
    for s in servers:
        try:
            port = int(s["port"])
        except (TypeError, ValueError, KeyError):
            continue
        if _server_health("127.0.0.1", port):
            healthy.append(s)

    chosen_alias: str | None = None

    if healthy:
        print(_bold("Running servers:"))
        labels = []
        for s in healthy:
            alias = _shortname_for(s.get("model", ""))
            labels.append(f"{alias}  {_dim(':' + str(s['port']))}")
        labels.append(_dim("start a new server"))
        idx = _pick("Use server", labels, default=0)
        if idx is None:
            return 130
        if idx < len(healthy):
            chosen_alias = _shortname_for(healthy[idx].get("model", ""))
        else:
            chosen_alias = None  # fall through to start-new
    else:
        print(_dim("No servers running."))

    # ── Step 2: start a new server if needed ────────────────────────────────
    if chosen_alias is None:
        print()
        print(_bold("Available models:"))
        from mlx_mtp.models_registry import all_presets
        # Only show non-draft models as primary choices
        presets = [p for p in all_presets() if not p.good_as_draft]
        labels = [f"{_cyan(p.alias.ljust(14))} {_dim(p.description)}" for p in presets]
        idx = _pick("Start model", labels, default=0)
        if idx is None:
            return 130
        alias = presets[idx].alias
        print()
        print(f"  Starting {_bold(_cyan(alias))} …  (this may take 30-60s on first launch)")
        ok = _autostart_server(alias)
        if not ok:
            print(_red(f"  Failed to start {alias}."), file=sys.stderr)
            return 1
        chosen_alias = alias

    # ── Step 3: optional context ─────────────────────────────────────────────
    print()
    print(_bold("Context blocks:") + _dim("  (press Enter to skip)"))
    import mlx_mtp.context as _ctx
    ctx_names = [p.stem for p in _ctx.list_contexts()]
    default_ctx = _ctx.get_default() or ""
    if ctx_names:
        for name in ctx_names[:8]:
            marker = _green("*") if name == default_ctx else " "
            print(f"    {marker} {name}")
        if len(ctx_names) > 8:
            print(_dim(f"    … and {len(ctx_names) - 8} more (mlx context list)"))
    context_input = _ask("Context name(s), comma-separated", default=default_ctx)

    # ── Step 4: max tokens ───────────────────────────────────────────────────
    print()
    max_tok = _ask("Max tokens per reply", default="1024")
    try:
        int(max_tok)
    except ValueError:
        max_tok = "1024"

    # ── Step 5: hand off to chat ─────────────────────────────────────────────
    chat_argv = [chosen_alias]
    if context_input:
        chat_argv += ["--context", context_input]
    chat_argv += ["--max-tokens", max_tok]

    print()
    print(_dim(f"  → mlx chat {' '.join(chat_argv)}"))
    print()
    return _cmd_chat(chat_argv)


def _cmd_tui(argv: list[str]) -> int:
    import argparse as _ap
    p = _ap.ArgumentParser(prog="mlx tui", description="Live server dashboard (curses)")
    p.add_argument("--refresh", type=int, default=2, metavar="SEC", help="Refresh interval in seconds (default: 2)")
    args = p.parse_args(argv)
    from mlx_mtp import tui as _tui
    _tui.run(interval=args.refresh)
    return 0


_COMMANDS = {
    "serve": _cmd_serve,
    "proxy": _cmd_proxy,
    "develop": _cmd_develop,
    "code": _cmd_code,
    "generate": _cmd_gen,
    "chat": _cmd_chat,
    "query": _cmd_query,
    "benchmark": _cmd_bench,
    "extract": _cmd_extract,
    "status": _cmd_ps,
    "servers": _cmd_ps,  # alias for status (list all)
    "server": _cmd_server,  # detail for one server
    "log": _cmd_log,
    "stop": _cmd_stop,
    "memory": _cmd_memory,
    "capacity": _cmd_capacity,
    "optimizations": _cmd_opts,
    "models": _cmd_models,
    "tools": _cmd_tools,
    "tool": _cmd_tool,  # singular form: add/edit/inspect/remove/run/schema
    "model": _cmd_model,  # manage persistent default
    "context": _cmd_context,  # manage reusable context blocks
    "precontext": _cmd_precontext,  # persistent always-on system prefix
    "remote": _cmd_remote,  # register remote OpenAI-compatible servers
    "tunnel": _cmd_tunnel,  # expose servers via cloudflare / ngrok tunnels
    "minds":    _cmd_minds,    # brilliant minds corpus — 85 personas for local models
    "mind":     _cmd_mind,     # persistent memory database (~/.mlx/mind/)
    "manifest": _cmd_manifest, # north star document — readable + injectable as context
    "tui":      _cmd_tui,      # live curses dashboard: servers, memory, tasks
    "wizard":   _cmd_wizard,   # guided serve+chat wizard
    "docs":     _cmd_docs,     # documentation viewer
}


_SUBCOMMAND_GROUPS = [
    ("Run", [
        ("serve",         "Run MTP-enhanced OpenAI-compatible server (or --repl)"),
        ("proxy",         "Claude /v1/messages reverse-proxy onto a running mlx serve"),
        ("code",          "Orchestrate serves+proxy and launch Claude Code"),
        ("generate",      "One-shot generation with MTP speculative decoding"),
    ]),
    ("Manage", [
        ("status",        "List running MLX servers (alias: servers)"),
        ("server",        "Show detail for one server: uptime, config, health (mlx server <alias>)"),
        ("log",           "Show a server's log (mlx log [alias] [-f])"),
        ("stop",          "Stop a running MLX server (by PID, port, or --all)"),
        ("models",        "List locally cached models (HuggingFace cache)"),
        ("model",         "Manage the persistent default model (get/set/clear)"),
        ("context",       "Manage context blocks injected into chat (mlx context list|add|default)"),
        ("precontext",    "Always-on system prefix injected before every session (mlx precontext edit)"),
        ("memory",        "Show memory usage (mlx memory health | heal for checks & cleanup)"),
        ("capacity",      "Context window capacity: token limits, KV memory, per-server fit (mlx capacity)"),
        ("remote",        "Register remote servers (mlx remote add <alias> <url>)"),
        ("tunnel",        "Expose servers publicly via cloudflare or ngrok (mlx tunnel start <alias>)"),
    ]),
    ("Develop", [
        ("develop",       "Self-development suite (mlx develop [chat|toolkit|<prompt>])"),
        ("benchmark",     "Benchmark harnesses (v5 / v7 / profile / adaptive)"),
        ("extract",       "Extract MTP head weights from a Qwen3.5-27B HF checkpoint"),
        ("optimizations", "List custom optimizations with descriptions and use cases"),
        ("tools",         "List LLM-callable function tools (ls, find, grep, read, write)"),
        ("tool",          "Add / edit / inspect / remove tools (mlx tool schema for file format)"),
        ("minds",         "Brilliant minds corpus — 85 personas for local models"),
        ("mind",          "Persistent memory database at ~/.mlx/mind/ (chats, docs, protocols, etc.)"),
        ("docs",          "Render the mlx_mtp documentation (glow > bat > less > stdout)"),
        ("tui",           "Live curses dashboard: servers, memory pressure, tasks (mlx tui)"),
    ]),
]

_INTERFACE_CMDS = [
    ("wizard", "Guided wizard: pick model, start server, enter chat (mlx wizard)"),
    ("chat",   "Interactive chat against a running server (mlx chat <alias>)"),
    ("query",  "One-shot query against a running server (mlx query <alias> <prompt>)"),
]

_MTP_DEFAULTS = [
    ("--mtp-heads 5",            "Sibling head bank size (1 exact + 4 perturbed clones for bank routing)"),
    ("--mtp-chain 5",            "Max tokens drafted per step"),
    ("--mtp-conf-threshold 0.6", "EMA confidence to extend chain"),
    ("--mtp-sigma-step 0.005",   "Noise sigma increment per sibling head"),
    ("--mtp-per-pos-bank",       "Per-position EMA per head (on by default)"),
    ("--no-mtp",                 "Disable MTP, fall back to stock mlx-lm"),
]


_COMMON_INVOCATIONS = [
    "mlx serve qwen",
    "mlx servers",
    "mlx chat huihui",
    "mlx models",
    "mlx memory",
    "mlx tools",
]


_MINDS_EXAMPLES = [
    ("shannon",    "Claude Shannon — information theory, signal vs noise"),
    ("feynman",    "Richard Feynman — first principles, relentless curiosity"),
    ("hofstadter", "Douglas Hofstadter — strange loops, self-reference, emergence"),
    ("linus",      "Linus Torvalds — systems, blunt code review"),
    ("moore",      "Gordon Moore — scaling, semiconductors, long arcs"),
]


def _print_top_help() -> None:
    print(_bold(_yellow("mlx — optimized mlx server on Apple Silicon")))
    print()
    for group_name, cmds in _SUBCOMMAND_GROUPS:
        print(_bold(_yellow(group_name)))
        width = max(len(c) for c, _ in cmds)
        for cmd, desc in cmds:
            print(f"  {_cyan(cmd.ljust(width))}   {desc}")
        print()

    # Live servers
    try:
        servers = _find_servers()
    except Exception:
        servers = []
    if servers:
        print(_bold(_yellow("Servers")))
        _render_servers(servers)
        print()

    # Interface commands (go below live Servers)
    print(_bold(_yellow("Interface")))
    width = max(len(c) for c, _ in _INTERFACE_CMDS)
    for cmd, desc in _INTERFACE_CMDS:
        print(f"  {_cyan(cmd.ljust(width))}   {desc}")
    print()

    # Minds shortcuts
    print(_bold(_yellow("Minds")) + _dim("  (any mind from `mlx minds list` — 85 total)"))
    mw = max(len(n) for n, _ in _MINDS_EXAMPLES)
    for name, desc in _MINDS_EXAMPLES:
        print(f"  {_cyan(('mlx ' + name).ljust(mw + 4))}   {_dim(desc)}")
    print(_dim(f"  {'[model] [--depth activation|core|full]'.ljust(mw + 4)}   optional: model alias, persona depth"))
    print()

    print(_bold(_yellow("MTP defaults")) + _dim(" (mlx serve)"))
    width = max(len(f) for f, _ in _MTP_DEFAULTS)
    for flag, desc in _MTP_DEFAULTS:
        print(f"  {_green(flag.ljust(width))}   {desc}")
    print()

    print(_bold(_yellow("MLX defaults")) + _dim(" (spec decode, cache, sampling, limits)"))
    width = max(len(f) for f, _ in _SERVE_MLX_DEFAULTS)
    for flag, desc in _SERVE_MLX_DEFAULTS:
        print(f"  {_green(flag.ljust(width))}   {desc}")
    print()
    print(_dim("Try: ") + "  ".join(_blue(c) for c in _COMMON_INVOCATIONS))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        _print_top_help()
        return 0

    sub = argv[0]
    if sub not in _COMMANDS:
        # Minds shortcut: `mlx shannon` → `mlx minds chat shannon [rest...]`
        mind_dir = _minds_resolve(sub)
        if mind_dir is not None:
            return _cmd_minds(["chat", sub] + argv[1:])
        print(_red(f"Unknown subcommand: {sub!r}"), file=sys.stderr)
        print(f"Available: {', '.join(_COMMANDS)}", file=sys.stderr)
        return 2

    return _COMMANDS[sub](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
