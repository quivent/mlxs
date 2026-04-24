"""mlx — CLI entry point for the mlxs package.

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

from mlxs._color import (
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
    from mlxs.models_registry import all_presets, draft_presets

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
        ("mlx serve --profile default",                 "Llama 70B with 1B draft (see `mlx profiles`)"),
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
        sys.executable, "-m", "mlxs", "serve", mode_flag,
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

    # `--mode` used to tag a server as training/oracle via a PID sidecar.
    # Collapsed into the pool primitive: the server is a stateless substrate,
    # identity lives in the named KV pool. We still eat the flag so stale
    # invocations don't break, but it's a no-op now.
    if "--mode" in argv:
        i = argv.index("--mode")
        if i + 1 < len(argv):
            argv = argv[:i] + argv[i + 2:]
        else:
            argv = argv[:i]

    # Shorthand: bare positional that matches a profile name → --profile <name>
    # e.g. `mlx serve default` == `mlx serve --profile default`
    from mlxs.profiles import by_name as _profile_by_name, all_profiles as _all_profiles
    if argv and not argv[0].startswith("-"):
        from mlxs.models_registry import by_alias as _model_by_alias
        first = argv[0]
        if _profile_by_name(first) and _model_by_alias(first) is None:
            argv = ["--profile", first] + argv[1:]

    # Extract --profile <name>. Apply profile's flags after alias resolution
    # but before friendly-flag translation, so profile-supplied aliases get
    # resolved like any other CLI-passed alias. Explicit CLI flags win.
    profile_name: str | None = None
    if "--profile" in argv:
        i = argv.index("--profile")
        if i + 1 < len(argv):
            profile_name = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
        else:
            print(_red("--profile requires a value"), file=sys.stderr)
            return 1

    profile = _profile_by_name(profile_name) if profile_name else None
    if profile_name and profile is None:
        print(_red(f"[mlx] unknown profile: {profile_name}"), file=sys.stderr)
        names = [p.name for p in _all_profiles()]
        if names:
            print(_dim(f"  known profiles: {', '.join(names)}"), file=sys.stderr)
        else:
            print(_dim("  no profiles defined (see .mlx/profiles.toml)"), file=sys.stderr)
        return 1

    # If the profile pins a model and the user didn't pass an alias or --model,
    # inject the profile's model as a positional alias so the existing
    # alias-resolution path handles it.
    if profile is not None and profile.model:
        has_positional = bool(argv) and not argv[0].startswith("-")
        has_model_flag = "--model" in argv
        if not has_positional and not has_model_flag:
            argv = [profile.model] + argv

    from mlxs.models_registry import by_alias, resolve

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
        from mlxs import default_model as _dm
        default_alias = _dm.get()
        default = by_alias(default_alias)
        if default is not None:
            argv = ["--model", default.repo] + argv
            print(_dim(f"[mlx] no model specified — defaulting to {default.alias}"))
        else:
            print(_yellow(f"[mlx] default {default_alias!r} is not a known preset"))
            return 1

    # Apply the profile's remaining flags. Only fill in flags the user didn't
    # set explicitly on the CLI — explicit flags always win.
    # TOML bool semantics: `true` = bare flag (e.g. --no-mtp), `false` = omit.
    if profile is not None:
        for flag, val in profile.args.items():
            if flag in argv:
                continue
            if isinstance(val, bool):
                if val:
                    argv.append(flag)
            else:
                argv += [flag, val]

    # Two-argument form: --draft <alias> <N>  →  --draft <alias> --tokens <N>
    # Detects an integer immediately after the draft value and hoists it to --tokens.
    _expanded: list[str] = []
    _i = 0
    while _i < len(argv):
        _a = argv[_i]
        if _a in ("--draft", "--draft-model", "--spec-decode") and _i + 2 < len(argv):
            _nxt = argv[_i + 2]
            if _nxt.isdigit():
                _expanded += [_a, argv[_i + 1], "--tokens", _nxt]
                _i += 3
                continue
        _expanded.append(_a)
        _i += 1
    argv = _expanded

    # Friendly-flag translations → native mlx_lm flags
    _FRIENDLY = {
        "--spec-decode":   "--draft-model",
        "--draft":         "--draft-model",
        "--tokens":        "--num-draft-tokens",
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
    from mlxs.models_registry import by_repo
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
            child_cmd = [sys.executable, "-m", "mlxs", "serve", "--fg"] + argv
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
                    [sys.executable, "-m", "mlxs", "serve", "--fg"] + argv,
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

    # Order matters: set sys.argv BEFORE importing serve. The serve module runs
    # `_split_argv()` at import time, which consumes --no-mtp / --mtp-* from
    # sys.argv. If we import first, those flags survive and mlx-lm's argparse
    # rejects them as "unrecognized arguments".
    sys.argv = ["mlx-serve"] + argv
    from mlxs.server.serve import main as serve_main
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
# `mlx proxy` runs mlxs.proxy as a Claude-format API endpoint, backed by
# any of our model presets. No external venv, no `uv`, no pyproject pinning —
# we share the same Python env as the rest of mlxs (so the local mlx-lm
# fork is automatically used). Pidfile-tracked at ~/.mlx/proxy.pid.

_PROXY_PID = Path.home() / ".mlx/proxy.pid"
_PROXY_LOG = Path.home() / ".mlx/logs/proxy.log"
_REMOTES_FILE = Path.home() / ".mlx/remotes.json"


# Server mode sidecar removed — identity lives in KV pools (see pools.py),
# not in per-process tags. The server is a stateless substrate; pools are
# the unit of continuity. See `mlx pool` / _cmd_pool.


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
    child_cmd = [sys.executable, "-m", "mlxs", "proxy", "--fg",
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
        from mlxs.proxy import main as proxy_main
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


def _bench_running_server(host: str, port: int, *, prompt: str, runs: int,
                           max_tokens: int, label: str = "") -> dict:
    """Run N completions against a live server, return timing stats."""
    import json as _json, urllib.request as _ureq, time as _time
    samples: list[dict] = []
    payload = _json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()
    for _n in range(runs):
        req = _ureq.Request(f"http://{host}:{port}/v1/chat/completions",
                            data=payload,
                            headers={"Content-Type": "application/json"})
        t0 = _time.perf_counter()
        try:
            with _ureq.urlopen(req, timeout=600) as r:
                resp = _json.loads(r.read().decode())
        except Exception as e:
            print(_red(f"  run {_n+1}/{runs} failed: {e}"), file=sys.stderr)
            continue
        elapsed = _time.perf_counter() - t0
        usage = resp.get("usage", {})
        completion = usage.get("completion_tokens", 0)
        prompt_tok = usage.get("prompt_tokens", 0)
        server_tps = usage.get("tokens_per_second") or usage.get("x_tps") or resp.get("x_tps")
        wall_tps = (completion / elapsed) if elapsed > 0 else 0.0
        samples.append({
            "elapsed": elapsed, "completion": completion, "prompt": prompt_tok,
            "server_tps": server_tps, "wall_tps": wall_tps,
        })
        _tps_str = f"{server_tps:.1f}" if server_tps else f"~{wall_tps:.1f}"
        print(f"  {_dim(f'run {_n+1}/{runs}')}  {_green(_tps_str + ' tok/s')}  {_cyan(f'{completion} tok / {elapsed:.2f}s')}")
    if not samples:
        return {"label": label, "runs": 0}
    tpss = [s["server_tps"] or s["wall_tps"] for s in samples]
    tpss.sort()
    mean = sum(tpss) / len(tpss)
    p50 = tpss[len(tpss) // 2]
    p95 = tpss[int(len(tpss) * 0.95)] if len(tpss) >= 2 else tpss[-1]
    return {
        "label": label, "runs": len(samples),
        "mean": mean, "p50": p50, "p95": p95, "min": min(tpss), "max": max(tpss),
        "samples": samples,
    }


def _cmd_bench(argv: list[str]) -> int:
    # No args → show the fill-in-the-blank picker: running ports, profiles, shortcuts.
    if not argv:
        return _bench_show_options()

    first = argv[0]

    # `mlx benchmark profile [name]` — profile-targeted benchmark
    if first == "profile":
        return _cmd_bench_profile(argv[1:])

    # Shortcut: every profile whose model has a running server
    if first == "all":
        return _cmd_bench_profile(["--all"] + argv[1:])

    # Shortcut: every running server, looped by port
    if first == "servers":
        return _cmd_bench_servers(argv[1:])

    # Bare port → bench that specific running server
    if first.isdigit():
        return _cmd_bench_port(int(first), argv[1:])

    # Profile name → dispatch to profile runner
    from mlxs.profiles import by_name as _by_name
    if not first.startswith("-"):
        if _by_name(first) is not None:
            return _cmd_bench_profile(argv)
        # Non-flag first arg that isn't a port, profile, or shortcut — bad target.
        print(_red(f"unknown benchmark target: {first!r}"), file=sys.stderr)
        print(_dim("  run `mlx benchmark` with no args to see available targets"), file=sys.stderr)
        return 1

    # Fall through to the v5/v7/adaptive bench harness (requires --mode)
    from mlxs.bench.bench import main as bench_main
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


def _cmd_bench_profile(argv: list[str]) -> int:
    """mlx benchmark profile [name] — benchmark a profile against its running server."""
    ap = argparse.ArgumentParser(prog="mlx benchmark profile",
        description="Benchmark a running server, optionally targeting a specific profile.")
    ap.add_argument("name", nargs="?",
        help="Profile name (must match a running server by model). Omit to benchmark the current server.")
    ap.add_argument("--prompt", default="Count from 1 to 100, separated by commas.",
        help="Prompt to send each run")
    ap.add_argument("--runs", type=int, default=3, help="Number of timed runs")
    ap.add_argument("--tokens", type=int, default=256, help="Max tokens per run")
    ap.add_argument("--all", action="store_true",
        help="Benchmark every profile with a running server")
    args = ap.parse_args(argv)

    from mlxs.profiles import by_name as _by_name, all_profiles as _all_profs
    from mlxs.models_registry import resolve as _resolve_model

    def _find_server_for_profile(profile) -> tuple[str, int] | None:
        """Return (host, port) of a running server whose model matches the profile."""
        if profile.model is None:
            return _resolve_server(None)
        target_repo = _resolve_model(profile.model)
        for s in _find_servers():
            if s.get("kind", "serve") != "serve":
                continue
            if s.get("model") == target_repo:
                host = s.get("host", "127.0.0.1")
                try:
                    port = int(s["port"])
                except (TypeError, ValueError):
                    continue
                if _server_health(host, port) is not None:
                    return (host, port)
        return None

    # Determine which profiles to benchmark
    targets: list[tuple[str, tuple[str, int]]] = []
    if args.all:
        for p in _all_profs():
            t = _find_server_for_profile(p)
            if t:
                targets.append((p.name, t))
            else:
                print(_dim(f"  skip {p.name}: no running server for model {p.model}"))
    elif args.name:
        p = _by_name(args.name)
        if p is None:
            print(_red(f"unknown profile: {args.name}"), file=sys.stderr)
            print(_dim(f"  known: {', '.join(x.name for x in _all_profs())}"), file=sys.stderr)
            return 1
        t = _find_server_for_profile(p)
        if t is None:
            print(_red(f"no running server matches profile '{args.name}' (model: {p.model})"), file=sys.stderr)
            print(_dim(f"  start it with: mlx serve {args.name}"), file=sys.stderr)
            return 1
        targets.append((args.name, t))
    else:
        t = _resolve_server(None)
        if t is None:
            print(_red("no running server — start one first or pass a profile name"), file=sys.stderr)
            return 1
        targets.append(("current", t))

    print(_bold(f"Benchmark") + _dim(f"  runs={args.runs}  max_tokens={args.tokens}  prompt={args.prompt[:40]!r}"))
    results: list[dict] = []
    for label, (host, port) in targets:
        print()
        print(_bold(_cyan(f"[{label}]")) + _dim(f"  → {host}:{port}"))
        r = _bench_running_server(host, port,
            prompt=args.prompt, runs=args.runs, max_tokens=args.tokens, label=label)
        results.append(r)

    _print_bench_summary(results)
    return 0


def _print_bench_summary(results: list[dict], head: str = "target") -> None:
    print()
    print(_bold("Summary"))
    _hdr = f"  {head.ljust(14)}  {'mean'.rjust(9)}  {'p50'.rjust(9)}  {'p95'.rjust(9)}  {'min'.rjust(9)}  {'max'.rjust(9)}"
    print(_dim(_hdr))
    def _f(v: float) -> str:
        return f"{v:7.1f}"
    for r in results:
        if r.get("runs", 0) == 0:
            print(f"  {r['label'].ljust(14)}  {_dim('(no samples)')}")
            continue
        print(f"  {r['label'].ljust(14)}  {_green(_f(r['mean']))}  {_f(r['p50'])}  {_f(r['p95'])}  {_f(r['min'])}  {_f(r['max'])}")


def _short_model(name: str) -> str:
    """Shorten HF repos and local paths to a display-friendly name."""
    if not name:
        return ""
    parts = name.replace("\\", "/").rstrip("/").split("/")
    if parts[-1] in ("current", "main", "latest") and len(parts) > 1:
        return parts[-2]
    return parts[-1]


def _extract_flag(argstr: str, flag: str) -> str | None:
    """Pull `--flag VALUE` or `--flag=VALUE` out of a server's argv string."""
    toks = argstr.split()
    for i, t in enumerate(toks):
        if t == flag and i + 1 < len(toks):
            return toks[i + 1]
        if t.startswith(f"{flag}="):
            return t.split("=", 1)[1]
    return None


def _bench_show_options() -> int:
    """Fill-in-the-blank picker: print every valid `mlx benchmark <X>` target."""
    from mlxs.profiles import all_profiles as _all_profs

    servers = [s for s in _find_servers() if s.get("kind", "serve") == "serve"]
    profs = _all_profs()

    print(_bold("mlx benchmark") + _dim("  pick a target:"))
    print()

    if servers:
        print(_bold("  Running servers") + _dim("    (bench a specific port)"))
        for s in servers:
            port = str(s.get("port", "?"))
            model = _short_model(s.get("model", ""))
            draft = _extract_flag(s.get("args", ""), "--draft-model") or ""
            ndt = _extract_flag(s.get("args", ""), "--num-draft-tokens") or ""
            hint = model
            if draft:
                hint += f"  ← {_short_model(draft)}"
                if ndt:
                    hint += f" ×{ndt}"
            print(f"    {_cyan(port.ljust(20))}  {_dim(hint)}")
        print()
    else:
        print(_dim("  (no running servers — start one with `mlx serve <model>`)"))
        print()

    if profs:
        print(_bold("  Profiles") + _dim("    (bench against the matching running server)"))
        for p in profs:
            desc = p.description or _short_model(p.model or "")
            print(f"    {_cyan(p.name.ljust(20))}  {_dim(desc)}")
        print()

    print(_bold("  Shortcuts"))
    print(f"    {_cyan('all'.ljust(20))}  {_dim('every profile whose model has a running server')}")
    print(f"    {_cyan('servers'.ljust(20))}  {_dim('every running server, looped by port')}")
    print()

    print(_dim("Usage:  mlx benchmark <choice> [--runs N] [--tokens T] [--prompt '...']"))
    print(_dim("Advanced: mlx benchmark --mode v7|v5|adaptive   (full harness)"))
    return 0


def _cmd_bench_port(port: int, rest: list[str]) -> int:
    """Bench a single running server identified by port."""
    ap = argparse.ArgumentParser(prog=f"mlx benchmark {port}")
    ap.add_argument("--prompt", default="Count from 1 to 100, separated by commas.")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=256)
    args = ap.parse_args(rest)

    target = _resolve_server(str(port))
    if target is None:
        print(_red(f"no running server on port {port}"), file=sys.stderr)
        print(_dim("  run `mlx benchmark` with no args to see available targets"), file=sys.stderr)
        return 1
    host, port_n = target

    print(_bold("Benchmark") + _dim(f"  runs={args.runs}  max_tokens={args.tokens}  prompt={args.prompt[:40]!r}"))
    print()
    label = f":{port_n}"
    print(_bold(_cyan(f"[{label}]")) + _dim(f"  → {host}:{port_n}"))
    r = _bench_running_server(host, port_n,
        prompt=args.prompt, runs=args.runs, max_tokens=args.tokens, label=label)
    _print_bench_summary([r], head="port")
    return 0


def _cmd_bench_servers(rest: list[str]) -> int:
    """Bench every running server, looped by port."""
    ap = argparse.ArgumentParser(prog="mlx benchmark servers")
    ap.add_argument("--prompt", default="Count from 1 to 100, separated by commas.")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=256)
    args = ap.parse_args(rest)

    servers = [s for s in _find_servers() if s.get("kind", "serve") == "serve"]
    if not servers:
        print(_red("no running servers"), file=sys.stderr)
        return 1

    print(_bold("Benchmark") + _dim(f"  runs={args.runs}  max_tokens={args.tokens}  prompt={args.prompt[:40]!r}"))
    results: list[dict] = []
    for s in servers:
        try:
            port = int(s["port"])
        except (TypeError, ValueError):
            continue
        host = s.get("host", "127.0.0.1")
        if _server_health(host, port) is None:
            print(_dim(f"  skip :{port} (unhealthy)"))
            continue
        print()
        label = f":{port}"
        print(_bold(_cyan(f"[{label}]")) + _dim(f"  → {host}:{port}"))
        results.append(_bench_running_server(host, port,
            prompt=args.prompt, runs=args.runs, max_tokens=args.tokens, label=label))
    _print_bench_summary(results, head="port")
    return 0


# ── Socratic signal commands ─────────────────────────────────────────────
# `mlx signals [<port>]` and `mlx zones [<port>]` probe a live socratic-
# enabled server (started with `mlx serve <model> --socratic`) and print
# the forward-pass signal arrays / neurotransmitter-zone aggregates. The
# server only emits `internals` when --socratic is on; these commands
# detect absence and print an actionable hint rather than a KeyError.

_SIGNAL_STAT_KEYS = (
    "layer_stats",
    "attention_stats",
    "residual_stats",
    "gate_stats",
    "rmsnorm_stats",
    "q_proj_stats",
    "logit_lens_stats",
    "entropy_lens_stats",
    "spectral_stats",
)

# Zone spec copied from Socratic-tuner's TtLayerStat (see
# ~/Socratic-tuner/src-tauri/src/commands/torch_tuner.rs). Ranges here
# are fractions of total layer count so we degrade gracefully on smaller
# models — the full 80-layer spec maps exactly to these fractions.
_ZONE_SPEC = (
    # (label_short, label_long, frac_start, frac_end, color_fn_name, meaning)
    ("GLU",  "glutamate",     0.000, 0.125, "cyan",    "excitation / token-level attention"),
    ("GABA", "GABA",          0.125, 0.250, "blue",    "inhibition / suppression"),
    ("ACh",  "acetylcholine", 0.250, 0.625, "green",   "attention / focus"),
    ("NE",   "norepinephrine",0.625, 0.875, "yellow",  "salience / novelty"),
    ("DA",   "dopamine",      0.875, 1.000, "magenta", "reward / learning signal"),
)


def _signal_request_body(prompt: str, max_tokens: int) -> dict:
    """Build the /v1/chat/completions body that triggers signal emission.

    Setting any SIGNAL_KEYS member switches the socratic handler into
    `handle_socratic_completion` mode (see mlx-lm/mlx_lm/socratic_handler.py:109).
    We enable every signal stream we want to read back plus zone-level
    layer_stats via signal_level="zones" + return_kv_cache=True.
    """
    return {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        "signal_level": "zones",
        "return_kv_cache": True,
        "return_residual": True,
        "return_gate": True,
        "return_rmsnorm": True,
        "return_q_proj": True,
        "return_logit_lens": True,
        "return_entropy_lens": True,
        "return_spectral": True,
        "return_attention": True,
    }


def _signal_probe(host: str, port: int, *, prompt: str, max_tokens: int,
                  timeout: float = 120.0) -> tuple[dict | None, str | None]:
    """POST a signal-enabled completion, return (internals_dict, error).

    Returns (None, err) if the server rejected the request or is
    unreachable. Returns ({}, None) if the call succeeded but no
    internals were emitted (server is NOT --socratic enabled).
    """
    import json as _json
    import urllib.request as _ureq
    import urllib.error as _uerr

    body = _json.dumps(_signal_request_body(prompt, max_tokens)).encode()
    req = _ureq.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with _ureq.urlopen(req, timeout=timeout) as r:
            resp = _json.loads(r.read().decode())
    except _uerr.HTTPError as e:
        return None, f"HTTP {e.code}: {e.reason}"
    except Exception as e:
        return None, str(e)
    internals = resp.get("internals")
    if not isinstance(internals, dict):
        return {}, None
    return internals, None


def _signal_hint_no_socratic(port: int, cmd: str) -> None:
    """Print an actionable hint when the target server isn't --socratic."""
    print(_yellow(f"[{cmd}] server on :{port} is not emitting internals"),
          file=sys.stderr)
    print(_dim("  start a socratic-enabled server:  ") +
          _cyan(f"mlx serve <model> --socratic"), file=sys.stderr)
    print(_dim("  or probe a different port:        ") +
          _cyan(f"mlx {cmd} <port>"), file=sys.stderr)


def _signal_array_summary(arr: list) -> dict:
    """Reduce a stats array to {shape, n, min, max, mean, head}.

    Each element of the list is typically a dict of floats (one per
    layer). We look for the first numeric field and summarise it;
    if the element is already a flat float, we summarise directly.
    """
    if not arr or not isinstance(arr, list):
        return {"shape": [0], "n": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "head": []}
    first = arr[0]
    if isinstance(first, dict):
        numeric_keys = [k for k, v in first.items()
                        if isinstance(v, (int, float)) and k != "layer_idx"]
        key = numeric_keys[0] if numeric_keys else None
        if key is None:
            return {"shape": [len(arr)], "n": len(arr),
                    "min": 0.0, "max": 0.0, "mean": 0.0,
                    "head": arr[:3]}
        vals = [float(e.get(key, 0.0)) for e in arr if isinstance(e, dict)]
        return {
            "shape": [len(arr), len(first)],
            "n": len(vals),
            "min": min(vals) if vals else 0.0,
            "max": max(vals) if vals else 0.0,
            "mean": (sum(vals) / len(vals)) if vals else 0.0,
            "head": [round(v, 5) for v in vals[:5]],
            "key": key,
        }
    if isinstance(first, (int, float)):
        vals = [float(x) for x in arr]
        return {
            "shape": [len(arr)],
            "n": len(vals),
            "min": min(vals), "max": max(vals),
            "mean": sum(vals) / len(vals),
            "head": [round(v, 5) for v in vals[:5]],
        }
    return {"shape": [len(arr)], "n": len(arr),
            "min": 0.0, "max": 0.0, "mean": 0.0,
            "head": arr[:3]}


def _cmd_signals(argv: list[str]) -> int:
    """Probe a live server for the 9 forward-pass signal arrays."""
    ap = argparse.ArgumentParser(
        prog="mlx signals",
        description="Print forward-pass signal arrays from a socratic-enabled server.",
    )
    ap.add_argument("port", nargs="?", default=None,
                    help="server port or alias (defaults to first running server)")
    ap.add_argument("--prompt", default="ping",
                    help="prompt to send (default: 'ping')")
    ap.add_argument("--tokens", type=int, default=8,
                    help="max_tokens for the probe (default: 8)")
    ap.add_argument("--last", action="store_true",
                    help="attempt to read the last turn's signals from the server")
    args = ap.parse_args(argv)

    target = _resolve_server(args.port) if args.port else _resolve_server(None)
    if target is None:
        print(_red(f"[signals] no running server matches {args.port!r}"
                   if args.port else "[signals] no running server"),
              file=sys.stderr)
        print(_dim("  list servers:  ") + _cyan("mlx status"), file=sys.stderr)
        return 1
    host, port = target

    # --last: try /v1/generation_internals. If that 404s or comes back
    # with {"internals": None}, fall back to a live probe below.
    if args.last:
        import json as _json
        import urllib.request as _ureq
        import urllib.error as _uerr
        try:
            req = _ureq.Request(
                f"http://{host}:{port}/v1/generation_internals",
                data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            with _ureq.urlopen(req, timeout=5) as r:
                last = _json.loads(r.read().decode())
            if last.get("internals") is not None:
                print(_bold(_cyan(f"[signals] :{port}")) +
                      _dim(f"  last turn  ({last.get('num_tokens', 0)} tokens)"))
                gen = last.get("internals", {})
                for key in ("keys", "values"):
                    if key in gen:
                        summ = _signal_array_summary(gen[key])
                        mean_str = _green(f"{summ['mean']:.5f}")
                        min_str = f"{summ['min']:.5f}"
                        max_str = f"{summ['max']:.5f}"
                        print(f"  {_bold(key.ljust(20))}  shape={summ['shape']}  "
                              f"mean={mean_str}  min={min_str}  max={max_str}")
                zs = last.get("zone_summary", {})
                if zs:
                    print(_dim(f"  zone_summary={zs}"))
                return 0
            # else fall through to live probe
            print(_dim("[signals] no cached turn — running a live probe..."))
        except _uerr.HTTPError:
            print(_dim("[signals] /v1/generation_internals not available — live probe"))
        except Exception:
            # TODO: per-server "last turn" cache (skip for now)
            pass

    # Live probe
    print(_bold(_cyan(f"[signals] :{port}")) +
          _dim(f"  → {host}:{port}  prompt={args.prompt!r}  max_tokens={args.tokens}"))
    internals, err = _signal_probe(host, port, prompt=args.prompt, max_tokens=args.tokens)
    if internals is None:
        print(_red(f"[signals] request failed: {err}"), file=sys.stderr)
        return 1
    if not internals:
        _signal_hint_no_socratic(port, "signals")
        return 1

    # Pretty-print each of the 9 stat arrays
    hits = 0
    for key in _SIGNAL_STAT_KEYS:
        arr = internals.get(key)
        if not arr:
            print(f"  {_dim(key.ljust(20))}  {_dim('(not emitted)')}")
            continue
        hits += 1
        summ = _signal_array_summary(arr)
        shape_s = "x".join(str(s) for s in summ["shape"])
        field = _dim(f"[{summ.get('key', 'val')}]") if "key" in summ else ""
        mean_str = _green(f"{summ['mean']:.5f}")
        print(f"  {_bold(key.ljust(20))}  shape={_cyan(shape_s)}  "
              f"n={summ['n']}  mean={mean_str}  "
              f"min={summ['min']:.5f}  max={summ['max']:.5f} {field}")
        if summ["head"]:
            head = ", ".join(str(v) for v in summ["head"])
            print(f"    {_dim('head:')} {_dim(head)}")
    if hits == 0:
        _signal_hint_no_socratic(port, "signals")
        return 1
    return 0


def _zone_bands(num_layers: int) -> list[tuple[str, str, int, int, str, str]]:
    """Resolve fractional zone ranges to concrete [start, end) layer indices.

    For a 40-layer model: GLU=[0,5) GABA=[5,10) ACh=[10,25) NE=[25,35) DA=[35,40).
    For 80 layers this matches the spec exactly.
    """
    bands: list[tuple[str, str, int, int, str, str]] = []
    for short, long, frac_s, frac_e, color, meaning in _ZONE_SPEC:
        start = int(round(frac_s * num_layers))
        end = int(round(frac_e * num_layers))
        if end <= start:
            end = min(start + 1, num_layers)
        bands.append((short, long, start, end, color, meaning))
    return bands


def _zone_aggregate(layer_stats: list[dict],
                    entropy_lens: list[dict] | None) -> tuple[int, list[dict]]:
    """Aggregate layer_stats into the 5 neurotransmitter zones.

    Returns (num_layers, [{label_short, label_long, range, mean, max,
    entropy, color, meaning}]). Per-layer "mean" is the average of
    mean_abs_k and mean_abs_v; "max" is max_abs; "entropy" is looked
    up from entropy_lens_stats if available, else 0.
    """
    n = len(layer_stats)
    if n == 0:
        return 0, []

    # Build a layer_idx → {mean, max, entropy} lookup.
    per_layer: dict[int, dict[str, float]] = {}
    for ls in layer_stats:
        if not isinstance(ls, dict):
            continue
        idx = int(ls.get("layer_idx", 0))
        mk = float(ls.get("mean_abs_k", 0.0))
        mv = float(ls.get("mean_abs_v", 0.0))
        per_layer[idx] = {
            "mean": (mk + mv) / 2.0,
            "max":  float(ls.get("max_abs", 0.0)),
            "entropy": 0.0,
        }
    if entropy_lens:
        for e in entropy_lens:
            if not isinstance(e, dict):
                continue
            idx = int(e.get("layer_idx", 0))
            ent = None
            for k in ("entropy", "mean_entropy", "value", "ent"):
                if k in e and isinstance(e[k], (int, float)):
                    ent = float(e[k])
                    break
            if ent is not None and idx in per_layer:
                per_layer[idx]["entropy"] = ent

    def _mean(xs: list[float]) -> float:
        return (sum(xs) / len(xs)) if xs else 0.0

    out: list[dict] = []
    for short, long, start, end, color, meaning in _zone_bands(n):
        idxs = [i for i in per_layer.keys() if start <= i < end]
        means = [per_layer[i]["mean"] for i in idxs]
        maxes = [per_layer[i]["max"] for i in idxs]
        ents = [per_layer[i]["entropy"] for i in idxs]
        out.append({
            "label_short": short,
            "label_long":  long,
            "range":       f"[{start}..{end})",
            "n":           len(idxs),
            "mean":        _mean(means),
            "max":         _mean(maxes),
            "entropy":     _mean(ents),
            "color":       color,
            "meaning":     meaning,
        })
    return n, out


def _cmd_zones(argv: list[str]) -> int:
    """Aggregate layer_stats into the 5 neurotransmitter zones."""
    ap = argparse.ArgumentParser(
        prog="mlx zones",
        description="Show neurotransmitter-analog zone aggregates from a socratic server.",
    )
    ap.add_argument("port", nargs="?", default=None,
                    help="server port or alias (defaults to first running server)")
    ap.add_argument("--prompt", default="Count from 1 to 5.",
                    help="prompt to send (default: 'Count from 1 to 5.')")
    ap.add_argument("--tokens", type=int, default=24,
                    help="max_tokens for the probe (default: 24)")
    args = ap.parse_args(argv)

    target = _resolve_server(args.port) if args.port else _resolve_server(None)
    if target is None:
        print(_red(f"[zones] no running server matches {args.port!r}"
                   if args.port else "[zones] no running server"),
              file=sys.stderr)
        print(_dim("  list servers:  ") + _cyan("mlx status"), file=sys.stderr)
        return 1
    host, port = target

    print(_bold(_cyan(f"[zones] :{port}")) +
          _dim(f"  → {host}:{port}  prompt={args.prompt!r}"))
    internals, err = _signal_probe(host, port, prompt=args.prompt, max_tokens=args.tokens)
    if internals is None:
        print(_red(f"[zones] request failed: {err}"), file=sys.stderr)
        return 1
    if not internals:
        _signal_hint_no_socratic(port, "zones")
        return 1

    layer_stats = internals.get("layer_stats") or []
    if not layer_stats:
        print(_red("[zones] server returned internals but layer_stats is empty"),
              file=sys.stderr)
        print(_dim("  ensure the server is --socratic and the request signal_level='zones'"),
              file=sys.stderr)
        return 1

    num_layers, zones = _zone_aggregate(layer_stats, internals.get("entropy_lens_stats"))

    colors = {
        "cyan": _cyan, "blue": _blue, "green": _green,
        "yellow": _yellow, "magenta": _magenta,
    }
    da_score = 0.0
    for z in zones:
        if z["label_short"] == "DA":
            da_score = z["mean"]
            break

    header = (_bold("zone".ljust(6)) + _bold("label".ljust(16)) +
              _bold("range".ljust(12)) + _bold("n".rjust(4)) +
              _bold("mean".rjust(11)) + _bold("max".rjust(11)) +
              _bold("entropy".rjust(11)))
    print()
    print(_dim(f"  model has {num_layers} layers"))
    print("  " + header)
    print("  " + _dim("-" * (6 + 16 + 12 + 4 + 11 + 11 + 11)))
    for z in zones:
        color = colors.get(z["color"], _cyan)
        is_da = z["label_short"] == "DA"
        row = (color(z["label_short"].ljust(6)) +
               z["label_long"].ljust(16) +
               _dim(z["range"].ljust(12)) +
               str(z["n"]).rjust(4) +
               f"{z['mean']:>11.5f}" +
               f"{z['max']:>11.5f}" +
               f"{z['entropy']:>11.5f}")
        if is_da:
            row = _magenta(_bold(row))
        print("  " + row)
        print("  " + _dim(" " * 6 + z["meaning"]))
    print()
    print(f"  {_bold('DA score (learning-moment proxy):')} "
          f"{_magenta(_bold(f'{da_score:.5f}'))}")
    return 0


def _cmd_extract(argv: list[str]) -> int:
    from mlxs.tools.extract import main as extract_main
    sys.argv = ["mlx-extract"] + argv
    extract_main()
    return 0


# ── Training-candidate pipeline (Socratic-tuner absorption) ──────────────
#
# Core loop from ~/Socratic-tuner, distilled:
#   1. Chat with a socratic-enabled server (--socratic on mlx-lm).
#   2. Each response carries `internals.zone_summary.da` + `internals.layer_stats`.
#   3. Compute a dopamine-analog score:
#         da_score = internals.zone_summary.da
#                    fallback = _zone_aggregate(layer_stats).DA.mean
#      (Socratic-tuner's full formula is 0.5·f(Q)+0.25·N+0.25·f(C); the zone
#      DA average is our MVP proxy and already the bulk of that signal.)
#   4. If da_score > threshold (default 0.10), queue the turn in
#      ~/.mlx/candidates.jsonl.
#   5. `mlx train apply` drains the queue into {prompt,completion} rows and
#      hands them to `python -m mlx_lm.lora --train`.

_TRAIN_QUEUE_PATH = Path.home() / ".mlx" / "candidates.jsonl"
_TRAIN_OUT_ROOT = Path.home() / ".mlx" / "train"
_TRAIN_DEFAULT_THRESHOLD = 0.10


def _train_queue_path() -> Path:
    _TRAIN_QUEUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return _TRAIN_QUEUE_PATH


def _train_probe_socratic(host: str, port: int) -> tuple[bool, str | None]:
    """Return (is_socratic, model_name_or_none).

    Reuses `_signal_probe` — if the server omits the `internals` block, it's
    not --socratic. /health supplies the model tag used for queue records.
    """
    model_name: str | None = None
    h = _server_health(host, port)
    if isinstance(h, dict):
        model_name = (
            h.get("model")
            or h.get("model_path")
            or h.get("active_model")
            or None
        )
    internals, _ = _signal_probe(host, port, prompt="ok", max_tokens=1, timeout=30.0)
    if internals is None:
        return (False, model_name)
    is_socratic = bool(internals)  # empty dict == request OK but no internals
    return (is_socratic, model_name)


def _train_post_chat(host: str, port: int, messages: list[dict], *,
                     max_tokens: int = 512, timeout: float = 600.0) -> dict | None:
    """POST a socratic chat completion with signal flags on. Returns parsed JSON or None."""
    import json as _json
    import urllib.request as _ureq
    import urllib.error as _uerr

    # Use the same body shape that _signal_probe uses, then swap in full messages.
    body = _signal_request_body(prompt="", max_tokens=max_tokens)
    body["messages"] = messages
    body.pop("prompt", None)
    data = _json.dumps(body).encode()
    req = _ureq.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with _ureq.urlopen(req, timeout=timeout) as r:
            return _json.loads(r.read().decode() or "{}")
    except (_uerr.URLError, _uerr.HTTPError, TimeoutError, OSError, ValueError):
        return None


def _train_score_response(payload: dict) -> tuple[float, dict]:
    """Compute (da_score, zones_dict) from a socratic chat completion response.

    Priority:
      1. internals.zone_summary.da (emitted by signal_level="zones")
      2. _zone_aggregate(layer_stats) DA band mean (layers [0.875..1.0))
      3. 0.0 if neither is available
    """
    internals = payload.get("internals") or {}
    zs = internals.get("zone_summary") or {}
    zones = {
        "glu":  float(zs.get("glu", 0.0)  or 0.0),
        "gaba": float(zs.get("gaba", 0.0) or 0.0),
        "ach":  float(zs.get("ach", 0.0)  or 0.0),
        "ne":   float(zs.get("ne", 0.0)   or 0.0),
        "da":   float(zs.get("da", 0.0)   or 0.0),
    }
    da_score = zones["da"]

    if da_score == 0.0:
        layer_stats = internals.get("layer_stats") or []
        if layer_stats:
            _, agg = _zone_aggregate(layer_stats, internals.get("entropy_lens_stats"))
            for z in agg:
                label = z.get("label_short", "").lower()
                if label in zones and zones[label] == 0.0:
                    zones[label] = float(z.get("mean", 0.0))
            da_score = zones["da"]

    return (float(da_score), zones)


def _train_extract_assistant(payload: dict) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    msg = (choices[0] or {}).get("message") or {}
    return str(msg.get("content", "") or "")


def _train_queue_append(record: dict) -> None:
    import json as _json
    qp = _train_queue_path()
    with qp.open("a", encoding="utf-8") as fh:
        fh.write(_json.dumps(record, ensure_ascii=False) + "\n")


def _train_load_queue(path: Path) -> tuple[list[dict], int]:
    """Read candidates JSONL. Returns (records, malformed_count)."""
    import json as _json
    records: list[dict] = []
    bad = 0
    if not path.exists():
        return (records, 0)
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = _json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
                else:
                    bad += 1
            except Exception:
                bad += 1
    return (records, bad)


def _train_messages_to_pair(messages: list[dict]) -> tuple[str, str] | None:
    """Convert a message list to a (prompt, completion) pair for mlx_lm.lora.

    Completion = last assistant turn. Prompt = earlier turns, role-tagged.
    Returns None if there's no assistant content.
    """
    assistant_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if (messages[i] or {}).get("role") == "assistant":
            assistant_idx = i
            break
    if assistant_idx < 0:
        return None
    completion = str(messages[assistant_idx].get("content", "") or "").strip()
    if not completion:
        return None
    parts: list[str] = []
    for m in messages[:assistant_idx]:
        role = (m or {}).get("role", "user")
        content = str((m or {}).get("content", "") or "").strip()
        if not content:
            continue
        parts.append(f"{role}: {content}")
    if not parts:
        return None
    return ("\n\n".join(parts) + "\n\nassistant:", completion)


def _cmd_train_candidates(argv: list[str]) -> int:
    """mlx train-candidates — queue high-DA chat turns for LoRA training.

    Mode A (POLL): reads prompts from --prompt-file, --session replay, or
    interactive stdin; scores each response's `internals.zone_summary.da`;
    queues turns with da > threshold in ~/.mlx/candidates.jsonl.

    Mode B (WATCH session-autosave): TODO.
    """
    import time as _time

    ap = argparse.ArgumentParser(
        prog="mlx train-candidates",
        description="Queue high-DA chat turns for LoRA training.",
    )
    ap.add_argument("--port", default=None, help="Target server alias/port (auto if omitted)")
    ap.add_argument("--threshold", type=float, default=_TRAIN_DEFAULT_THRESHOLD,
                    help=f"DA threshold for queueing (default {_TRAIN_DEFAULT_THRESHOLD})")
    ap.add_argument("--prompt-file", default=None,
                    help="Read prompts line-by-line from this file (one per turn)")
    ap.add_argument("--session", default=None,
                    help="Replay a saved session JSON and score each user turn")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--system", default=None, help="Optional system prompt prepended")
    args = ap.parse_args(argv)

    resolved = _resolve_server(args.port, kind="serve")
    if resolved is None:
        print(_red("[train-candidates] no running mlx serve found"), file=sys.stderr)
        if args.port:
            print(_dim(f"  (looked for alias/port: {args.port})"), file=sys.stderr)
        return 1
    host, port = resolved

    is_socratic, model_name = _train_probe_socratic(host, port)
    if not is_socratic:
        model_hint = model_name or "<model>"
        print(_red(f"[train-candidates] server on :{port} is not socratic-enabled; "
                   f"start with: mlx serve {model_hint} --socratic"), file=sys.stderr)
        return 1

    qp = _train_queue_path()
    print(_bold(_cyan("[train-candidates]")) + _dim(f" → {host}:{port}"))
    print(_dim(f"  model={model_name or '?'}  threshold={args.threshold}  queue={qp}"))

    prompt_stream: list[str] = []
    from_session_messages: list[list[dict]] = []

    if args.session:
        messages = _session_load(args.session)
        if not messages:
            print(_red(f"[train-candidates] session '{args.session}' not found or empty"),
                  file=sys.stderr)
            return 1
        prefix: list[dict] = []
        if args.system:
            prefix.append({"role": "system", "content": args.system})
        for m in messages:
            role = (m or {}).get("role")
            if role == "user":
                from_session_messages.append(prefix + [dict(m)])
            if role in ("user", "assistant", "system"):
                prefix.append(dict(m))
    elif args.prompt_file:
        try:
            with open(args.prompt_file, "r", encoding="utf-8") as fh:
                prompt_stream = [ln.rstrip("\n") for ln in fh if ln.strip()]
        except OSError as e:
            print(_red(f"[train-candidates] cannot read prompt file: {e}"), file=sys.stderr)
            return 1
        if not prompt_stream:
            print(_yellow("[train-candidates] prompt file is empty"), file=sys.stderr)
            return 0

    kept = 0
    skipped = 0
    errors = 0
    total = 0

    def _process(messages: list[dict]) -> None:
        nonlocal kept, skipped, errors, total
        total += 1
        t0 = _time.time()
        payload = _train_post_chat(host, port, messages, max_tokens=args.max_tokens)
        if payload is None:
            errors += 1
            print(_red(f"  [{total}] request failed"))
            return
        da, zones = _train_score_response(payload)
        assistant_text = _train_extract_assistant(payload)
        usage = payload.get("usage") or {}
        turn_messages = list(messages)
        if assistant_text:
            turn_messages.append({"role": "assistant", "content": assistant_text})
        if da > args.threshold:
            record = {
                "ts": _time.time(),
                "port": port,
                "target_model": model_name or payload.get("model") or "unknown",
                "messages": turn_messages,
                "da": da,
                "zones": zones,
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            }
            _train_queue_append(record)
            kept += 1
            tag = _green("KEEP")
        else:
            skipped += 1
            tag = _dim("skip")
        dt = _time.time() - t0
        preview = assistant_text.strip().splitlines()[0][:64] if assistant_text else ""
        print(f"  [{total}] {tag} da={da:.4f} "
              f"(glu={zones['glu']:.3f} gaba={zones['gaba']:.3f} "
              f"ach={zones['ach']:.3f} ne={zones['ne']:.3f}) "
              f"{dt:.1f}s  {_dim(preview)}")

    try:
        if from_session_messages:
            for msgs in from_session_messages:
                _process(msgs)
        elif prompt_stream:
            sysmsg = [{"role": "system", "content": args.system}] if args.system else []
            for p in prompt_stream:
                _process(sysmsg + [{"role": "user", "content": p}])
        else:
            print(_dim("  (interactive: prompt per line; Ctrl-D to finish)"))
            sysmsg = [{"role": "system", "content": args.system}] if args.system else []
            while True:
                try:
                    line = input("▸ ")
                except EOFError:
                    print()
                    break
                except KeyboardInterrupt:
                    print()
                    break
                line = line.strip()
                if not line:
                    continue
                _process(sysmsg + [{"role": "user", "content": line}])
    finally:
        print()
        print(_bold(f"[train-candidates] kept={kept} skipped={skipped} "
                    f"errors={errors} total={total}"))
        print(_dim(f"  queue: {qp}"))

    return 0 if errors == 0 else 2


def _cmd_train(argv: list[str]) -> int:
    """mlx train apply — drain ~/.mlx/candidates.jsonl into a LoRA training run."""
    import json as _json
    import shutil as _shutil
    import time as _time

    if not argv:
        print(_yellow("usage: mlx train apply [--model M] [--iters N] [--dry-run]"),
              file=sys.stderr)
        return 2
    sub = argv[0]
    rest = argv[1:]
    if sub != "apply":
        print(_red(f"[train] unknown subcommand: {sub}"), file=sys.stderr)
        print(_yellow("usage: mlx train apply [--model M] [--iters N] [--dry-run]"),
              file=sys.stderr)
        return 2

    ap = argparse.ArgumentParser(
        prog="mlx train apply",
        description="Consume ~/.mlx/candidates.jsonl and run mlx_lm.lora.",
    )
    ap.add_argument("--model", default=None,
                    help="Filter/override target model (must match target_model in queue)")
    ap.add_argument("--iters", type=int, default=200, help="LoRA iterations (default 200)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Only emit the command; do not run it")
    args = ap.parse_args(rest)

    qp = _train_queue_path()
    records, bad = _train_load_queue(qp)
    if bad:
        print(_yellow(f"[train] skipped {bad} malformed line(s) in {qp}"), file=sys.stderr)
    if not records:
        print(_yellow(f"[train] no candidates in {qp} — nothing to do"))
        return 0

    from collections import Counter as _Counter
    model_counts = _Counter(r.get("target_model", "unknown") for r in records)
    chosen_model: str | None = args.model
    if chosen_model is None:
        if len(model_counts) == 1:
            chosen_model = next(iter(model_counts))
        else:
            print(_yellow("[train] multiple target models in queue:"), file=sys.stderr)
            for m, c in model_counts.most_common():
                print(_dim(f"    {c:>4}x {m}"), file=sys.stderr)
            print(_yellow("        pass --model M to filter"), file=sys.stderr)
            return 1
    filtered = [r for r in records if r.get("target_model") == chosen_model]
    if not filtered:
        print(_red(f"[train] no candidates matched --model {chosen_model}"), file=sys.stderr)
        return 1

    ts = _time.strftime("%Y%m%dT%H%M%S")
    outdir = _TRAIN_OUT_ROOT / ts
    outdir.mkdir(parents=True, exist_ok=True)
    data_path = outdir / "data.jsonl"
    manifest_path = outdir / "manifest.json"

    written = 0
    with data_path.open("w", encoding="utf-8") as fh:
        for r in filtered:
            pair = _train_messages_to_pair(r.get("messages") or [])
            if pair is None:
                continue
            prompt, completion = pair
            fh.write(_json.dumps({"prompt": prompt, "completion": completion},
                                 ensure_ascii=False) + "\n")
            written += 1

    if written == 0:
        print(_red("[train] no usable (prompt,completion) pairs produced"), file=sys.stderr)
        return 1

    manifest = {
        "created_at": ts,
        "queue_path": str(qp),
        "target_model": chosen_model,
        "n_records_total": len(records),
        "n_records_selected": len(filtered),
        "n_pairs_written": written,
        "iters": args.iters,
        "candidates": filtered,
    }
    manifest_path.write_text(_json.dumps(manifest, indent=2, ensure_ascii=False))

    cmd = (f"python -m mlx_lm.lora --model {chosen_model} --train "
           f"--data {data_path} --iters {args.iters}")

    print(_bold(_cyan("[train apply]")))
    print(_dim(f"  model:    {chosen_model}"))
    print(_dim(f"  data:     {data_path}  ({written} pairs)"))
    print(_dim(f"  manifest: {manifest_path}"))
    print(_dim(f"  iters:    {args.iters}"))
    print()
    print(_bold("  command:"))
    print(f"    {_green(cmd)}")
    print()

    if args.dry_run:
        print(_yellow("[train] --dry-run: command NOT executed"))
        return 0

    run_log = outdir / "run.log"
    print(_bold(_cyan(f"[train apply] running -> {run_log}")))
    proc = None
    rc = 0
    try:
        with run_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lf.write(line)
            rc = proc.wait()
    except FileNotFoundError as e:
        print(_red(f"[train] failed to launch mlx_lm.lora: {e}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        print(_red("[train] interrupted"), file=sys.stderr)
        return 130

    if rc != 0:
        print(_red(f"[train] mlx_lm.lora exited {rc}; queue NOT archived"), file=sys.stderr)
        return rc

    try:
        consumed = outdir / "consumed.jsonl"
        _shutil.move(str(qp), str(consumed))
        qp.touch()  # fresh empty queue
        print(_green(f"[train] archived queue -> {consumed}"))
    except OSError as e:
        print(_yellow(f"[train] archive failed (training still succeeded): {e}"),
              file=sys.stderr)
    return 0


def _cmd_gen(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mlx generate", description="One-shot MTP generation")
    ap.add_argument("--model", default="mlx-community/Qwen3.5-27B-4bit")
    ap.add_argument("--weights", default=None, help="Path to mtp_weights.safetensors")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args(argv)

    import mlx_lm
    from mlxs.kernels import patch_model, load_mtp, mtp_generate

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

_SOFT_TOOLS_ADDENDUM = """

You have access to tools you can invoke naturally, mid-thought, by writing a call block:

<call>{"tool": "ls", "path": "."}</call>
<call>{"tool": "read", "path": "/some/file.py", "offset": 0, "limit": 40}</call>
<call>{"tool": "grep", "pattern": "def main", "path": ".", "include": "*.py"}</call>
<call>{"tool": "find", "pattern": "*.json", "root": "."}</call>
<call>{"tool": "write", "path": "/tmp/out.txt", "content": "hello"}</call>

After a call block, execution pauses and resumes with the result injected as <result>...</result>.
Use tools the moment they'd help — mid-sentence, mid-reasoning, anywhere. You do not need to \
announce that you're using a tool or stop what you're doing. Just write the call and continue."""

_SERVER_PATTERN = re.compile(
    # Match any of:
    #   - python -m mlxs serve ...      (-m <package> form; no dot)
    #   - python -m mlxs.cli serve ...
    #   - python -m mlxs.server
    #   - python -m mlxs proxy ...      (in-tree Claude Messages proxy)
    #   - python -m mlxs.proxy ...
    #   - mlx serve ... / mlx proxy ...    (via the /opt/homebrew/bin/mlx wrapper)
    #   - python -m mlx_lm server / mlx_lm.server
    #   - legacy serve_mtp.py / mlx-qwen-mtp/server.py
    #   - llama-server / llama.cpp (llamacpp backend)
    r"(mlxs\.server"
    r"|mlxs\.proxy"
    r"|mlxs\.cli\b.*\b(serve|proxy)\b"
    r"|\bmlxs\s+(serve|proxy)\b"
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
                seen_pids.add(pid_i)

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
        print(_dim("  start one:  mlx serve <model>"))
        return 0

    _render_servers(servers, verbose=args.verbose)
    return 0


def _shortname_for(model: str) -> str:
    from mlxs.models_registry import all_presets, by_repo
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

    def _summary_line(s: dict, indent: int) -> str | None:
        """Compact one-liner of server config: ctx, MTP, draft."""
        if s.get("backend") == "remote":
            return None
        cfg = _parse_server_args(s.get("args", ""))
        parts: list[str] = []

        # Context window from model config.json, overridden by --max-kv-size
        ctx_len = _model_context_length(s.get("model", ""))
        kv_cap = cfg.get("--max-kv-size")
        if kv_cap and kv_cap.isdigit():
            parts.append(f"ctx={int(kv_cap):,}" + _dim(f"/{ctx_len:,}" if ctx_len else ""))
        elif ctx_len:
            parts.append(f"ctx={ctx_len:,}")

        # MTP — only meaningful on Qwen3.5 family (has trained MTP head).
        # For other models, heads don't exist, so the flags are irrelevant
        # regardless of what argv contains.
        model_l = (s.get("model", "") or "").lower()
        has_mtp_head = "qwen3.5" in model_l or "huihui" in model_l
        if not has_mtp_head:
            parts.append(_dim("mtp=n/a"))
        elif "--no-mtp" in cfg:
            parts.append(_dim("mtp=off"))
        else:
            heads = cfg.get("--mtp-heads", "5")
            chain = cfg.get("--mtp-chain", "5")
            conf = cfg.get("--mtp-conf-threshold", "0.6")
            parts.append(f"mtp=heads={heads}/chain={chain}/conf={conf}")

        # Classical spec decode
        draft = cfg.get("--draft-model")
        if draft:
            short = _shortname_for(draft)
            ndt = cfg.get("--num-draft-tokens", "3")
            parts.append(f"draft={short}/n={ndt}")
        else:
            parts.append(_dim("draft=off"))

        # Cache
        cache = cfg.get("--prompt-cache-limit")
        if cache:
            parts.append(_dim(f"cache={cache}"))

        return f"  {' ' * indent}  " + "  ".join(parts)

    rows = [(_display_name(s), str(s["port"]), s) for s in servers]
    name_w = max(len(r[0]) for r in rows)
    port_w = max(len(r[1]) for r in rows)
    for name, port, s in rows:
        print(f"  {_cyan(name.ljust(name_w))}  {_green(port.rjust(port_w))}  {_display_pid(s)}")
        summary = _summary_line(s, name_w + port_w + 2)
        if summary:
            print(summary)
        if verbose:
            print(_dim(f"  {' ' * name_w}  {s['args']}"))


def _parse_server_args(args_str: str) -> dict:
    """Extract key config values from a server's command-line args."""
    flags = [
        "--model", "--port", "--host", "--draft-model", "--num-draft-tokens",
        "--prompt-cache-limit", "--max-tokens", "--max-kv-size", "--temp", "--top-p",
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

    ctx_keys = ("max_position_embeddings", "max_seq_len", "n_positions")
    for c in candidates:
        try:
            data = _json.loads(c.read_text())
        except (OSError, ValueError, TypeError):
            continue
        # Top-level (Llama, pre-nested Qwen).
        for key in ctx_keys:
            if data.get(key) is not None:
                return int(data[key])
        # Nested under text_config (Qwen3.5 multi-modal-style configs).
        nested = data.get("text_config")
        if isinstance(nested, dict):
            for key in ctx_keys:
                if nested.get(key) is not None:
                    return int(nested[key])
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

    from mlxs.models_registry import all_presets, by_repo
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


def _cmd_cache(argv: list[str]) -> int:
    """mlx cache — export or inspect the live KV cache of a running server.

    Subcommands:
      save [alias] <path>   Export live KV cache to a .safetensors file
      status [alias]        Show KV cache statistics for a running server

    When called from outside a chat session, saves the most-recently-used cache entry.
    When called via /save-cache inside mlx chat, the full conversation is sent so the
    server can match the correct entry even under concurrent sessions.
    """
    import json as _json, urllib.request as _ureq, urllib.error as _uerr

    sub = argv[0] if argv else None
    if sub not in ("save", "load", "status", "snapshot"):
        print("usage: mlx cache <save|load|status|snapshot> [alias] [options]")
        print()
        print("  mlx cache save [alias] <path>        export live KV cache to .safetensors")
        print("  mlx cache load [alias] <path>        restore saved KV cache into running server")
        print("  mlx cache status [alias]             show cache stats")
        print("  mlx cache snapshot [alias] <name>    save KV cache + session together; resume later with mlx chat --session <name>")
        return 0

    # ── snapshot: save KV cache + session messages as one named artifact ───────
    if sub == "snapshot":
        rest_sn = argv[1:]
        alias_sn = rest_sn[0] if rest_sn and not rest_sn[0].startswith("-") and not rest_sn[0].startswith("/") else None
        name_args = rest_sn[1:] if alias_sn else rest_sn
        if not name_args:
            print(_red("usage: mlx cache snapshot [alias] <name>"), file=sys.stderr)
            return 1
        snap_name = name_args[0]
        force_lldb = "--lldb" in rest_sn

        target_sn = _resolve_server(alias_sn) if alias_sn else _resolve_server(None)
        if target_sn is None:
            print(_red("no running server found"), file=sys.stderr)
            return 1
        host_sn, port_sn = target_sn

        _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = str(_SESSIONS_DIR / f"{snap_name}.safetensors")

        # Save KV cache (endpoint → lldb fallback, with revival)
        payload = _json.dumps({"path": cache_path}).encode()
        req = _ureq.Request(
            f"http://{host_sn}:{port_sn}/v1/cache/save",
            data=payload, headers={"Content-Type": "application/json"}, method="POST",
        )
        kv_ok = False
        try:
            with _ureq.urlopen(req, timeout=120) as resp:
                result = _json.loads(resp.read())
            if result.get("saved"):
                kv_ok = True
                print(_dim(f"  KV cache → {cache_path}  ({result.get('tokens','?')} tokens)"))
            elif not force_lldb:
                print(_dim(f"  endpoint error: {result.get('error')} — trying lldb"))
        except _uerr.HTTPError as e:
            print(_dim(f"  endpoint HTTP {e.code} — trying lldb"))
        except Exception as e:
            print(_dim(f"  endpoint unreachable ({e}) — trying lldb"))

        if not kv_ok:
            # lldb path (same as cache save --lldb, including revival)
            rc = _cmd_cache(["save", f":{port_sn}" if alias_sn is None else alias_sn,
                              cache_path, "--lldb"])
            if rc != 0:
                return rc

        # Save session messages if there's a matching session file
        session_path = _SESSIONS_DIR / f"{snap_name}.json"
        if session_path.exists():
            print(_dim(f"  session  → {session_path}  (existing session preserved)"))
        else:
            # Write an empty session placeholder so mlx chat --session <name> finds it
            import json as _jj
            session_path.write_text(_jj.dumps([]))
            print(_dim(f"  session  → {session_path}  (new — start with: mlx chat --session {snap_name})"))

        print(_dim(f"  resume:    mlx chat --session {snap_name}"))
        return 0

    # ── resolve target server ──────────────────────────────────────────────────
    rest = argv[1:]
    alias_or_port = rest[0] if rest and not rest[0].startswith("-") and not rest[0].startswith("/") else None
    target = _resolve_server(alias_or_port) if alias_or_port else None
    if target is None:
        target = _resolve_server(None)  # first running server

    # If the "alias" didn't actually resolve to any server, it's a positional
    # argument for the sub-command, not an alias. Stop consuming it from rest.
    if alias_or_port and _resolve_server(alias_or_port) is None:
        alias_or_port = None

    # Auto-start for load: read the snapshot's saved model and spin up a matching server.
    if target is None and sub == "load":
        # Resolve the path argument the same way the load branch does to peek at metadata.
        _path_arg = rest[1] if (alias_or_port and len(rest) > 1) else (rest[0] if rest else None)
        _peek: Path | None = None
        if _path_arg:
            if "/" in _path_arg or Path(_path_arg).exists():
                _peek = Path(_path_arg).expanduser()
            else:
                _stem = _path_arg[:-len(".safetensors")] if _path_arg.endswith(".safetensors") else _path_arg
                for _cand in (
                    _SESSIONS_DIR / f"{_stem}.safetensors",
                    _LEGACY_DIR / f"{_stem}.safetensors",
                ):
                    if _cand.exists():
                        _peek = _cand
                        break
        if _peek and _peek.exists():
            try:
                import safetensors as _sf_pk
                _meta_pk = _sf_pk.safe_open(str(_peek), framework="numpy").metadata() or {}
                _saved_model = _meta_pk.get("model", "")
            except Exception:
                _saved_model = ""
            if _saved_model:
                from mlxs.models_registry import by_repo as _by_repo
                _preset = _by_repo(_saved_model)
                _launch_alias = _preset.alias if _preset else _saved_model
                print(_dim(f"[no server running — auto-starting {_launch_alias!r} for snapshot load]"))
                if _autostart_server(_launch_alias):
                    target = _resolve_server(_launch_alias) or _resolve_server(None)

    if target is None:
        print(_red("no running server found — start one with: mlx serve <model>"), file=sys.stderr)
        return 1
    host, port = target

    # ── status ─────────────────────────────────────────────────────────────────
    if sub == "status":
        try:
            req = _ureq.Request(f"http://{host}:{port}/v1/cache/status")
            with _ureq.urlopen(req, timeout=10) as resp:
                data = _json.loads(resp.read())
        except Exception as e:
            print(_red(f"could not reach server: {e}"), file=sys.stderr)
            return 1
        print(_bold("KV cache status") + _dim(f"  :{port}"))
        print(f"  entries           {data.get('entries', '?')} / {data.get('max_entries', '?')}")
        tok = data.get('total_cached_tokens', 0)
        mem = data.get('estimated_memory_bytes', 0)
        print(f"  cached tokens     {tok:,}")
        print(f"  estimated memory  {mem / 1e9:.2f} GB" if mem else f"  estimated memory  ?")
        return 0

    # ── load ───────────────────────────────────────────────────────────────────
    if sub == "load":
        ap = argparse.ArgumentParser(prog="mlx cache load")
        ap.add_argument("path", help="Name (resolved in sessions/legacy) or path to a .safetensors file")
        args_rest = rest[1:] if alias_or_port else rest
        try:
            args = ap.parse_args(args_rest)
        except SystemExit:
            return 1

        # Name → path resolution. If arg has a slash or the file exists as-is,
        # treat as a literal path. Otherwise search: sessions → legacy.
        _arg = args.path
        _candidates: list[Path] = []
        if "/" in _arg or Path(_arg).exists():
            _candidates = [Path(_arg).expanduser()]
        else:
            _stem = _arg[:-len(".safetensors")] if _arg.endswith(".safetensors") else _arg
            _candidates = [
                _SESSIONS_DIR / f"{_stem}.safetensors",
                _LEGACY_DIR / f"{_stem}.safetensors",
            ]

        resolved = next((p for p in _candidates if p.exists()), None)
        if resolved is None:
            print(_red(f"no snapshot found for '{_arg}'"), file=sys.stderr)
            print(_dim(f"  searched: " + "  ".join(str(p) for p in _candidates)), file=sys.stderr)
            return 1
        in_path = str(resolved.resolve())

        # Show what the cache file contains before sending it across.
        try:
            import safetensors as _sf
            import json as _jj
            _st = _sf.safe_open(in_path, framework="numpy")
            _meta = _st.metadata() or {}
            _saved_model = _meta.get("model", "unknown")
            _saved_tokens_n = len(_jj.loads(_meta["tokens"])) if "tokens" in _meta else "?"
            print(_dim(f"  cache: {Path(in_path).name}"))
            print(_dim(f"  model: {_saved_model}"))
            print(_dim(f"  tokens: {_saved_tokens_n}"))
        except Exception:
            pass  # metadata preview is best-effort

        payload = _json.dumps({"path": in_path}).encode()
        req = _ureq.Request(
            f"http://{host}:{port}/v1/cache/load",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # Estimate the transfer size so the spinner is meaningful
        try:
            _sz_gb = Path(in_path).stat().st_size / 1e9
            _spin_msg = f"loading KV cache ({_sz_gb:.2f} GB → GPU)"
        except OSError:
            _spin_msg = "loading KV cache"
        try:
            with _Spinner(_dim(_spin_msg)):
                with _ureq.urlopen(req, timeout=600) as resp:
                    result = _json.loads(resp.read())
            if result.get("loaded"):
                tok = result.get("tokens", "?")
                print(_dim(f"[KV cache loaded → {tok} tokens warm in server :{port}]"))
                print(_dim(f"  first request matching that token prefix skips reprocessing"))
            else:
                err = result.get("error", "unknown")
                print(_red(f"load failed: {err}"), file=sys.stderr)
                if "mismatch" in err:
                    print(_dim("  use the same model the cache was saved from, or start a matching server"), file=sys.stderr)
                return 1
        except _uerr.HTTPError as e:
            body = e.read().decode()
            print(_red(f"HTTP {e.code}: {body}"), file=sys.stderr)
            return 1
        except Exception as e:
            print(_red(f"could not reach server: {e}"), file=sys.stderr)
            return 1
        return 0

    # ── save ───────────────────────────────────────────────────────────────────
    # mlx cache save [alias] <path> [--lldb]
    import shlex as _shlex
    ap = argparse.ArgumentParser(prog="mlx cache save")
    ap.add_argument("path", help="output path (.safetensors)")
    ap.add_argument("--lldb", action="store_true",
                    help="force lldb process injection (skip endpoint; for stock/pre-fork servers)")
    args_rest = rest[1:] if alias_or_port else rest
    try:
        args = ap.parse_args(args_rest)
    except SystemExit:
        return 1

    out = str(Path(args.path).expanduser().resolve())
    if not out.endswith(".safetensors"):
        out += ".safetensors"

    # Method 1: fork endpoint
    if not args.lldb:
        payload = _json.dumps({"path": out}).encode()
        req = _ureq.Request(
            f"http://{host}:{port}/v1/cache/save",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _ureq.urlopen(req, timeout=120) as resp:
                result = _json.loads(resp.read())
            if result.get("saved"):
                tok = result.get("tokens", "?")
                size = Path(out).stat().st_size / 1e9 if Path(out).exists() else 0
                print(_dim(f"[KV cache saved → {out}]"))
                print(_dim(f"  tokens: {tok}   size: {size:.2f} GB"))
                print(_dim(f"  reload: mlx_lm generate --prompt-cache-file {out} --prompt '...'"))
                return 0
            else:
                err = result.get("error", "unknown")
                if "no cache" in err.lower():
                    print(_red(f"server has no cached entries yet — run a query first"), file=sys.stderr)
                    return 1
                print(_dim(f"endpoint error: {err} — trying lldb injection"))
        except _uerr.HTTPError as e:
            if e.code != 404:
                print(_red(f"HTTP {e.code}: {e.read().decode()}"), file=sys.stderr)
                return 1
            print(_dim("endpoint not found (stock server) — trying lldb injection"))
        except Exception as e:
            print(_dim(f"endpoint unreachable ({e}) — trying lldb injection"))

    # Method 2: lldb injection
    if sys.platform != "darwin":
        print(_red("lldb injection only supported on macOS"), file=sys.stderr)
        return 1

    # Find PID
    pid = None
    try:
        import subprocess as _sp2
        _lsof = _sp2.run(
            ["lsof", "-iTCP", f":{port}", "-n", "-P"],
            capture_output=True, text=True,
        )
        for _line in _lsof.stdout.splitlines()[1:]:
            _parts = _line.split()
            if len(_parts) > 9 and "LISTEN" in _parts[9]:
                pid = int(_parts[1])
                break
    except Exception:
        pass

    if pid is None:
        print(_red(f"could not determine PID for server on :{port}"), file=sys.stderr)
        print(_dim("  pass the PID explicitly or check with: mlx status"), file=sys.stderr)
        return 1

    import tempfile as _tmpf, time as _time, os as _os

    result_path = _tmpf.mktemp(suffix=".cache_result")
    # Injected script. Mirrors /v1/cache/save's rich metadata: target/draft models +
    # per-side layer counts. Same invariant as the endpoint — snapshots are a valid
    # record of some config, so we embed enough to match them back later.
    inject_code = f"""\
import gc, json as _json
from mlx_lm.models.cache import save_prompt_cache
import mlx.core as mx

try:
    _mp = None
    _lru = None
    for _obj in gc.get_objects():
        _nm = type(_obj).__name__
        if _nm == 'LRUPromptCache' and getattr(_obj, '_lru', None) and _lru is None:
            _lru = _obj
        elif _nm == 'ModelProvider' and _mp is None:
            _mp = _obj
        if _lru is not None and _mp is not None:
            break

    if _lru is None:
        open({result_path!r}, 'w').write('ERR no LRUPromptCache found')
    else:
        _mk, _tk = list(_lru._lru)[-1]
        _entry = _lru._get(_mk, _tk)
        mx.synchronize()
        _cli = getattr(_mp, 'cli_args', None) if _mp is not None else None
        _target = (getattr(_cli, 'model', None) if _cli is not None else None) or (str(_mk[0]) if _mk else '')
        _draft = (getattr(_cli, 'draft_model', None) if _cli is not None else None) or ''
        try:
            _tl = len(_mp.model.layers) if _mp is not None and _mp.model is not None else 0
        except Exception:
            _tl = 0
        try:
            _dl = len(_mp.draft_model.layers) if _mp is not None and _mp.draft_model is not None else 0
        except Exception:
            _dl = 0
        _meta = {{
            'model': _target,
            'target_model': _target,
            'draft_model': _draft,
            'target_layers': str(_tl),
            'draft_layers': str(_dl),
            'num_layers_total': str(_tl + _dl),
            'tokens': _json.dumps(list(_tk)),
        }}
        save_prompt_cache({out!r}, _entry.prompt_cache, _meta)
        _n = _entry.prompt_cache[0].offset if _entry.prompt_cache else 0
        open({result_path!r}, 'w').write('OK ' + str(_n))
except Exception as _e:
    import traceback as _tb
    open({result_path!r}, 'w').write('ERR ' + str(_e) + '\\n' + _tb.format_exc())
"""
    with _tmpf.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tf:
        tf.write(inject_code)
        inject_path = tf.name

    # Injection freezes the server (PyGILState_Ensure leaks the GIL when lldb detaches).
    # Revival script runs immediately after: PyEval_SaveThread releases the stale GIL.
    revival_script = (
        f"process attach --pid {pid}\n"
        "expression (void*)PyEval_SaveThread()\n"
        "detach\nquit\n"
    )

    lldb_script = (
        f"process attach --pid {pid}\n"
        f"expression (int)PyGILState_Ensure()\n"
        f"expression (int)PyRun_SimpleString(\"exec(open({inject_path!r}).read())\")\n"
        "detach\nquit\n"
    )
    with _tmpf.NamedTemporaryFile(mode="w", suffix=".lldb", delete=False) as sf:
        sf.write(lldb_script)
        script_path = sf.name

    with _tmpf.NamedTemporaryFile(mode="w", suffix=".lldb", delete=False) as rf:
        rf.write(revival_script)
        revival_path = rf.name

    try:
        print(_dim(f"[injecting into PID {pid} via lldb ...]"))
        subprocess.run(
            ["lldb", "--source", script_path],
            capture_output=True, text=True, timeout=120,
        )

        # Revival: the injection always freezes the server; restore it immediately.
        print(_dim(f"[reviving server PID {pid} ...]"))
        subprocess.run(
            ["lldb", "--source", revival_path],
            capture_output=True, text=True, timeout=30,
        )

        for _ in range(60):
            if _os.path.exists(result_path):
                break
            _time.sleep(0.1)

        if not _os.path.exists(result_path):
            print(_red("injection produced no result — server may have rejected the attach"), file=sys.stderr)
            return 1

        result_text = open(result_path).read().strip()
        if result_text.startswith("OK"):
            tokens = result_text[3:].strip()
            size = Path(out).stat().st_size / 1e9 if Path(out).exists() else 0
            print(_dim(f"[KV cache saved → {out}]"))
            print(_dim(f"  tokens: {tokens}   size: {size:.2f} GB"))
            return 0
        print(_red(f"injection failed: {result_text}"), file=sys.stderr)
        return 1
    except subprocess.TimeoutExpired:
        print(_red("lldb timed out"), file=sys.stderr)
        return 1
    finally:
        for p in (inject_path, script_path, result_path, revival_path):
            try:
                _os.unlink(p)
            except OSError:
                pass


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


_LEGACY_DRIVE = Path("/Volumes/X10 Pro/mlx/legacy")
_LEGACY_HOME = Path.home() / ".mlx" / "legacy"
_LEGACY_DIR = _LEGACY_DRIVE if _LEGACY_DRIVE.parent.parent.exists() else _LEGACY_HOME


def _legacy_path(name: str) -> Path:
    _LEGACY_DIR.mkdir(parents=True, exist_ok=True)
    return _LEGACY_DIR / name


def _timestamp_name() -> str:
    import datetime as _dt
    return _dt.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")


def _cmd_legacy(argv: list[str]) -> int:
    """mlx legacy — preserve and resume conversations from any running server.

    Subcommands:
      save <name>             Snapshot KV cache + session (endpoint → lldb fallback, auto-revives)
      resume <name> [alias]   Load snapshot and open chat
      protect [alias] [-N]    Background auto-snapshot every N seconds (default 120)
      list                    List saved legacy conversations
      inspect <name>          Show snapshot metadata and token count

    Load-only (no chat): use `mlx cache load <name-or-path>`.
    """
    import json as _json, urllib.request as _ureq, urllib.error as _uerr

    sub = argv[0] if argv else None
    if sub not in ("save", "resume", "protect", "list", "inspect"):
        print("usage: mlx legacy <save|resume|protect|list|inspect> [options]")
        print()
        print("  save <name>              snapshot KV cache (endpoint or lldb) + auto-revive")
        print("  resume <name> [alias]    load snapshot and open chat")
        print("  protect [alias] [-N]     background auto-snapshot every N seconds")
        print("  list                     list saved conversations")
        print("  inspect <name>           show snapshot metadata")
        print()
        print("  load without chat:  mlx cache load <name-or-path>")
        return 0

    # ── list ───────────────────────────────────────────────────────────────────
    if sub == "list":
        import datetime as _dt
        _LEGACY_DIR.mkdir(parents=True, exist_ok=True)
        snaps = sorted(
            (p for p in _LEGACY_DIR.glob("*.safetensors") if not p.name.startswith("._")),
            key=lambda p: p.stat().st_mtime, reverse=True,
        )
        if not snaps:
            print(_dim("no legacy snapshots  (create with: mlx legacy save)"))
            return 0
        print(_bold("Legacy snapshots") + _dim(f"  ({_LEGACY_DIR})"))
        for f in snaps:
            name = f.stem
            size = f.stat().st_size / 1e9
            mtime = _dt.datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            # Read token count from metadata
            tokens = "?"
            try:
                import safetensors as _sf
                _st = _sf.safe_open(str(f), framework="numpy")
                _meta = _st.metadata() or {}
                if "tokens" in _meta:
                    tokens = str(len(_json.loads(_meta["tokens"])))
                elif "token_count" in _meta:
                    tokens = _meta["token_count"]
            except Exception:
                pass
            session_exists = (_LEGACY_DIR / f"{name}.json").exists()
            flags = _dim(" +session") if session_exists else ""
            print(f"  {_cyan(name.ljust(24))}  {_dim(mtime)}  {tokens} tokens  {size:.2f} GB{flags}")
        print(_dim("\nresume: mlx legacy resume <name>"))
        return 0

    # ── inspect ────────────────────────────────────────────────────────────────
    if sub == "inspect":
        name = argv[1] if len(argv) > 1 else None
        if not name:
            print(_red("usage: mlx legacy inspect <name>"), file=sys.stderr)
            return 1
        sf_path = _legacy_path(f"{name}.safetensors")
        if not sf_path.exists():
            print(_red(f"no snapshot named '{name}'  (mlx legacy list to see all)"), file=sys.stderr)
            return 1
        print(_bold(f"Snapshot: {name}"))
        print(f"  file     {sf_path}")
        print(f"  size     {sf_path.stat().st_size / 1e9:.2f} GB")
        try:
            import safetensors as _sf
            _st = _sf.safe_open(str(sf_path), framework="numpy")
            _meta = _st.metadata() or {}
            # Prefer the rich fields added by the fork's /v1/cache/save; fall back
            # to the old single "model" field for legacy files. The metadata is
            # tree-flattened under prefixes 0/1/2 — the user dict lives under "1.*".
            def _get(k):
                return _meta.get(k) or _meta.get(f"1.{k}")
            _target = _get("target_model") or _get("model") or "unknown"
            _draft = _get("draft_model") or ""
            _tl = _get("target_layers")
            _dl = _get("draft_layers")
            _tot = _get("num_layers_total")
            _ndt = _get("num_draft_tokens")
            print(f"  target   {_target}")
            if _draft:
                print(f"  draft    {_draft}" + (f"  ×{_ndt}" if _ndt else ""))
            if _tl or _dl or _tot:
                parts = []
                if _tl: parts.append(f"target={_tl}")
                if _dl: parts.append(f"draft={_dl}")
                if _tot: parts.append(f"total={_tot}")
                print(f"  layers   {'  '.join(parts)}")
            _tokens_json = _get("tokens")
            if _tokens_json:
                try:
                    _toks = _json.loads(_tokens_json)
                    print(f"  tokens   {len(_toks):,}")
                except Exception:
                    pass
            keys = list(_st.keys())
            layers_on_disk = len({k.split(".")[0] for k in keys})
            print(f"  tensors  {len(keys)} ({layers_on_disk} layer groups on disk)")
        except Exception as e:
            print(_dim(f"  metadata unavailable: {e}"))
        session_path = _legacy_path(f"{name}.json")
        if session_path.exists():
            try:
                msgs = _json.loads(session_path.read_text())
                turns = sum(1 for m in msgs if m.get("role") == "user")
                last = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
                print(f"  session  {turns} turns")
                print(f"  last     {last[:80].replace(chr(10),' ')}{'…' if len(last) > 80 else ''}")
            except Exception:
                pass
        return 0

    # ── save ───────────────────────────────────────────────────────────────────
    if sub == "save":
        rest = argv[1:]
        # Distinguish name from alias: name is always last non-flag arg; alias resolves to a server
        name = None
        alias = None
        for a in rest:
            if a.startswith("--") or a.startswith("-"):
                continue
            candidate = _resolve_server(a)
            if candidate is not None and name is None:
                alias = a
            else:
                name = a

        # Default name: timestamp
        if name is None:
            name = _timestamp_name()

        target = _resolve_server(alias) if alias else _resolve_server(None)
        if target is None:
            print(_red("no running server found"), file=sys.stderr)
            return 1
        host, port = target

        _LEGACY_DIR.mkdir(parents=True, exist_ok=True)
        sf_out = str(_legacy_path(f"{name}.safetensors"))

        # Try endpoint first
        endpoint_ok = False
        payload = _json.dumps({"path": sf_out}).encode()
        req = _ureq.Request(
            f"http://{host}:{port}/v1/cache/save",
            data=payload, headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with _ureq.urlopen(req, timeout=120) as resp:
                result = _json.loads(resp.read())
            if result.get("saved"):
                endpoint_ok = True
                size = Path(sf_out).stat().st_size / 1e9
                print(_dim(f"[legacy save '{name}']"))
                print(_dim(f"  tokens  {result.get('tokens','?')}"))
                print(_dim(f"  size    {size:.2f} GB"))
                print(_dim(f"  path    {sf_out}"))
        except _uerr.HTTPError as e:
            if e.code != 404:
                print(_red(f"HTTP {e.code}: {e.read().decode()}"), file=sys.stderr)
                return 1
        except Exception:
            pass

        if not endpoint_ok:
            # lldb injection path — finds PID from port, injects, then revives
            print(_dim(f"[legacy save '{name}' via lldb injection]"))
            rc = _cmd_cache(["save", str(port) if not alias else alias, sf_out, "--lldb"])
            if rc != 0:
                return rc

        # Snapshot session messages if a matching session exists
        matching_session = _SESSIONS_DIR / f"{name}.json"
        session_dest = _legacy_path(f"{name}.json")
        if matching_session.exists() and not session_dest.exists():
            import shutil as _sh
            _sh.copy2(str(matching_session), str(session_dest))
            print(_dim(f"  session {session_dest}"))

        print(_dim(f"  resume: mlx legacy resume {name}"))
        return 0

    # ── load ───────────────────────────────────────────────────────────────────
    if sub in ("load", "resume"):
        rest = argv[1:]
        non_flags = [a for a in rest if not a.startswith("-")]
        name = non_flags[0] if non_flags else None
        alias = non_flags[1] if len(non_flags) > 1 else None
        if not name:
            print(_red(f"usage: mlx legacy {sub} <name> [alias]"), file=sys.stderr)
            return 1

        sf_path = _legacy_path(f"{name}.safetensors")
        if not sf_path.exists():
            print(_red(f"no snapshot '{name}'  (mlx legacy list)"), file=sys.stderr)
            return 1

        target = _resolve_server(alias) if alias else _resolve_server(None)
        if target is None:
            print(_red("no running fork server found — start one with: mlx serve <model>"), file=sys.stderr)
            return 1
        host, port = target

        payload = _json.dumps({"path": str(sf_path)}).encode()
        req = _ureq.Request(
            f"http://{host}:{port}/v1/cache/load",
            data=payload, headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with _ureq.urlopen(req, timeout=120) as resp:
                result = _json.loads(resp.read())
        except _uerr.HTTPError as e:
            body = e.read().decode()
            print(_red(f"load failed ({e.code}): {body}"), file=sys.stderr)
            if e.code == 404:
                print(_dim("  server doesn't support /v1/cache/load — is it running the fork?"), file=sys.stderr)
            return 1
        except Exception as e:
            print(_red(f"could not reach server: {e}"), file=sys.stderr)
            return 1

        if not result.get("loaded"):
            print(_red(f"load failed: {result.get('error','unknown')}"), file=sys.stderr)
            return 1

        print(_dim(f"[legacy load '{name}' → {result.get('tokens','?')} tokens warm on :{port}]"))

        if sub == "resume":
            # Copy to sessions dir so mlx chat --session picks it up
            session_src = _legacy_path(f"{name}.json")
            session_dst = _SESSIONS_DIR / f"{name}.json"
            if session_src.exists() and not session_dst.exists():
                import shutil as _sh
                _sh.copy2(str(session_src), str(session_dst))
            _cmd_chat([str(port), "--session", name])

        return 0

    # ── protect ────────────────────────────────────────────────────────────────
    if sub == "protect":
        rest = argv[1:]
        interval = 120
        alias = None
        name = "autosave"
        for a in rest:
            if a.startswith("-") and a[1:].isdigit():
                interval = int(a[1:])
            elif not a.startswith("-"):
                candidate = _resolve_server(a)
                if candidate is not None:
                    alias = a
                else:
                    name = a

        target = _resolve_server(alias) if alias else _resolve_server(None)
        if target is None:
            print(_red("no running server found"), file=sys.stderr)
            return 1
        _, port = target

        print(_bold(f"[legacy protect]") + _dim(f"  saving '{name}' every {interval}s  Ctrl-C to stop"))
        import time as _time
        n = 0
        try:
            while True:
                rc = _cmd_legacy(["save", str(port), name])
                n += 1
                suffix = f"-{n:03d}"
                # Also write a numbered backup so you can roll back
                src = _legacy_path(f"{name}.safetensors")
                bak = _legacy_path(f"{name}{suffix}.safetensors")
                if src.exists() and rc == 0:
                    import shutil as _sh
                    _sh.copy2(str(src), str(bak))
                _time.sleep(interval)
        except KeyboardInterrupt:
            print()
            print(_dim(f"[protect stopped after {n} snapshot(s)]"))
        return 0

    return 0


def _cmd_opts(argv: list[str]) -> int:
    from mlxs.optimizations import all_optimizations, by_name, by_tag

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

    from mlxs.models_registry import by_repo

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
    from mlxs.models_registry import by_alias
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
    # Cursor + cyan color for user input. \001..\002 wrap non-printing bytes so
    # readline computes column width correctly and editing/arrow keys stay sane.
    _PROMPT = "\001\033[2m\002▸ \001\033[0m\033[36m\002"
    _RESET = "\033[0m"
    try:
        line = input(_PROMPT)
        # Reset color after they hit enter so output below renders normally.
        sys.stdout.write(_RESET)
        sys.stdout.flush()
    except EOFError:
        sys.stdout.write(_RESET)
        return None
    except KeyboardInterrupt:
        sys.stdout.write(_RESET)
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


_SESSIONS_DRIVE = Path("/Volumes/X10 Pro/mlx/sessions")
_SESSIONS_HOME = Path.home() / ".mlx" / "sessions"

# Prefer the drive when mounted, else home fallback.
_SESSIONS_DIR = _SESSIONS_DRIVE if _SESSIONS_DRIVE.parent.parent.exists() else _SESSIONS_HOME


def _session_path(name: str) -> Path:
    _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    if not name.endswith(".json"):
        name = name + ".json"
    return _SESSIONS_DIR / name


def _session_load(name: str) -> list[dict]:
    p = _session_path(name)
    if not p.exists():
        return []
    try:
        import json as _j
        return _j.loads(p.read_text())
    except Exception:
        return []


def _session_save(name: str, messages: list[dict]) -> None:
    import json as _j
    p = _session_path(name)
    p.write_text(_j.dumps(messages, indent=2))


def _cmd_sessions(argv: list[str]) -> int:
    """mlx sessions — list saved conversations: message history (.json) and KV snapshots (.safetensors).

    Scans two locations (drive-preferred, home as fallback):
      <sessions>/*.{json,safetensors}   chat autosave + KV snapshots
      <legacy>/*.{json,safetensors}     historical snapshots (read-only bucket)
    """
    import json as _j, datetime as _dt
    _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    _LEGACY_DIR.mkdir(parents=True, exist_ok=True)

    # Gather by stem across both directories; each entry tracks what exists.
    entries: dict[str, dict] = {}

    def _add(path: Path, kind: str, loc: str) -> None:
        if path.name.startswith("._"):
            return  # macOS AppleDouble metadata sidecar — skip
        name = path.stem
        e = entries.setdefault(name, {"name": name, "locations": set()})
        e[kind] = path
        e["locations"].add(loc)
        e["mtime"] = max(e.get("mtime", 0), path.stat().st_mtime)

    for p in _SESSIONS_DIR.glob("*.json"):
        _add(p, "json", "sessions")
    for p in _SESSIONS_DIR.glob("*.safetensors"):
        _add(p, "kv", "sessions")
    for p in _LEGACY_DIR.glob("*.json"):
        _add(p, "json", "legacy")
    for p in _LEGACY_DIR.glob("*.safetensors"):
        _add(p, "kv", "legacy")

    if not entries:
        print(_dim("no saved sessions or snapshots"))
        print(_dim("  start a session: mlx chat --session <name>"))
        print(_dim("  save a snapshot: mlx legacy save [<name>]"))
        return 0

    rows = sorted(entries.values(), key=lambda e: e.get("mtime", 0), reverse=True)
    print(_bold("Saved sessions & snapshots"))
    print(_dim(f"  sessions: {_SESSIONS_DIR}"))
    print(_dim(f"  legacy:   {_LEGACY_DIR}"))
    print()

    for r in rows:
        name = r["name"]
        mtime = _dt.datetime.fromtimestamp(r["mtime"]).strftime("%Y-%m-%d %H:%M")
        loc = ",".join(sorted(r["locations"]))
        # History stats
        turns = 0
        preview = ""
        if "json" in r:
            try:
                msgs = _j.loads(r["json"].read_text())
                turns = sum(1 for m in msgs if m.get("role") == "user")
                last = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
                preview = last[:50].replace("\n", " ")
                if len(last) > 50:
                    preview += "…"
            except Exception:
                pass
        # KV stats
        kv_tokens = ""
        kv_size = ""
        if "kv" in r:
            try:
                kv_size = f"{r['kv'].stat().st_size / 1e9:.1f}GB"
                import safetensors as _sf
                meta = _sf.safe_open(str(r["kv"]), framework="numpy").metadata() or {}
                if "tokens" in meta:
                    kv_tokens = f"{len(_j.loads(meta['tokens'])):,}tok"
            except Exception:
                pass
        flags = []
        if "json" in r:
            flags.append(_cyan(f"{turns}t"))
        if "kv" in r:
            flags.append(_magenta(f"{kv_tokens or 'kv'}"))
        flags_str = " ".join(flags).ljust(14 + len(_cyan("")))
        extras = f"{kv_size}  " if kv_size else ""
        print(f"  {_cyan(name.ljust(26))}  {_dim(mtime)}  {flags_str} {_dim('['+loc+']'):>22}  {extras}{_dim(preview)}")

    print()
    print(_dim("resume:  mlx chat --session <name>         (needs .json; auto-loads .safetensors if same name)"))
    print(_dim("load kv: mlx cache load <name>             (auto-starts matching server)"))
    return 0


def _cmd_chat(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mlx chat", description="Interactive chat against a running server")
    ap.add_argument("alias", nargs="?", help="Server alias or port (default: first running server)")
    ap.add_argument("--context", help="Named context block (mlx context list) or path to a file. Multiple names separated by commas to compose.")
    ap.add_argument("--system", help="System message (overrides --context)")
    ap.add_argument("--session", metavar="NAME",
                    help="Named session: loads history from ~/.mlx/sessions/<name>.json and autosaves after every turn")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-context", type=int, default=None,
                    help="Truncate conversation history to stay under this many tokens (approximate)")
    ap.add_argument("--mtp", action="store_true", help="Use /v1/mtp/chat/completions endpoint")
    ap.add_argument("--tools", action="store_true",
                    help="Hard tool calling: send OpenAI tools schema and dispatch tool_calls responses")
    ap.add_argument("--soft-tools", action="store_true",
                    help="Soft tool calling: describe tools in system prompt, parse <call> tags — preserves model intelligence")
    args = ap.parse_args(argv)

    target = _resolve_server(args.alias)
    if target is None:
        # Auto-start: launch a server for the requested alias (or the default) and wait.
        from mlxs import default_model as _dm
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

    from mlxs import context as _ctx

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
            body = _ctx.read_body(name)
            if body is not None:
                src_path = _ctx.resolve_context_source(name)
                system_parts.append(body)
                ctx_sources.append((name, str(src_path) if src_path else "(found)", len(body)))
            else:
                # Fall back to treating it as a file path (strip frontmatter if present)
                try:
                    raw = open(name).read()
                    _, body = _ctx.parse_frontmatter(raw)
                    system_parts.append(body)
                    ctx_sources.append((name, name, len(body)))
                except OSError as e:
                    print(_red(f"--context {name!r}: context not found and not a readable file"), file=sys.stderr)
                    print(_dim(f"  available contexts: {', '.join(p.stem for p in _ctx.list_contexts())}"),
                          file=sys.stderr)
                    print(_dim(f"  error: {e}"), file=sys.stderr)
                    return 1
    else:
        # Auto-inject order: persistent stack (.stack) → user default → bundled fallback.
        stack = _ctx.get_stack()
        if stack:
            for name in stack:
                body = _ctx.read_body(name)
                if body is None:
                    print(_yellow(f"  [context] stack entry '{name}' not found — skipping"), file=sys.stderr)
                    continue
                src_path = _ctx.resolve_context_source(name)
                system_parts.append(body)
                ctx_sources.append((f"{name} (stack)", str(src_path) if src_path else "(found)", len(body)))
        else:
            default_ctx = _ctx.get_default()
            if not default_ctx:
                for _fallback in ("manifest",):
                    if _ctx.read_body(_fallback) is not None:
                        default_ctx = _fallback
                        break
            if default_ctx:
                body = _ctx.read_body(default_ctx)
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
    if args.soft_tools:
        system = system + _SOFT_TOOLS_ADDENDUM

    # Keep base system (without tool addenda) so /tools can swap modes live
    _base_system = "\n\n---\n\n".join(system_parts)

    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})

    # ── Session resume ─────────────────────────────────────────────────────────
    if args.session:
        _prior = _session_load(args.session)
        if _prior:
            # Replay history excluding the system message (we already set it above)
            for _m in _prior:
                if _m.get("role") == "system":
                    continue
                messages.append(_m)

    # ── Session snapshot: auto-load matching KV cache if it exists ────────────
    # Search: sessions → legacy. First hit wins.
    if args.session:
        _snap_path = None
        _search_paths = [
            _session_path(args.session).with_suffix(".safetensors"),
            _LEGACY_DIR / f"{args.session}.safetensors",
        ]
        for _candidate in _search_paths:
            if _candidate.exists():
                _snap_path = _candidate
                break
        if _snap_path is not None:
            import json as _jj, urllib.request as _ureq_sn, urllib.error as _uerr_sn
            # Read snapshot metadata to verify system prompt continuity.
            try:
                import safetensors as _sf_ver
                _st_ver = _sf_ver.safe_open(str(_snap_path), framework="numpy")
                _meta_ver = _st_ver.metadata() or {}
                _saved_sys = _meta_ver.get("system", "")
                if _saved_sys and system and _saved_sys != system:
                    import hashlib as _hl
                    _a = _hl.sha1(_saved_sys.encode()).hexdigest()[:8]
                    _b = _hl.sha1(system.encode()).hexdigest()[:8]
                    print(_yellow(f"  [!] system prompt drift: snapshot={_a} current={_b}"))
                    print(_dim(f"      snapshot: {len(_saved_sys):,} chars   current: {len(system):,} chars"))
                    print(_dim(f"      loaded KV cache will NOT hit on first request — prefix tokens diverge"))
                    print(_dim(f"      to force-match, run: mlx chat {args.session} --system-from-snapshot"))
                elif _saved_sys and not system:
                    # Snapshot carries a system prompt but current session has none — use saved.
                    system = _saved_sys
                    messages.insert(0, {"role": "system", "content": system})
                    print(_dim(f"  [snapshot system prompt restored: {len(system):,} chars]"))
            except Exception:
                pass
            _payload_sn = _jj.dumps({"path": str(_snap_path)}).encode()
            _req_sn = _ureq_sn.Request(
                f"http://{host}:{port}/v1/cache/load",
                data=_payload_sn, headers={"Content-Type": "application/json"}, method="POST",
            )
            try:
                _snap_sz = _snap_path.stat().st_size / 1e9
                with _Spinner(_dim(f"loading KV snapshot ({_snap_sz:.2f} GB → GPU)")):
                    with _ureq_sn.urlopen(_req_sn, timeout=600) as _r:
                        _res_sn = _jj.loads(_r.read())
                if _res_sn.get("loaded"):
                    pass  # shown in header below
                else:
                    print(_dim(f"  [snapshot KV load skipped: {_res_sn.get('error','')}]"))
                    _snap_path = None
            except Exception:
                _snap_path = None
        else:
            _snap_path = None
    else:
        _snap_path = None

    # ── Header + context source report ────────────────────────────────────────
    model_display = model_name.capitalize() if model_name else "MLX"
    header = _bold(_cyan(model_display))
    if ctx_sources:
        labels = [s[0] for s in ctx_sources if s[0] not in ("built-in",)]
        if labels:
            header += _dim(f"  [{', '.join(labels)}]")
    if args.mtp:
        header += _dim("  [mtp]")
    if args.tools:
        header += _dim("  [tools:hard]")
    if args.soft_tools:
        header += _dim("  [tools:soft]")
    if args.session:
        resumed = len([m for m in messages if m.get("role") == "user"]) > 0
        _sess_label = f"  [session: {args.session}"
        if resumed:
            _sess_label += " resumed"
        if _snap_path:
            _sess_label += " +kv"
        header += _dim(_sess_label + "]")
    if _server_health(host, port) is None:
        header += "  " + _red("[health: down]")
    print(header)

    # Show each context source so the user can verify injection
    if ctx_sources:
        path_w = max(len(s[1]) for s in ctx_sources)
        for label, path, chars in ctx_sources:
            print(f"  {_dim('↳')} {_cyan(label.ljust(22))}  {_dim(path.ljust(path_w))}  {_dim(f'{chars:,} chars')}")
    print(_dim(f"  system total: {len(system):,} chars"))
    _hint = "Type 'exit' or Ctrl-D to quit.  '/clear' reset.  '/save FILE' save.  '/save-cache FILE' save KV cache.  '/context show' reprint.  '/tools [hard|soft|off]' toggle tools.  '/tool NAME JSON' run tool directly.  '/benchmark [runs] [tokens]' measure tps."
    if args.session:
        _hint += f"  (autosaving to session '{args.session}')"
    print(_dim(_hint))

    try:
        import readline as _rl
        from mlxs.fn_tools import all_tools as _all_tools_rl

        _SLASH_COMMANDS = [
            "/clear", "/context", "/context show", "/ctx",
            "/save ", "/save-cache ",
            "/tool ", "/tools", "/tools hard", "/tools soft", "/tools off",
            "/benchmark ", "/benchmark 3 256",
            "/sessions",
        ]

        def _chat_completer(text: str, state: int) -> str | None:
            _line = _rl.get_line_buffer()
            if _line.startswith("/tool "):
                # Complete tool names after "/tool "
                _prefix = _line[len("/tool "):]
                _names = [t.name for t in _all_tools_rl() if t.name.startswith(_prefix)]
                _options = ["/tool " + n + " " for n in _names]
            elif text.startswith("/"):
                _options = [c for c in _SLASH_COMMANDS if c.startswith(text)]
            else:
                return None
            return _options[state] if state < len(_options) else None

        _rl.set_completer(_chat_completer)
        _rl.parse_and_bind("tab: complete")
        _rl.set_completer_delims("")  # treat the whole line as one token
    except ImportError:
        pass

    # Prewarm + status in parallel so the entry pause is max(prewarm,status),
    # not their sum. Skip prewarm if a snapshot was loaded — the cache is already
    # warm for the saved token prefix and prewarming would displace the LRU match.
    import threading as _thr
    import urllib.request as _ureq_kv, json as _json_kv
    _kv_state: dict = {}

    def _fetch_status() -> None:
        try:
            _req = _ureq_kv.Request(f"http://{host}:{port}/v1/cache/status")
            with _ureq_kv.urlopen(_req, timeout=5) as _r:
                _kv_state.update(_json_kv.loads(_r.read()))
        except Exception:
            pass

    if system and not _snap_path:
        _warm_thread = _thr.Thread(target=_prewarm_cache, args=(host, port, system), daemon=True)
        _stat_thread = _thr.Thread(target=_fetch_status, daemon=True)
        _warm_thread.start()
        _stat_thread.start()
        with _Spinner(_dim("warming cache...")):
            _warm_thread.join()
        _stat_thread.join()
        # Refresh status once prewarm is done so the token count reflects it.
        _fetch_status()
    else:
        _fetch_status()

    if _kv_state:
        _kv_tok = _kv_state.get("total_cached_tokens", 0)
        _kv_ent = _kv_state.get("entries", 0)
        _kv_max = _kv_state.get("max_entries", 50)
        _kv_mem = _kv_state.get("estimated_memory_bytes", 0) / 1e9
        # Visual: entries bar + token-per-context-window bar
        _ent_w = 20
        _ent_fill = int(round(_ent_w * (_kv_ent / _kv_max))) if _kv_max else 0
        _ent_bar = _magenta("█" * _ent_fill) + _dim("░" * (_ent_w - _ent_fill))
        _ctx = ctx_window or 131072
        _tok_w = 30
        _tok_frac = min(_kv_tok / _ctx, 1.0)
        _tok_fill = int(round(_tok_w * _tok_frac))
        _tok_col = _red if _tok_frac > 0.85 else (_yellow if _tok_frac > 0.6 else _green)
        _tok_bar = _tok_col("█" * _tok_fill) + _dim("░" * (_tok_w - _tok_fill))
        print(_dim(f"  kv cache"))
        print(f"    {_dim('entries')} [{_ent_bar}] {_kv_ent}/{_kv_max}")
        print(f"    {_dim('tokens ')} [{_tok_bar}] {_cyan(f'{_kv_tok:,}')} / {_ctx:,} ctx  "
              f"{_dim(f'({_kv_mem:.2f} GB)')}")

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

        if user.startswith("/save-cache") or user == "/save-cache":
            _cache_arg = user[len("/save-cache"):].strip()
            if not _cache_arg:
                print(_dim("usage: /save-cache <path>  (exports live in-memory KV cache to .safetensors)"))
                print(_dim("  load later: mlx_lm generate --prompt-cache-file <path> --prompt '...'"))
                continue
            _cache_out = str(Path(_cache_arg).expanduser())
            if not _cache_out.endswith(".safetensors"):
                _cache_out += ".safetensors"
            import json as _json, urllib.request as _req2, urllib.error as _uerr
            _payload = _json.dumps({"path": _cache_out, "messages": messages}).encode()
            _rq = _req2.Request(
                f"http://{host}:{port}/v1/cache/save",
                data=_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with _req2.urlopen(_rq, timeout=60) as _resp:
                    _result = _json.loads(_resp.read())
                if _result.get("saved"):
                    _tok = _result.get("tokens", "?")
                    print(_dim(f"[KV cache saved → {_result['path']}  ({_tok} tokens)]"))
                else:
                    print(_red(f"cache save failed: {_result.get('error', 'unknown')}"), file=sys.stderr)
            except _uerr.HTTPError as _he:
                _body = _he.read().decode()
                print(_red(f"cache save failed ({_he.code}): {_body}"), file=sys.stderr)
            except Exception as _ce:
                print(_red(f"cache save failed: {_ce}"), file=sys.stderr)
            continue

        # ── /tools [hard|soft|off] — switch tool mode live ────────────────────
        if user.startswith("/tools") and (len(user) == 6 or user[6] == " "):
            _mode_arg = user[6:].strip().lower()
            if not _mode_arg:
                _cur = "hard" if args.tools else ("soft" if args.soft_tools else "off")
                print(_dim(f"tools: {_cur}   (set with /tools hard | soft | off)"))
                continue
            if _mode_arg not in ("hard", "soft", "off"):
                print(_red("usage: /tools hard | soft | off"), file=sys.stderr)
                continue
            args.tools      = (_mode_arg == "hard")
            args.soft_tools = (_mode_arg == "soft")
            # Rebuild system message with appropriate addendum
            _new_system = _base_system
            if args.tools:
                _new_system = _new_system + _CHAT_TOOLS_ADDENDUM
            elif args.soft_tools:
                _new_system = _new_system + _SOFT_TOOLS_ADDENDUM
            if messages and messages[0]["role"] == "system":
                messages[0]["content"] = _new_system
            elif _new_system:
                messages.insert(0, {"role": "system", "content": _new_system})
            print(_dim(f"[tools: {_mode_arg}]"))
            continue

        # ── /benchmark [runs] [tokens] [prompt...] — measure tps inline ──────────
        if user.startswith("/benchmark") and (len(user) == 10 or user[10] == " "):
            _bm_arg = user[10:].strip()
            _bm_parts = _bm_arg.split(None, 2)
            _bm_runs = 3
            _bm_tokens = 256
            _bm_prompt = "Count from 1 to 100, separated by commas."
            if _bm_parts:
                try:
                    _bm_runs = int(_bm_parts[0])
                    if len(_bm_parts) > 1:
                        _bm_tokens = int(_bm_parts[1])
                    if len(_bm_parts) > 2:
                        _bm_prompt = _bm_parts[2]
                except ValueError:
                    # Not numbers — treat whole arg as prompt
                    _bm_prompt = _bm_arg
            print(_dim(f"[benchmark: {_bm_runs} runs × {_bm_tokens} tok on :{port}]"))
            _bm_res = _bench_running_server(host, port,
                prompt=_bm_prompt, runs=_bm_runs, max_tokens=_bm_tokens, label="chat")
            if _bm_res.get("runs", 0) > 0:
                _bm_mean = _bm_res["mean"]
                _bm_p50 = _bm_res["p50"]
                _bm_p95 = _bm_res["p95"]
                _bm_min = _bm_res["min"]
                _bm_max = _bm_res["max"]
                print(_dim(f"  mean ") + _green(f"{_bm_mean:.1f} tok/s") +
                      _dim(f"  p50 {_bm_p50:.1f}  p95 {_bm_p95:.1f}  range {_bm_min:.1f}–{_bm_max:.1f}"))
            continue

        # ── /tool <name> [json] — direct tool invocation, no model involved ──────
        if user.startswith("/tool "):
            import json as _json
            from mlxs.fn_tools import call_tool as _call_tool, by_name as _tool_by_name, all_tools as _all_tools
            _tool_arg = user[len("/tool "):].strip()
            if not _tool_arg or _tool_arg in ("list", "ls"):
                for _t in _all_tools():
                    print(f"  {_cyan(_t.name.ljust(10))}  {_dim(_t.description)}")
                continue
            _parts_t = _tool_arg.split(None, 1)
            _tname = _parts_t[0]
            _traw = _parts_t[1] if len(_parts_t) > 1 else "{}"
            try:
                _targs = _json.loads(_traw)
            except _json.JSONDecodeError:
                print(_red(f"invalid JSON: {_traw}"), file=sys.stderr)
                continue
            if _tool_by_name(_tname) is None:
                print(_red(f"unknown tool: {_tname}  (try /tool list)"), file=sys.stderr)
                continue
            _tres = _call_tool(_tname, _targs)
            print(_json.dumps(_tres, indent=2))
            continue

        messages.append({"role": "user", "content": user})
        import time as _time, json as _json
        _t0 = _time.perf_counter()

        # ── Hard tool-call dispatch loop ───────────────────────────────────────
        if args.tools:
            from mlxs.fn_tools import openai_specs as _tool_specs, call_tool as _call_tool
            _tools_schema = _tool_specs()
            text = ""
            _MAX_ITERS = 8
            for _iter in range(_MAX_ITERS):
                resp = None
                last_err = None
                for attempt in (1, 2):
                    with _Spinner(_dim(f"{model_name} thinking")):
                        try:
                            resp = _http_chat(host, port, messages,
                                              max_tokens=args.max_tokens, mtp=args.mtp,
                                              tools=_tools_schema)
                            break
                        except Exception as e:
                            last_err = e
                    if attempt == 1:
                        if _server_health(host, port) is None:
                            print(_red(f"server at :{port} stopped responding"), file=sys.stderr)
                            break
                        _time.sleep(0.5)
                if resp is None:
                    print(_red(f"request failed: {last_err}"), file=sys.stderr)
                    messages.pop()
                    break
                _msg = resp["choices"][0]["message"]
                _content = _msg.get("content") or ""
                _tool_calls = _msg.get("tool_calls") or []
                _recorded: dict = {"role": "assistant", "content": _content}
                if _tool_calls:
                    _recorded["tool_calls"] = _tool_calls
                messages.append(_recorded)
                if _content:
                    text = _content
                if not _tool_calls:
                    break
                # Dispatch each tool call, show inline, append results
                for _tc in _tool_calls:
                    _fn = _tc.get("function", {})
                    _tname = _fn.get("name", "?")
                    try:
                        _targs = _json.loads(_fn.get("arguments") or "{}")
                    except _json.JSONDecodeError:
                        _targs = {}
                    print(f"  {_cyan('→')} {_bold(_tname)}({_dim(_json.dumps(_targs)[:80])})")
                    _tres = _call_tool(_tname, _targs)
                    _tres_str = _json.dumps(_tres)
                    if "error" in _tres:
                        print(f"  {_red('!')} {_dim(_tres_str[:200])}")
                    else:
                        print(f"  {_dim('←')} {_dim(_tres_str[:200])}")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": _tc.get("id", ""),
                        "name": _tname,
                        "content": _tres_str,
                    })
            else:
                print(_yellow(f"[tools] max iterations ({_MAX_ITERS}) reached"), file=sys.stderr)

        # ── Soft tool dispatch loop (<call>...</call> pattern) ─────────────────
        elif args.soft_tools:
            import re as _re
            _CALL_RE = _re.compile(r"<call>(.*?)</call>", _re.DOTALL)
            from mlxs.fn_tools import call_tool as _call_tool
            text = ""
            _MAX_ITERS = 8
            # Build a running assistant buffer that may span multiple generation passes
            _assistant_buf = ""
            for _iter in range(_MAX_ITERS):
                resp = None
                last_err = None
                _cur_messages = list(messages)
                # If we have a partial assistant buffer, continue from it
                if _assistant_buf:
                    _cur_messages.append({"role": "assistant", "content": _assistant_buf})
                for attempt in (1, 2):
                    with _Spinner(_dim(f"{model_name} thinking")):
                        try:
                            resp = _http_chat(host, port, _cur_messages, max_tokens=args.max_tokens)
                            break
                        except Exception as e:
                            last_err = e
                    if attempt == 1:
                        if _server_health(host, port) is None:
                            print(_red(f"server at :{port} stopped responding"), file=sys.stderr)
                            break
                        _time.sleep(0.5)
                if resp is None:
                    print(_red(f"request failed: {last_err}"), file=sys.stderr)
                    messages.pop()
                    break
                _chunk = resp["choices"][0]["message"].get("content") or ""
                _calls = _CALL_RE.findall(_chunk)
                if not _calls:
                    # No tool calls — done
                    _assistant_buf += _chunk
                    text = _assistant_buf
                    break
                # Split on first call block; print everything before it
                _before = _CALL_RE.split(_chunk)[0]
                if _before.strip():
                    print(_yellow(_before), end="", flush=True)
                _assistant_buf += _before
                # Execute each call block found in this chunk
                for _raw in _calls:
                    _assistant_buf += f"<call>{_raw}</call>"
                    try:
                        _tspec = _json.loads(_raw.strip())
                        _tname = _tspec.pop("tool")
                    except Exception:
                        _result_text = f'<result>{{"error": "malformed call block"}}</result>'
                        print(f"\n  {_red('!')} malformed call: {_raw[:60]}")
                        _assistant_buf += _result_text
                        continue
                    print(f"\n  {_cyan('→')} {_bold(_tname)}({_dim(_json.dumps(_tspec)[:80])})")
                    _tres = _call_tool(_tname, _tspec)
                    _tres_str = _json.dumps(_tres)
                    _result_text = f"<result>{_tres_str}</result>"
                    if "error" in _tres:
                        print(f"  {_red('!')} {_dim(_tres_str[:200])}")
                    else:
                        print(f"  {_dim('←')} {_dim(_tres_str[:200])}")
                    _assistant_buf += _result_text
                # After injecting results, loop back for continuation
            else:
                print(_yellow(f"[soft-tools] max iterations ({_MAX_ITERS}) reached"), file=sys.stderr)
                text = _assistant_buf
            messages.append({"role": "assistant", "content": _assistant_buf})

        # ── Plain chat (no tools) ──────────────────────────────────────────────
        else:
            resp = None
            last_err = None
            for attempt in (1, 2):
                with _Spinner(_dim(f"{model_name} is thinking")):
                    try:
                        resp = _http_chat(host, port, messages,
                                          max_tokens=args.max_tokens, mtp=args.mtp)
                        break
                    except Exception as e:
                        last_err = e
                if attempt == 1:
                    if _server_health(host, port) is None:
                        print(_red(f"server at :{port} stopped responding — no auto-retry"), file=sys.stderr)
                        break
                    _time.sleep(0.5)
            if resp is None:
                print(_red(f"request failed: {last_err}"), file=sys.stderr)
                messages.pop()
                continue
            text = resp["choices"][0]["message"].get("content") or ""
            messages.append({"role": "assistant", "content": text})

        _elapsed = _time.perf_counter() - _t0

        # ── Stats + print (for hard and plain paths; soft path prints inline) ──
        if not args.soft_tools:
            print()  # blank line separating user prompt from response
            print(_yellow(text))

        usage = resp.get("usage", {}) if resp else {}
        tps = usage.get("tokens_per_second") or usage.get("x_tps") or (resp or {}).get("x_tps")
        prompt_tok = usage.get("prompt_tokens")
        completion_tok = usage.get("completion_tokens")
        if not tps and completion_tok and _elapsed > 0:
            tps = completion_tok / _elapsed
        cached = usage.get("prompt_tokens_cached") or usage.get("cached_tokens") or usage.get("cache_hits")

        parts: list[str] = []
        if tps:
            parts.append(_green(f"{tps:.1f} tok/s"))
        if prompt_tok is not None or completion_tok is not None:
            parts.append(_cyan(f"{prompt_tok or 0}→{completion_tok or 0} tok"))
        if cached is not None:
            parts.append(_magenta(f"cache: {cached}/{prompt_tok or 0} hit"))
        elif prompt_tok is not None and len(messages) > 2:
            parts.append(_dim(f"cache: {max(0, prompt_tok - len(text.split())):d}+ reused"))
        if parts:
            print(_dim("  ") + _dim(" · ").join(parts))
        if prompt_tok is not None:
            print(_format_context_bar(prompt_tok, ctx_window))

        if args.session:
            _session_save(args.session, messages)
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
    "You are mlx-develop, a self-improvement assistant for the mlxs project.\n\n"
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
    from mlxs.fn_tools.develop.mind import VALID_NAMESPACES, _ROOTS, _TEXT_SUFFIXES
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


def _develop_source_root() -> Path | None:
    """Return the live mlxs source repo (editable install root), or None.

    Walks up from this module looking for both pyproject.toml and .git/. The
    editable install is the only configuration where both are present and the
    develop toolkit can safely commit on a `mlx-develop/*` branch.
    """
    here = Path(__file__).resolve().parent  # .../mlxs/mlxs/
    for cand in (here.parent, here):
        if (cand / "pyproject.toml").exists() and (cand / ".git").exists():
            return cand
    return None


def _develop_chdir_source() -> int | None:
    """chdir into the mlxs source repo. Returns int exit code on failure, else None."""
    src = _develop_source_root()
    if src is None:
        print(_red("[develop] mlxs source folder not found"), file=sys.stderr)
        print(_dim("  develop requires an editable install with a live git tree:"))
        print(_dim(f"    pip install -e <mlxs-repo>"))
        return 1
    cwd = Path.cwd().resolve()
    if cwd != src:
        print(_dim(f"[develop] cd → {src}"))
        os.chdir(src)
    return None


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
    from mlxs.fn_tools.develop import develop_tools, load_session
    from mlxs.models_registry import by_alias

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
        from mlxs.fn_tools.develop import quick_staleness_check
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
    from mlxs.fn_tools.develop import develop_tools, develop_by_name, develop_openai_specs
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
    from mlxs.fn_tools.develop import call_develop_tool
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
    from mlxs.fn_tools.develop import develop_openai_specs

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
        from mlxs.fn_tools.develop import quick_staleness_check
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
    from mlxs.fn_tools.develop import (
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
    from mlxs.fn_tools.develop import (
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
    rc = _develop_chdir_source()
    if rc is not None:
        return rc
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
    from mlxs.models_registry import by_alias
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
    from mlxs.cli import _parse_model_memory_gb  # self-import is fine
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
    from mlxs.fn_tools import openai_specs as _tool_specs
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
    # Subcommand dispatch. Extended diagnostics live in mlxs.memory_ext.
    if argv and argv[0] == "health":
        return _cmd_memory_health(argv[1:])
    if argv and argv[0] == "heal":
        return _cmd_memory_heal(argv[1:])
    if argv and argv[0] == "inspect":
        return _cmd_memory_inspect(argv[1:])
    if argv and argv[0] in ("watch", "live", "diff", "pools", "kv", "guardian",
                             "forecast", "drive", "leak", "wired"):
        from mlxs import memory_ext as _mx
        handler = {
            "watch":    _mx.cmd_watch,
            "live":     _mx.cmd_live,
            "diff":     _mx.cmd_diff,
            "pools":    _mx.cmd_pools,
            "kv":       _mx.cmd_kv,
            "guardian": _mx.cmd_guardian,
            "forecast": _mx.cmd_forecast,
            "drive":    _mx.cmd_drive,
            "leak":     _mx.cmd_leak,
            "wired":    _mx.cmd_wired,
        }[argv[0]]
        return handler(argv[1:])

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
    print(_dim("  Core:"))
    print(f"    {_cyan('mlx memory health')}    {_dim('— pressure, zombies, duplicate loads')}")
    print(f"    {_cyan('mlx memory heal')}      {_dim('— stop zombies / prune orphans / rebind drive')}")
    print(f"    {_cyan('mlx memory inspect')}   {_dim('— top python processes hiding in Other')}")
    print(_dim("  Time-series:"))
    print(f"    {_cyan('mlx memory live')}      {_dim('— full-screen monitor: system + RSS + KV + threads + CPU')}")
    print(f"    {_cyan('mlx memory watch')}     {_dim('— simpler RSS/wired/free tracker (supports --json)')}")
    print(f"    {_cyan('mlx memory diff')}      {_dim('— snapshot/compare memory state over time (save|show|clear)')}")
    print(f"    {_cyan('mlx memory leak')}      {_dim('— sample RSS over window; detect monotone growth')}")
    print(f"    {_cyan('mlx memory wired')}     {_dim('— track Metal wired-memory growth (show|baseline|clear)')}")
    print(_dim("  Pool-aware:"))
    print(f"    {_cyan('mlx memory pools')}     {_dim('— audit registry for drift, orphans, dead sessions')}")
    print(f"    {_cyan('mlx memory kv')}        {_dim('— reconcile /v1/cache/status with pool registry')}")
    print(f"    {_cyan('mlx memory drive')}     {_dim('— drive mount + writability + affected pools')}")
    print(f"    {_cyan('mlx memory forecast')}  {_dim('— predict impact of pool activate or serve launch')}")
    print(_dim("  Guardian:"))
    print(f"    {_cyan('mlx memory guardian')}  {_dim('— mem_guardian summary / start / stop / tail')}")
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
    """`mlx memory heal` — stop unhealthy/duplicate servers; prune orphan pool
    files; rebind registry entries when drive is unmounted."""
    ap = argparse.ArgumentParser(prog="mlx memory heal",
                                 description="Stop zombie or duplicate MLX servers; clean up pool state")
    ap.add_argument("--all", action="store_true",
                    help="also stop healthy servers (aggressive; frees all MLX memory)")
    ap.add_argument("-9", "--kill", action="store_true", help="SIGKILL instead of SIGTERM")
    ap.add_argument("--dry", action="store_true", help="show what would be stopped without acting")
    ap.add_argument("--prune-orphans", action="store_true",
                    help="delete safetensors in pool dirs with no registry entry")
    ap.add_argument("--rebind-drive", action="store_true",
                    help="rewrite registry drive_path entries to home fallback when drive is unmounted")
    args = ap.parse_args(argv)

    # Pool-maintenance modes short-circuit the server-stop path.
    if args.prune_orphans or args.rebind_drive:
        from mlxs import memory_ext as _mx
        rc = 0
        if args.prune_orphans:
            rc |= _mx.heal_prune_orphans(dry=args.dry)
        if args.rebind_drive:
            rc |= _mx.heal_rebind_drive(dry=args.dry)
        return rc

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
    from mlxs.fn_tools import all_tools, by_name, call_tool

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
        from mlxs.fn_tools import openai_specs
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

  from mlxs.fn_tools import Tool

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
    from mlxs.fn_tools import USER_TOOL_DIR, by_name, user_tool_path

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

from mlxs.fn_tools import Tool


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
    from mlxs import default_model as _dm
    from mlxs.models_registry import all_presets, by_alias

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
    from mlxs import context as _ctx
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
    if sub == "stack":
        return _context_stack(rest)
    if sub == "include":
        # Shorthand for `mlx context stack add`
        return _context_stack(["add"] + rest)

    print(_red(f"unknown: mlx context {sub}"), file=sys.stderr)
    return 2


def _context_overview() -> int:
    from mlxs import context as _ctx
    contexts = _ctx.list_contexts()
    default = _ctx.get_default()
    stack = _ctx.get_stack()
    print(_bold(_yellow("mlx context")) + " — reusable context blocks for chat/develop")
    print()
    print(f"  {_cyan('dir')}      {_ctx.USER_CONTEXT_DIR}")
    print(f"  {_cyan('count')}    {len(contexts)}")
    print(f"  {_cyan('default')}  {default or _dim('(none set)')}")
    stack_label = f"{len(stack)} entries: {', '.join(stack)}" if stack else _dim("(empty)")
    print(f"  {_cyan('stack')}    {stack_label}")
    print()
    print(_bold("Subcommands"))
    print(f"  {_cyan('mlx context list')}              List all blocks (tokens + description)")
    print(f"  {_cyan('mlx context show [NAME]')}       Print one block (or the default) to stdout")
    print(f"  {_cyan('mlx context add NAME')}          Create + open in $EDITOR")
    print(f"  {_cyan('mlx context edit NAME')}         Open existing in $EDITOR")
    print(f"  {_cyan('mlx context remove NAME')}       Delete a block")
    print(f"  {_cyan('mlx context default [NAME]')}    Get/set/clear single-block default")
    print(f"  {_cyan('mlx context inject NAME')}       Print one block (alias for show)")
    print(f"  {_cyan('mlx context compose N1 N2 ...')} Concatenate multiple blocks (one-shot)")
    print()
    print(_bold("Stack (persistent ordered composition — injected into chat automatically)"))
    print(f"  {_cyan('mlx context stack')}             Show the current stack + token totals")
    print(f"  {_cyan('mlx context stack add NAME')}    Append (or --at N to insert)")
    print(f"  {_cyan('mlx context include NAME')}      Alias for `stack add`")
    print(f"  {_cyan('mlx context stack remove NAME')} Remove by name")
    print(f"  {_cyan('mlx context stack move NAME N')} Move to position N (0-based)")
    print(f"  {_cyan('mlx context stack set N1 N2 .')} Replace the stack with this ordered list")
    print(f"  {_cyan('mlx context stack edit')}        Open the .stack JSON in $EDITOR")
    print(f"  {_cyan('mlx context stack clear')}       Empty the stack")
    print(f"  {_cyan('mlx context stack show')}        Print the composed system message")
    return 0


def _context_list() -> int:
    from mlxs import context as _ctx
    contexts = _ctx.list_contexts()
    default = _ctx.get_default()
    stack = _ctx.get_stack()
    if not contexts:
        print(_dim("no contexts yet — try:  mlx context add my-context"))
        return 0
    name_w = max(len(p.stem) for p in contexts)
    print(_bold("  " + " " * 3 + "name".ljust(name_w) + "   tokens  description"))
    total = 0
    for p in contexts:
        meta = _ctx.read_meta(p.stem)
        tok = int(meta.get("tokens", max(1, p.stat().st_size // 4)))
        desc = str(meta.get("description") or _ctx.first_line_title(p) or "")
        if len(desc) > 90:
            desc = desc[:88].rstrip() + "…"
        marker = _green("★") if default == p.stem else " "
        in_stack = _cyan(f"#{stack.index(p.stem) + 1}") if p.stem in stack else " "
        print(f"  {marker}{in_stack} {_cyan(p.stem.ljust(name_w))}  {_dim(f'{tok:6d}')}  {_dim(desc)}")
        total += tok
    print()
    legend = []
    if default:
        legend.append("★ = default")
    if stack:
        legend.append(f"#N = stack position (total ≈ {sum(int(_ctx.read_meta(n).get('tokens',0)) for n in stack)} tok)")
    if legend:
        print(_dim("  " + "   ".join(legend)))
    return 0


def _context_show(argv: list[str]) -> int:
    from mlxs import context as _ctx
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
    from mlxs import context as _ctx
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
    from mlxs import context as _ctx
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
    from mlxs import context as _ctx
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
    from mlxs import context as _ctx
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
        body = _ctx.read_body(name)
        if body is not None:
            parts.append(body)
        else:
            try:
                raw = open(name).read()
                _, body = _ctx.parse_frontmatter(raw)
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


# ─────────────────────────── mlx context stack ───────────────────────────────
# Persistent ordered composition. The stack is read at chat startup (instead
# of the single-default) and its entries are concatenated into one system
# message in order. Editable as JSON or via sub-subcommands.

def _context_stack(argv: list[str]) -> int:
    from mlxs import context as _ctx

    if not argv or argv[0] in ("show", "-h", "--help"):
        want_body = bool(argv and argv[0] == "show" and "--body" in argv[1:])
        return _context_stack_display(body=want_body)

    sub = argv[0]
    rest = argv[1:]

    if sub == "add":
        return _context_stack_add(rest)
    if sub == "remove" or sub == "rm":
        return _context_stack_remove(rest)
    if sub == "move" or sub == "mv":
        return _context_stack_move(rest)
    if sub == "set" or sub == "replace":
        return _context_stack_set(rest)
    if sub == "edit":
        return _context_stack_edit()
    if sub == "clear":
        _ctx.stack_clear()
        print(_dim("stack cleared"))
        return 0

    print(_red(f"unknown: mlx context stack {sub}"), file=sys.stderr)
    print(_dim("  try:  mlx context stack  (show)  | add | remove | move | set | edit | clear | show --body"),
          file=sys.stderr)
    return 2


def _context_stack_display(body: bool = False) -> int:
    from mlxs import context as _ctx
    stack = _ctx.get_stack()
    if not stack:
        print(_dim("stack is empty"))
        print(_dim("  add one:  mlx context stack add llama-local"))
        return 0

    if body:
        composed, _ = _ctx.compose_stack()
        print(composed, end="" if composed.endswith("\n") else "\n")
        return 0

    print(_bold("Context stack") + _dim(f"   ({_ctx.stack_path()})"))
    total = 0
    for i, name in enumerate(stack):
        meta = _ctx.read_meta(name)
        if not meta:
            print(f"  {_cyan(f'{i+1:>2}.')} {_red(name)}  {_dim('(MISSING)')}")
            continue
        tok = int(meta.get("tokens", 0))
        desc = str(meta.get("description") or meta.get("title") or "")
        if len(desc) > 70:
            desc = desc[:68].rstrip() + "…"
        print(f"  {_cyan(f'{i+1:>2}.')} {_cyan(name.ljust(36))} {_dim(f'{tok:>6} tok')}  {_dim(desc)}")
        total += tok
    print()
    pct = (total / 131072) * 100  # default Llama 3.3 ctx
    print(_dim(f"  total ≈ {total:,} tokens  ({pct:.1f}% of 131K window)"))
    print(_dim("  applied at chat startup automatically (overrides `context default`)"))
    return 0


def _context_stack_add(argv: list[str]) -> int:
    from mlxs import context as _ctx
    import argparse as _ap
    p = _ap.ArgumentParser(prog="mlx context stack add", add_help=False)
    p.add_argument("name", nargs="?")
    p.add_argument("--at", type=int, default=None, help="insert at 1-based position (default: append)")
    p.add_argument("-h", "--help", action="store_true")
    a = p.parse_args(argv)
    if a.help or not a.name:
        print("usage: mlx context stack add NAME [--at N]")
        print(_dim("  NAME must be an existing context (see: mlx context list)"))
        return 0 if a.help else 2
    if _ctx.read_context(a.name) is None:
        print(_red(f"no such context: {a.name!r}"), file=sys.stderr)
        print(_dim(f"  available: {', '.join(p.stem for p in _ctx.list_contexts())}"), file=sys.stderr)
        return 1
    pos = None if a.at is None else a.at - 1  # convert to 0-based for insert
    new_stack = _ctx.stack_add(a.name, at=pos)
    print(_green(f"stack → {new_stack}"))
    return 0


def _context_stack_remove(argv: list[str]) -> int:
    from mlxs import context as _ctx
    if not argv:
        print(_red("usage: mlx context stack remove NAME"), file=sys.stderr)
        return 2
    name = argv[0]
    if name not in _ctx.get_stack():
        print(_yellow(f"{name!r} not in stack"), file=sys.stderr)
        return 1
    new_stack = _ctx.stack_remove(name)
    print(_green(f"stack → {new_stack}"))
    return 0


def _context_stack_move(argv: list[str]) -> int:
    from mlxs import context as _ctx
    if len(argv) < 2:
        print(_red("usage: mlx context stack move NAME POSITION"), file=sys.stderr)
        print(_dim("  POSITION is 1-based"), file=sys.stderr)
        return 2
    name = argv[0]
    try:
        pos = int(argv[1]) - 1
    except ValueError:
        print(_red("POSITION must be an integer"), file=sys.stderr)
        return 2
    stack = _ctx.get_stack()
    if name not in stack:
        print(_red(f"{name!r} not in stack"), file=sys.stderr)
        return 1
    stack.remove(name)
    pos = max(0, min(pos, len(stack)))
    stack.insert(pos, name)
    _ctx.set_stack(stack)
    print(_green(f"stack → {stack}"))
    return 0


def _context_stack_set(argv: list[str]) -> int:
    from mlxs import context as _ctx
    if not argv:
        print(_red("usage: mlx context stack set NAME1 NAME2 ..."), file=sys.stderr)
        return 2
    # Validate every name exists before committing.
    missing = [n for n in argv if _ctx.read_context(n) is None]
    if missing:
        print(_red(f"unknown context(s): {', '.join(missing)}"), file=sys.stderr)
        return 1
    _ctx.set_stack(list(argv))
    print(_green(f"stack → {argv}"))
    return 0


def _context_stack_edit() -> int:
    """Open the .stack JSON file in $EDITOR for direct manipulation."""
    from mlxs import context as _ctx
    import json as _j
    p = _ctx.stack_path()
    # Seed with current content if file doesn't exist yet
    if not p.exists():
        _ctx.ensure_dir()
        p.write_text("[]\n")
    rc = _ctx.open_in_editor(p)
    if rc != 0:
        print(_yellow(f"$EDITOR exited with code {rc}"), file=sys.stderr)
    # Re-validate after edit
    try:
        data = _j.loads(p.read_text())
        if not isinstance(data, list):
            raise ValueError("stack file must contain a JSON array")
    except (OSError, ValueError, _j.JSONDecodeError) as e:
        print(_red(f"stack file is invalid JSON after edit: {e}"), file=sys.stderr)
        print(_dim(f"  path: {p}"), file=sys.stderr)
        return 1
    # Re-display
    return _context_stack_display()


# ─────────────────────────── mlx precontext ──────────────────────────────────
# A single persistent markdown file that is ALWAYS prepended to every chat
# session — before any named --context or default. Edit it to capture anything
# you always want the model to know: project state, personal preferences, etc.

def _cmd_precontext(argv: list[str]) -> int:
    """`mlx precontext` — manage the always-on precontext document."""
    from mlxs import context as _ctx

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
    from mlxs.fn_tools import (
        USER_TOOL_DIR, all_tools, by_name, call_tool,
        is_builtin, openai_specs, user_tool_path,
    )

    def _print_schema() -> None:
        print(_bold(_yellow("Tool file format")) + _dim("  (~/.mlx/tools/<name>.py)"))
        print()
        print(_dim("Each user tool is a Python file defining a module-level TOOL object."))
        print(_dim("Drop the file in ~/.mlx/tools/ and it loads automatically."))
        print()
        print(f"  {_magenta('from')} mlxs.fn_tools {_magenta('import')} Tool")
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
        from mlxs.fn_tools.develop.discourse import (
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
    from mlxs import context as _ctx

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

_DOCS_DIR = Path(__file__).parent / "docs"


def _docs_render(path: Path) -> int:
    """Render a markdown file via glow → bat → less → stdout (renderer fallback)."""
    import shutil
    import subprocess as _sp
    if shutil.which("glow"):
        return _sp.run(["glow", str(path)]).returncode
    if shutil.which("bat"):
        return _sp.run(
            ["bat", "--language=markdown", "--style=plain,header", str(path)]
        ).returncode
    if shutil.which("less"):
        proc = _sp.Popen(["less", "-R"], stdin=_sp.PIPE)
        proc.communicate(path.read_bytes())
        return proc.returncode or 0
    print(path.read_text())
    return 0


def _docs_list() -> list[tuple[Path, str]]:
    """All docs/*.md with a one-line description pulled from the first H1 or
    first non-blank prose line. Priority-sorted (quickstart first)."""
    if not _DOCS_DIR.exists():
        return []
    priority = {
        "quickstart": 0, "concepts": 1, "discourse-loop": 2,
        "pools": 3, "tui-guide": 4, "mlxs": 5, "memory_suite": 6,
        "live_kv_cache_extraction": 7, "camel_socratic_audit": 9,
    }
    rows: list[tuple[Path, str]] = []
    for p in _DOCS_DIR.glob("*.md"):
        desc = ""
        try:
            for line in p.read_text().splitlines():
                s = line.strip()
                if not s:
                    continue
                if s.startswith("#"):
                    desc = s.lstrip("# ").strip()
                    # Prefer the next prose line, but keep the heading as fallback
                    continue
                if s.startswith("*") and s.endswith("*"):
                    desc = s.strip("* ")
                    break
                desc = s
                break
        except OSError:
            pass
        rows.append((p, desc))
    rows.sort(key=lambda t: (priority.get(t[0].stem, 8), t[0].stem))
    return rows


def _docs_search(query: str) -> int:
    """Grep across docs, print file:line + context. Case-insensitive."""
    if not query.strip():
        print(_red("empty query"), file=sys.stderr)
        return 2
    import re as _re
    pat = _re.compile(_re.escape(query), _re.IGNORECASE)
    rows = _docs_list()
    total_hits = 0
    for p, _desc in rows:
        try:
            lines = p.read_text().splitlines()
        except OSError:
            continue
        hits = [(i, ln) for i, ln in enumerate(lines, 1) if pat.search(ln)]
        if not hits:
            continue
        print(_bold(_cyan(p.stem)) + _dim(f"  ({len(hits)} match{'es' if len(hits) != 1 else ''})"))
        for i, ln in hits[:5]:
            # Bold the match inside the line
            highlighted = pat.sub(lambda m: _yellow(m.group(0)), ln)
            print(f"  {_dim(f'{i:>4}:')}  {highlighted.strip()[:120]}")
        if len(hits) > 5:
            print(_dim(f"       … and {len(hits) - 5} more"))
        print()
        total_hits += len(hits)
    if total_hits == 0:
        print(_dim(f"no matches for {query!r}"))
        return 1
    return 0


def _cmd_docs(argv: list[str]) -> int:
    """Display or search the mlxs documentation.

    Usage:
      mlx docs                       Render the top-level overview
      mlx docs list                  List every doc + one-line description
      mlx docs concepts              Compressed index of primary concepts
      mlx docs <name>                Render docs/<name>.md (name-match)
      mlx docs search <query...>     Grep across all docs (case-insensitive)
      mlx docs <query...>            Falls back to search if <query> isn't a doc stem
    """
    if argv and argv[0] in ("-h", "--help"):
        print(_cmd_docs.__doc__.strip() if _cmd_docs.__doc__ else "mlx docs")
        print()
        rows = _docs_list()
        if rows:
            w = max(len(p.stem) for p, _ in rows)
            print(_bold("Available docs:"))
            for p, desc in rows:
                print(f"  {_cyan(p.stem.ljust(w))}  {_dim(desc[:80])}")
        return 0

    # No args → render the top-level overview
    if not argv:
        top = _DOCS_DIR / "mlxs.md"
        if not top.exists():
            print(_red("docs not found:"), str(top), file=sys.stderr)
            return 1
        return _docs_render(top)

    sub = argv[0]

    if sub == "list":
        rows = _docs_list()
        if not rows:
            print(_dim("no docs found"))
            return 0
        w = max(len(p.stem) for p, _ in rows)
        for p, desc in rows:
            print(f"  {_cyan(p.stem.ljust(w))}  {_dim(desc[:80])}")
        return 0

    if sub in ("search", "grep", "find", "-s"):
        if len(argv) < 2:
            print(_red("usage: mlx docs search <query>"), file=sys.stderr)
            return 2
        return _docs_search(" ".join(argv[1:]))

    # Name-match: render docs/<sub>.md if it exists
    candidate = _DOCS_DIR / f"{sub}.md"
    if candidate.exists():
        return _docs_render(candidate)

    # Fallback — treat the whole argv as a search query
    return _docs_search(" ".join(argv))


def _mind_split_path(path: str) -> tuple[str, str]:
    """Split 'namespace/name' → (namespace, name). Bare name defaults to namespace='notes'."""
    parts = path.split("/", 1)
    return (parts[0], parts[1]) if len(parts) == 2 else ("notes", parts[0])


def _cmd_mind(argv: list[str]) -> int:
    """mlx mind — persistent filesystem memory database at ~/.mlx/mind/."""
    from mlxs.fn_tools.develop.mind import MIND_ROOT, tool_mind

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
        from mlxs.fn_tools.develop._shared import BUNDLED_MIND_DIR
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
        from mlxs.models_registry import all_presets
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
    import mlxs.context as _ctx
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


# ── Self-awareness + diagnostics (Camel absorption) ──────────────────────

def _self_package_root() -> Path:
    """Return the mlxs package directory (parent of cli.py)."""
    return Path(__file__).resolve().parent


def _self_iter_py_files(root: Path) -> list[Path]:
    """Walk the package tree for .py files. Skip __pycache__, *.pyc, .git."""
    out: list[Path] = []
    for p in sorted(root.rglob("*.py")):
        parts = p.parts
        if "__pycache__" in parts or ".git" in parts:
            continue
        out.append(p)
    return out


def _self_count_loc(path: Path) -> int:
    """Return the number of lines in `path` (best-effort)."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def _self_module_doc_first_line(path: Path) -> str:
    """Extract the first non-empty line of a module docstring, or ""."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            src = f.read()
    except OSError:
        return ""
    import ast as _ast
    try:
        mod = _ast.parse(src)
    except SyntaxError:
        return ""
    doc = _ast.get_docstring(mod) or ""
    for line in doc.splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def _self_top_level_cmd_defs(path: Path) -> list[str]:
    """Return top-level `def _cmd_*` function names in `path`."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            src = f.read()
    except OSError:
        return []
    import ast as _ast
    try:
        mod = _ast.parse(src)
    except SyntaxError:
        return []
    names: list[str] = []
    for node in mod.body:
        if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
            if node.name.startswith("_cmd_"):
                names.append(node.name)
    return names


def _cmd_self(argv: list[str]) -> int:
    """mlx self — emit a compact description of the mlxs source tree.

    Suitable for piping into a running chat's system prompt ("self-intelligence").
    Modes:
        tree        file paths + LOC per file (default)
        functions   top-level _cmd_* names per file + module docstring first line
        full        tree then a blank line then functions
    """
    import argparse as _ap
    p = _ap.ArgumentParser(
        prog="mlx self",
        description="Emit a compact description of this package for prompt injection",
    )
    p.add_argument(
        "mode", nargs="?", default="tree", choices=("tree", "functions", "full"),
        help="output mode (default: tree)",
    )
    args = p.parse_args(argv)

    root = _self_package_root()
    files = _self_iter_py_files(root)

    # Pre-compute LOC so both header and body agree.
    loc_by_file: dict[Path, int] = {f: _self_count_loc(f) for f in files}
    total_loc = sum(loc_by_file.values())
    is_tty = sys.stdout.isatty()

    def _rel(p: Path) -> str:
        try:
            return str(p.relative_to(root))
        except ValueError:
            return str(p)

    def _emit_tree() -> None:
        print(f"# mlxs source tree  ({len(files)} files, {total_loc:,} LOC)")
        if not files:
            return
        name_w = max((len(_rel(f)) for f in files), default=10)
        name_w = max(name_w, 10)
        for f in files:
            rel = _rel(f)
            loc = loc_by_file[f]
            loc_str = f"{loc:>6} LOC"
            if is_tty:
                loc_str = _dim(loc_str)
            doc = _self_module_doc_first_line(f)
            suffix = f"   # {doc}" if doc else ""
            print(f"{rel.ljust(name_w)}  {loc_str}{suffix}")

    def _emit_functions() -> None:
        print(f"# mlxs public _cmd_* entries  ({len(files)} files)")
        for f in files:
            names = _self_top_level_cmd_defs(f)
            if not names:
                continue
            rel = _rel(f)
            doc = _self_module_doc_first_line(f)
            header = rel if not doc else f"{rel}   # {doc}"
            print(header)
            for n in names:
                print(f"    {n}")

    if args.mode == "tree":
        _emit_tree()
    elif args.mode == "functions":
        _emit_functions()
    else:  # full
        _emit_tree()
        print()
        _emit_functions()
    return 0


# ── diagnose: capture, store, list, and ask about local errors ────────────

def _diag_path() -> Path:
    """Return the JSONL log path, creating the parent dir if needed."""
    root = Path.home() / ".mlx"
    root.mkdir(parents=True, exist_ok=True)
    return root / "diagnose.jsonl"


def _diag_load_entries() -> tuple[list[dict], list[tuple[int, str]]]:
    """Load all diagnose entries. Returns (entries, warnings).

    warnings is a list of (line_number, raw_line_preview) for malformed rows.
    """
    import json as _json
    path = _diag_path()
    entries: list[dict] = []
    warnings: list[tuple[int, str]] = []
    if not path.exists():
        return entries, warnings
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for ln, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = _json.loads(line)
                    if isinstance(obj, dict):
                        entries.append(obj)
                    else:
                        warnings.append((ln, line[:60]))
                except _json.JSONDecodeError:
                    warnings.append((ln, line[:60]))
    except OSError as e:
        warnings.append((0, f"(cannot read: {e})"))
    return entries, warnings


def _diag_append(entry: dict) -> None:
    """Append a single entry as a JSON line."""
    import json as _json
    path = _diag_path()
    with path.open("a", encoding="utf-8") as f:
        f.write(_json.dumps(entry, ensure_ascii=False) + "\n")


def _diag_next_id(entries: list[dict]) -> int:
    best = 0
    for e in entries:
        try:
            v = int(e.get("id", 0))
        except (TypeError, ValueError):
            continue
        if v > best:
            best = v
    return best + 1


def _diag_fmt_ts(ts: float) -> str:
    import datetime as _dt
    try:
        return _dt.datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError):
        return "?"


def _cmd_diagnose(argv: list[str]) -> int:
    """mlx diagnose — capture, store, list, and ask about local errors.

    Subcommands:
        capture -- <cmd...>   run a command; store stdout/stderr/rc
        log <tracefile>       store a pre-existing traceback file as an entry
        list                  print stored entries (newest first)
        show <id>             print one entry in full
        ask <id> [--port P]   POST the traceback to a running chat server
    """
    import argparse as _ap
    p = _ap.ArgumentParser(
        prog="mlx diagnose",
        description="Capture, store, list, and ask about local errors",
    )
    p.add_argument(
        "sub", nargs="?", default=None,
        choices=("capture", "log", "list", "show", "ask"),
        help="subcommand",
    )
    # Everything after `sub` is forwarded to the subcommand handler,
    # including a literal `--` for capture.
    args, rest = p.parse_known_args(argv)

    if args.sub is None:
        p.print_help()
        return 1

    if args.sub == "capture":
        if "--" in rest:
            idx = rest.index("--")
            cmd_parts = rest[idx + 1:]
        else:
            # Tolerate missing `--` for interactive users.
            cmd_parts = rest
        if not cmd_parts:
            print(_red("usage: mlx diagnose capture -- <command...>"), file=sys.stderr)
            return 2
        import time as _time
        try:
            proc = subprocess.run(cmd_parts, capture_output=True, text=True)
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            rc = int(proc.returncode)
        except FileNotFoundError as e:
            stdout = ""
            stderr = f"{type(e).__name__}: {e}"
            rc = 127
        except Exception as e:  # noqa: BLE001
            stdout = ""
            stderr = f"{type(e).__name__}: {e}"
            rc = 1
        entries, _ = _diag_load_entries()
        new_id = _diag_next_id(entries)
        entry = {
            "id": new_id,
            "ts": _time.time(),
            "kind": "capture",
            "command": list(cmd_parts),
            "returncode": rc,
            "stdout": stdout,
            "stderr": stderr,
            "notes": "",
        }
        _diag_append(entry)
        # Passthrough so user still sees what the command printed.
        if stdout:
            sys.stdout.write(stdout)
            if not stdout.endswith("\n"):
                sys.stdout.write("\n")
        if stderr:
            sys.stderr.write(stderr)
            if not stderr.endswith("\n"):
                sys.stderr.write("\n")
        print(f"[diagnose] id={new_id} rc={rc}  stored {_diag_path()}")
        return 0

    if args.sub == "log":
        if not rest:
            print(_red("usage: mlx diagnose log <tracefile>"), file=sys.stderr)
            return 2
        tracefile = Path(rest[0]).expanduser()
        if not tracefile.exists() or not tracefile.is_file():
            print(_red(f"no such file: {tracefile}"), file=sys.stderr)
            return 1
        try:
            contents = tracefile.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            print(_red(f"cannot read {tracefile}: {e}"), file=sys.stderr)
            return 1
        import time as _time
        entries, _ = _diag_load_entries()
        new_id = _diag_next_id(entries)
        entry = {
            "id": new_id,
            "ts": _time.time(),
            "kind": "log",
            "command": None,
            "returncode": None,
            "stdout": "",
            "stderr": contents,
            "notes": f"source: {tracefile}",
        }
        _diag_append(entry)
        print(f"[diagnose] id={new_id} rc=-  stored {_diag_path()}")
        return 0

    if args.sub == "list":
        entries, warnings = _diag_load_entries()
        is_tty = sys.stdout.isatty()
        if warnings:
            for ln, preview in warnings:
                msg = f"[diagnose] skip malformed line {ln}: {preview}"
                print(_dim(msg) if is_tty else msg, file=sys.stderr)
        if not entries:
            print(_dim("(no entries)") if is_tty else "(no entries)")
            return 0
        entries_sorted = sorted(entries, key=lambda e: float(e.get("ts") or 0), reverse=True)
        hdr = f"{'id':>4}  {'timestamp':<19}  {'rc':>4}  stderr"
        print(_bold(hdr) if is_tty else hdr)
        for e in entries_sorted:
            eid = e.get("id", "?")
            ts = _diag_fmt_ts(e.get("ts", 0))
            rc = e.get("returncode")
            rc_s = "-" if rc is None else str(rc)
            stderr = (e.get("stderr") or "").replace("\n", " ").strip()
            snippet = stderr[:60]
            if is_tty:
                if isinstance(rc, int) and rc != 0:
                    rc_col = _red(rc_s.rjust(4))
                elif rc == 0:
                    rc_col = _green(rc_s.rjust(4))
                else:
                    rc_col = _dim(rc_s.rjust(4))
                id_s = _cyan(str(eid).rjust(4))
                ts_s = _dim(ts.ljust(19))
                print(f"{id_s}  {ts_s}  {rc_col}  {snippet}")
            else:
                print(f"{str(eid).rjust(4)}  {ts.ljust(19)}  {rc_s.rjust(4)}  {snippet}")
        return 0

    if args.sub == "show":
        if not rest:
            print(_red("usage: mlx diagnose show <id>"), file=sys.stderr)
            return 2
        try:
            want_id = int(rest[0])
        except ValueError:
            print(_red(f"not an integer id: {rest[0]}"), file=sys.stderr)
            return 2
        entries, _ = _diag_load_entries()
        match = next((e for e in entries if int(e.get("id", -1)) == want_id), None)
        if match is None:
            print(_red(f"no entry with id={want_id}"), file=sys.stderr)
            return 1
        is_tty = sys.stdout.isatty()

        def _label(k: str) -> str:
            return _bold(k) if is_tty else k

        print(f"{_label('id       ')} {match.get('id')}")
        print(f"{_label('timestamp')} {_diag_fmt_ts(match.get('ts', 0))}")
        print(f"{_label('kind     ')} {match.get('kind')}")
        cmd = match.get("command")
        if cmd:
            try:
                cmd_s = " ".join(str(x) for x in cmd)
            except TypeError:
                cmd_s = str(cmd)
            print(f"{_label('command  ')} {cmd_s}")
        rc = match.get("returncode")
        print(f"{_label('rc       ')} {'-' if rc is None else rc}")
        notes = match.get("notes") or ""
        if notes:
            print(f"{_label('notes    ')} {notes}")
        stdout = match.get("stdout") or ""
        stderr = match.get("stderr") or ""
        if stdout:
            print(_label("stdout   "))
            print(stdout if stdout.endswith("\n") else stdout + "\n", end="")
        if stderr:
            print(_label("stderr   "))
            print(stderr if stderr.endswith("\n") else stderr + "\n", end="")
        return 0

    if args.sub == "ask":
        ap2 = _ap.ArgumentParser(prog="mlx diagnose ask")
        ap2.add_argument("id", type=int, help="entry id to ask about")
        ap2.add_argument("--port", default=None, help="explicit port (otherwise first running server)")
        ns = ap2.parse_args(rest)
        entries, _ = _diag_load_entries()
        match = next((e for e in entries if int(e.get("id", -1)) == ns.id), None)
        if match is None:
            print(_red(f"no entry with id={ns.id}"), file=sys.stderr)
            return 1

        target = _resolve_server(ns.port) if ns.port else _resolve_server(None)
        if target is None:
            print(_yellow("[diagnose] no server running — start one with 'mlx serve <model>'"))
            return 1
        host, port = target

        cmd = match.get("command")
        if cmd:
            try:
                cmd_s = " ".join(str(x) for x in cmd)
            except TypeError:
                cmd_s = str(cmd)
        else:
            cmd_s = "(pre-existing trace — no command recorded)"
        rc = match.get("returncode")
        rc_s = "-" if rc is None else str(rc)
        stderr = match.get("stderr") or ""
        prompt = (
            f"I hit this error running: {cmd_s}\n"
            f"Return code: {rc_s}\n"
            f"Stderr:\n{stderr}\n"
            "Please diagnose the root cause in 1–2 sentences, then propose a concrete fix."
        )

        import json as _json
        import urllib.request as _ureq, urllib.error as _uerr
        payload = _json.dumps({
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 512,
            "stream": False,
        }).encode("utf-8")
        req = _ureq.Request(
            f"http://{host}:{port}/v1/chat/completions",
            data=payload, headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with _ureq.urlopen(req, timeout=120) as resp:
                result = _json.loads(resp.read())
        except _uerr.HTTPError as e:
            print(_red(f"[diagnose] HTTP {e.code} from {host}:{port}: {e}"), file=sys.stderr)
            return 1
        except Exception as e:  # noqa: BLE001
            print(_red(f"[diagnose] request failed: {e}"), file=sys.stderr)
            return 1

        content = ""
        try:
            content = result["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            content = _json.dumps(result, indent=2)
        print(content if content.endswith("\n") else content + "\n", end="")
        return 0

    p.print_help()
    return 1


def _cmd_tui(argv: list[str]) -> int:
    import argparse as _ap
    p = _ap.ArgumentParser(prog="mlx tui", description="Live server dashboard (curses)")
    p.add_argument("--refresh", type=int, default=2, metavar="SEC", help="Refresh interval in seconds (default: 2)")
    args = p.parse_args(argv)
    from mlxs import tui as _tui
    _tui.run(interval=args.refresh)
    return 0


def _cmd_profiles(argv: list[str]) -> int:
    """mlx profiles — list serve profiles from .mlx/profiles.toml."""
    import argparse as _ap
    p = _ap.ArgumentParser(prog="mlx profiles", description="List serve profiles")
    p.parse_args(argv)

    from mlxs.profiles import all_profiles, profiles_path

    profs = all_profiles()
    path = profiles_path()

    if not profs:
        print(_yellow("No profiles defined."))
        if path:
            print(_dim(f"  Loaded from {path} — file exists but has no [profiles.*] tables."))
        else:
            print(_dim("  Create ~/.mlx/profiles.toml or .mlx/profiles.toml at the repo root."))
        return 0

    print(_bold(_cyan("Profiles")) + _dim(f"  ({path})"))
    print()
    name_w = max(4, max(len(pr.name) for pr in profs))
    model_w = max(5, max(len(pr.model or "-") for pr in profs))

    def _flag_summary(args: dict[str, object]) -> str:
        """Compact rendering of a profile's flags."""
        if not args:
            return _dim("(no flags)")
        parts: list[str] = []
        for flag, val in args.items():
            key = flag.lstrip("-")
            if isinstance(val, bool):
                if val:
                    parts.append(_yellow(flag))
            else:
                parts.append(f"{_yellow(flag)}={val}")
        return " ".join(parts)

    for pr in profs:
        name = _green(pr.name.ljust(name_w))
        model = _cyan((pr.model or "-").ljust(model_w))
        flags = _flag_summary(pr.args)
        print(f"  {name}  {model}  {flags}")
        if pr.description:
            print(f"  {' ' * name_w}  {' ' * model_w}  {_dim(pr.description)}")
    print()
    print(_dim("Usage: mlx serve [<alias>] --profile <name>"))
    return 0


# ─────────────────────────── pool-based operational commands ─────────────────
# Server is a stateless substrate; identity lives in KV pools (see pools.py).
# A single `mlx serve` handles every use case — discourse, project work, swarm
# — through named cache pools activated/parked on demand.

def _cmd_ensure_server(argv: list[str]) -> int:
    """Idempotent: guarantee at least one serve process is up."""
    ap = argparse.ArgumentParser(prog="mlx ensure-server",
        description="Start a serve process if none is running.")
    ap.add_argument("--model", default=None,
                    help="Alias or path (default: persistent default model)")
    ap.add_argument("--port", type=int, default=None,
                    help="Port to bind (default: auto-pick)")
    ap.add_argument("--socratic", action="store_true",
                    help="Pass --socratic to the server (enables signal emission)")
    ap.add_argument("--quiet", action="store_true",
                    help="Only print on action (silent when a server is already up)")
    args = ap.parse_args(argv)

    servers = [s for s in _find_servers() if s.get("kind", "serve") == "serve"]
    if servers:
        if not args.quiet:
            print(_green(f"✓ serve running ({len(servers)} server(s))"))
            for s in servers:
                print(f"  :{s['port']}  {_shortname_for(s.get('model',''))}  pid={s['pid']}")
        return 0

    print(_yellow("no server running — starting one…"))
    serve_argv: list[str] = []
    if args.socratic:
        serve_argv.append("--socratic")
    if args.model:
        serve_argv.append(args.model)
    if args.port is not None:
        serve_argv += ["--port", str(args.port)]
    return _cmd_serve(serve_argv)


def _cmd_swarm(argv: list[str]) -> int:
    """Fan out N prompts in parallel against an oracle server; emit JSONL."""
    ap = argparse.ArgumentParser(prog="mlx swarm",
        description="Parallel queries against the oracle. Reads prompts from --file or stdin, one per line.")
    ap.add_argument("alias", nargs="?", help="Server alias or port (default: oracle-preferred)")
    ap.add_argument("--file", default=None, help="Prompts file (one per line); default stdin")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4, help="Parallelism (default: 4)")
    ap.add_argument("--system", default=None, help="Shared system message")
    ap.add_argument("--output", default=None, help="Write JSONL to path (default: stdout)")
    ap.add_argument("--pool", default=None,
                    help="Bias toward a named pool's conversation prefix (prepends its messages)")
    args = ap.parse_args(argv)

    target = _resolve_server(args.alias)
    if target is None:
        print(_red("no running server — start one: mlx ensure-server"), file=sys.stderr)
        return 1
    host, port = target

    # Optional pool-prefix: prepend the pool's session messages so swarm queries
    # land on the same cache prefix (prefix-sharing in the LRU).
    pool_prefix: list[dict] = []
    if args.pool:
        from mlxs import pools as _pools
        sess = _pools.session_file(args.pool)
        if sess is not None:
            try:
                import json as _jp
                prior = _jp.loads(sess.read_text())
                pool_prefix = [m for m in prior if m.get("role") != "system"]
            except (OSError, _jp.JSONDecodeError):
                print(_yellow(f"  [swarm] could not read pool session {args.pool}"),
                      file=sys.stderr)

    if args.file:
        prompts = [ln.strip() for ln in open(args.file) if ln.strip()]
    elif not sys.stdin.isatty():
        prompts = [ln.strip() for ln in sys.stdin if ln.strip()]
    else:
        print(_red("no prompts — pass --file or pipe to stdin, one per line"), file=sys.stderr)
        return 2
    if not prompts:
        print(_dim("(no prompts)"))
        return 0

    import concurrent.futures as _cf
    import json as _j
    import time as _t

    def _one(p: str) -> dict:
        msgs = []
        if args.system:
            msgs.append({"role": "system", "content": args.system})
        # Prepend the pool's prior conversation so all workers share the
        # same prefix tokens — LRU prefix-match makes the oracle hot.
        msgs.extend(pool_prefix)
        msgs.append({"role": "user", "content": p})
        t0 = _t.time()
        try:
            resp = _http_chat(host, port, msgs, max_tokens=args.max_tokens)
            text = resp["choices"][0]["message"]["content"]
            usage = resp.get("usage", {})
            return {
                "prompt": p,
                "response": text,
                "tokens": usage.get("completion_tokens"),
                "latency_s": round(_t.time() - t0, 3),
            }
        except Exception as e:
            return {"prompt": p, "error": str(e), "latency_s": round(_t.time() - t0, 3)}

    out_stream = open(args.output, "w") if args.output else sys.stdout
    done = 0
    print(_dim(f"[swarm] {len(prompts)} prompts, {args.workers} workers → :{port}"),
          file=sys.stderr)
    with _cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for result in ex.map(_one, prompts):
            out_stream.write(_j.dumps(result, ensure_ascii=False) + "\n")
            out_stream.flush()
            done += 1
            if done % 5 == 0 or done == len(prompts):
                print(_dim(f"  {done}/{len(prompts)} done"), file=sys.stderr)
    if args.output:
        out_stream.close()
        print(_green(f"wrote {done} rows → {args.output}"))
    return 0


def _cmd_discourse(argv: list[str]) -> int:
    """Training-server lifecycle (start + stop + status).

    Discourse mode wraps a training-regime server: brings it up with signal
    extraction on (--socratic) and the project's context stack loaded, lets
    the user chat and accumulate training candidates, then snapshots the KV
    on stop.
    """
    if not argv or argv[0] in ("-h", "--help"):
        print(_bold(_yellow("mlx discourse")) + " — conversation lifecycle on top of a shared server")
        print()
        print(f"  {_cyan('mlx discourse start --pool NAME [--new] [--kind K] [--model M] [--stack a,b,c] [--chat]')}")
        print(f"    Activate (or create) a discourse-tagged KV pool on the running server.")
        print(f"    --new creates the pool if missing.  --chat opens interactive chat.")
        print(f"    --stack sets the context stack before chat (overrides project linkage).")
        print()
        print(f"  {_cyan('mlx discourse stop --pool NAME [--park]')}")
        print(f"    Save the pool's KV to drive. --park also evicts from LRU.")
        print()
        print(f"  {_cyan('mlx discourse status')}")
        print(f"    Show serve processes + registered pools + recent-activation timestamps.")
        return 0

    sub = argv[0]
    rest = argv[1:]

    if sub == "status":
        from mlxs import pools as _pools
        import datetime as _dt
        servers = [s for s in _find_servers() if s.get("kind") == "serve"]
        print(_bold("Serve processes"))
        if not servers:
            print(_dim("  (none running — try: mlx ensure-server)"))
        for s in servers:
            print(f"  :{s['port']}  {_shortname_for(s.get('model',''))}  pid={s['pid']}  "
                  f"{_dim(_server_uptime(s['pid']))}")
        print()
        names = _pools.list_pools()
        print(_bold(f"Pools ({len(names)} registered)"))
        if not names:
            print(_dim("  (none — try: mlx pool new <name> --kind discourse)"))
            return 0
        for n in names:
            cfg = _pools.read(n) or {}
            kind = cfg.get("kind", "ad-hoc")
            model = _shortname_for(cfg.get("model", "") or "")
            tok = cfg.get("tokens", 0)
            last_act = cfg.get("last_activated_at")
            when = _dt.datetime.fromtimestamp(last_act).strftime("%Y-%m-%d %H:%M") if last_act else "-"
            print(f"  {_cyan(n):30s}  {_magenta(kind):10s}  {model or '-':24s}  "
                  f"{tok:>7} tok  last-active {_dim(when)}")
        return 0

    if sub == "start":
        ap = argparse.ArgumentParser(prog="mlx discourse start", add_help=False)
        ap.add_argument("--pool", default=None, help="Pool name (required)")
        ap.add_argument("--new", action="store_true", help="Create the pool if missing")
        ap.add_argument("--kind", default="discourse", help="Pool kind (default: discourse)")
        ap.add_argument("--model", default=None, help="Model alias/path to bind at creation")
        ap.add_argument("--project", default=None, help="Project to link (applies its stack)")
        ap.add_argument("--stack", default=None,
                        help="Explicit context stack (comma-separated names); "
                             "wins over project stack; blank string clears the stack")
        ap.add_argument("--chat", action="store_true", help="Open chat after activation")
        ap.add_argument("--port", default=None, help="Target serve port (default: first healthy)")
        ap.add_argument("-h", "--help", action="store_true")
        args = ap.parse_args(rest)
        if args.help or not args.pool:
            return _cmd_discourse([])

        from mlxs import pools as _pools
        from mlxs import context as _ctx
        from mlxs import projects as _prj

        if not _pools.exists(args.pool):
            if not args.new:
                print(_red(f"no such pool: {args.pool!r}"), file=sys.stderr)
                print(_dim("  add --new to create it"), file=sys.stderr)
                return 1
            try:
                _pools.new_pool(args.pool, kind=args.kind,
                                model=args.model or "", project=args.project)
                print(_green(f"[discourse] created pool {args.pool}"))
            except (FileExistsError, ValueError) as e:
                print(_red(str(e)), file=sys.stderr)
                return 1

        cfg = _pools.read(args.pool) or {}
        # Stack application — explicit --stack wins, else project stack, else
        # leave the global .stack in place (whatever user had set). Validate
        # context names so typos don't silently yield an empty stack.
        if args.stack is not None:
            names = [s.strip() for s in args.stack.split(",") if s.strip()]
            missing = [n for n in names if _ctx.read_context(n) is None]
            if missing:
                print(_red(f"[discourse] unknown context(s): {', '.join(missing)}"),
                      file=sys.stderr)
                print(_dim("  see:  mlx context list"), file=sys.stderr)
                return 1
            _ctx.set_stack(names)
            if names:
                print(_dim(f"[discourse] stack ← --stack: {', '.join(names)}"))
            else:
                print(_dim("[discourse] stack cleared (--stack='')"))
        else:
            proj = args.project or cfg.get("project")
            if proj:
                pcfg = _prj.read_config(proj)
                if pcfg and pcfg.get("stack"):
                    _ctx.set_stack(list(pcfg["stack"]))
                    print(_dim(f"[discourse] stack ← project {proj}: {', '.join(pcfg['stack'])}"))

        # Ensure a server is running
        target = _resolve_server(args.port)
        if target is None:
            print(_yellow("[discourse] no server running — starting one…"))
            serve_argv = _pool_serve_argv(cfg, socratic=True)
            rc = _cmd_serve(serve_argv)
            if rc != 0:
                return rc
            target = _resolve_server(None)
            if target is None:
                print(_red("[discourse] server did not come up"), file=sys.stderr)
                return 1
        host, port = target

        # Activate the pool (load its drive safetensors if it exists)
        drive_path = cfg.get("drive_path")
        if drive_path and Path(drive_path).exists():
            print(_dim(f"[discourse] loading pool KV → :{port}  ({Path(drive_path).name})"))
            rc = _cmd_cache(["load", drive_path])
            if rc != 0:
                print(_yellow(f"[discourse] KV load failed (rc={rc}) — pool is cold"),
                      file=sys.stderr)
        else:
            print(_dim(f"[discourse] pool has no drive KV yet — starting cold"))
        _pools.mark_activated(args.pool)

        if args.chat:
            import time as _t
            _t.sleep(1)
            chat_argv: list[str] = ["--session", cfg.get("session") or args.pool, str(port)]
            return _cmd_chat(chat_argv)
        print(_green(f"[discourse] pool {args.pool} active on :{port}"))
        return 0

    if sub == "stop":
        ap = argparse.ArgumentParser(prog="mlx discourse stop", add_help=False)
        ap.add_argument("--pool", required=True, help="Pool to save (and optionally park)")
        ap.add_argument("--park", action="store_true",
                        help="After save, evict from LRU (frees memory)")
        ap.add_argument("--port", default=None, help="Server port (default: first healthy)")
        ap.add_argument("-h", "--help", action="store_true")
        args = ap.parse_args(rest)
        if args.help:
            return _cmd_discourse([])

        return _cmd_pool(["park" if args.park else "save", args.pool] +
                         (["--port", args.port] if args.port else []))

    print(_red(f"unknown: mlx discourse {sub}"), file=sys.stderr)
    return 2


def _cmd_project(argv: list[str]) -> int:
    """Project registry: name → model + context stack + KV snapshot lineage.

    Subcommands: list | new | info | resume | save | remove | stack
    """
    from mlxs import projects as _prj
    from mlxs import context as _ctx

    if not argv or argv[0] in ("-h", "--help"):
        names = _prj.list_projects()
        print(_bold(_yellow("mlx project")) + " — registered projects")
        print()
        print(f"  {_cyan('dir')}     {_prj.root()}")
        print(f"  {_cyan('count')}   {len(names)}")
        print()
        print(_bold("Subcommands"))
        print(f"  {_cyan('mlx project list')}                   List all projects")
        print(f"  {_cyan('mlx project new NAME [opts]')}        Register a new project")
        print(f"    {_dim('--model ALIAS')}      bind to a model alias/path")
        print(f"    {_dim('--stack a,b,c')}      context stack (comma-separated names)")
        print(f"    {_dim('--pool NAME')}        default pool to activate on resume")
        print(f"  {_cyan('mlx project info NAME')}              Show config, snapshots, stack")
        print(f"  {_cyan('mlx project resume NAME')}            Apply stack + activate default pool")
        print(f"  {_cyan('mlx project save NAME [--tag T]')}    Snapshot current pool KV into project dir")
        print(f"  {_cyan('mlx project remove NAME')}            Delete the project directory")
        print(f"  {_cyan('mlx project stack NAME <sub>')}       Manage project stack")
        return 0

    sub = argv[0]
    rest = argv[1:]

    if sub == "list":
        names = _prj.list_projects()
        if not names:
            print(_dim("no projects yet — try:  mlx project new <name>"))
            return 0
        name_w = max(len(n) for n in names)
        print(_bold("  " + "name".ljust(name_w) + "   model                       pool                  stack"))
        for n in names:
            cfg = _prj.read_config(n) or {}
            model = _shortname_for(cfg.get("model", "") or "")
            pool = cfg.get("pool") or "-"
            stack = cfg.get("stack", []) or []
            stack_s = ",".join(stack[:3]) + ("…" if len(stack) > 3 else "")
            print(f"  {_cyan(n.ljust(name_w))}   "
                  f"{(model or '-'):27s}  {_magenta(pool):20s}  {_dim(stack_s)}")
        return 0

    if sub == "new":
        ap = argparse.ArgumentParser(prog="mlx project new", add_help=False)
        ap.add_argument("name")
        ap.add_argument("--model", default=None)
        ap.add_argument("--stack", default=None, help="comma-separated context names")
        ap.add_argument("--pool", default=None, help="default pool name to activate on resume")
        ap.add_argument("-h", "--help", action="store_true")
        args = ap.parse_args(rest)
        if args.help:
            return _cmd_project([])
        stack = [s.strip() for s in (args.stack or "").split(",") if s.strip()]
        missing = [s for s in stack if _ctx.read_context(s) is None]
        if missing:
            print(_red(f"unknown context(s): {', '.join(missing)}"), file=sys.stderr)
            print(_dim(f"  available: {', '.join(p.stem for p in _ctx.list_contexts())}"),
                  file=sys.stderr)
            return 1
        try:
            # `mode` kept as a soft back-compat field in the project config; we
            # stop surfacing it in the UI and don't gate on it.
            d = _prj.new_project(args.name, model=args.model, stack=stack, mode="project")
        except FileExistsError as e:
            print(_red(str(e)), file=sys.stderr)
            return 1
        if args.pool:
            cfg = _prj.read_config(args.name) or {}
            cfg["pool"] = args.pool
            _prj.write_config(args.name, cfg)
        print(_green(f"created project {args.name}") + _dim(f"  ({d})"))
        return 0

    if sub == "info":
        if not rest:
            print(_red("usage: mlx project info NAME"), file=sys.stderr)
            return 2
        name = rest[0]
        cfg = _prj.read_config(name)
        if cfg is None:
            print(_red(f"no such project: {name!r}"), file=sys.stderr)
            return 1
        snaps = _prj.list_snapshots(name)
        print(_bold(f"Project: {name}"))
        print(f"  dir     {_prj.project_dir(name)}")
        print(f"  model   {cfg.get('model') or _dim('-')}")
        print(f"  pool    {_magenta(cfg.get('pool') or '-')}")
        stack = cfg.get("stack", []) or []
        print(f"  stack   {', '.join(stack) if stack else _dim('(empty)')}")
        import datetime as _dt
        for label, key in (("created", "created_at"), ("updated", "updated_at")):
            if cfg.get(key):
                ts = _dt.datetime.fromtimestamp(cfg[key]).strftime("%Y-%m-%d %H:%M")
                print(f"  {label:7s} {_dim(ts)}")
        if snaps:
            print(f"  snaps   {len(snaps)}")
            for p in snaps[:5]:
                mt = _dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                sz = p.stat().st_size / 1e9
                print(f"    {_cyan(p.name)}  {_dim(mt)}  {sz:.2f} GB")
            if len(snaps) > 5:
                print(_dim(f"    … and {len(snaps) - 5} more"))
        else:
            print(f"  snaps   {_dim('(none yet)')}")
        return 0

    if sub == "resume":
        if not rest:
            print(_red("usage: mlx project resume NAME"), file=sys.stderr)
            return 2
        name = rest[0]
        cfg = _prj.read_config(name)
        if cfg is None:
            print(_red(f"no such project: {name!r}"), file=sys.stderr)
            return 1
        stack = cfg.get("stack", []) or []
        pool_name = cfg.get("pool")

        # Apply stack first so chat/discourse pick it up
        if stack:
            _ctx.set_stack(list(stack))
            print(_dim(f"[resume] stack → {', '.join(stack)}"))

        # Activate linked pool (loads drive safetensors into LRU; ensures a
        # server is up via _cmd_pool's activate path).
        if pool_name:
            return _cmd_pool(["activate", pool_name])

        print(_dim("[resume] no pool linked — stack applied only"))
        print(_dim("  link a pool:  mlx project new NAME --pool POOL  (or edit config.json)"))
        return 0

    if sub == "save":
        ap = argparse.ArgumentParser(prog="mlx project save", add_help=False)
        ap.add_argument("name")
        ap.add_argument("--tag", default=None, help="snapshot name (default: timestamp)")
        ap.add_argument("--port", default=None, help="Target server (default: first healthy)")
        ap.add_argument("-h", "--help", action="store_true")
        args = ap.parse_args(rest)
        if args.help:
            return _cmd_project([])
        cfg = _prj.read_config(args.name)
        if cfg is None:
            print(_red(f"no such project: {args.name!r}"), file=sys.stderr)
            return 1
        # Prefer the linked pool's save path so "project save" and "pool save"
        # stay coherent. Fall back to writing into the project's own kv/ dir.
        pool_name = cfg.get("pool")
        if pool_name:
            return _cmd_pool(["save", pool_name] + (["--port", args.port] if args.port else []))
        out_path = _prj.snapshot_path(args.name, args.tag)
        if args.port:
            save_argv = ["save", args.port, str(out_path)]
        else:
            candidates = [s for s in _find_servers() if s.get("kind") == "serve"]
            if not candidates:
                print(_red("no server running — nothing to snapshot"), file=sys.stderr)
                return 1
            save_argv = ["save", str(candidates[0]["port"]), str(out_path)]
        rc = _cmd_cache(save_argv)
        if rc == 0:
            print(_green(f"snapshot → {out_path}"))
        return rc

    if sub == "remove" or sub == "delete":
        if not rest:
            print(_red("usage: mlx project remove NAME"), file=sys.stderr)
            return 2
        name = rest[0]
        if not _prj.exists(name):
            print(_red(f"no such project: {name!r}"), file=sys.stderr)
            return 1
        ok = _prj.remove_project(name)
        if ok:
            print(_yellow(f"removed project {name}"))
        return 0 if ok else 1

    if sub == "stack":
        # Thin wrapper: `mlx project stack NAME <sub>` edits the project's stack in-place.
        if len(rest) < 1:
            print(_red("usage: mlx project stack NAME <list|add|remove|set|clear>"), file=sys.stderr)
            return 2
        name = rest[0]
        sub_rest = rest[1:]
        cfg = _prj.read_config(name)
        if cfg is None:
            print(_red(f"no such project: {name!r}"), file=sys.stderr)
            return 1
        st = list(cfg.get("stack", []) or [])
        if not sub_rest or sub_rest[0] in ("list", "show"):
            if not st:
                print(_dim(f"{name}: stack empty"))
                return 0
            for i, n in enumerate(st):
                print(f"  {i+1}. {_cyan(n)}")
            return 0
        op = sub_rest[0]
        payload = sub_rest[1:]
        if op == "add" and payload:
            if _ctx.read_context(payload[0]) is None:
                print(_red(f"unknown context: {payload[0]!r}"), file=sys.stderr)
                return 1
            if payload[0] not in st:
                st.append(payload[0])
        elif op in ("remove", "rm") and payload:
            st = [n for n in st if n != payload[0]]
        elif op == "set":
            bad = [n for n in payload if _ctx.read_context(n) is None]
            if bad:
                print(_red(f"unknown context(s): {', '.join(bad)}"), file=sys.stderr)
                return 1
            st = list(payload)
        elif op == "clear":
            st = []
        else:
            print(_red(f"unknown: project stack {op}"), file=sys.stderr)
            return 2
        cfg["stack"] = st
        _prj.write_config(name, cfg)
        print(_green(f"{name}.stack → {st}"))
        return 0

    print(_red(f"unknown: mlx project {sub}"), file=sys.stderr)
    return 2


def _pool_serve_argv(cfg: dict, *, socratic: bool = False) -> list[str]:
    """Build the serve-argv that starts the server matching a pool's config.

    Order matters: the alias must be argv[0] so _cmd_serve's alias-to-`--model`
    resolution fires (the substitution only happens on bare positionals). The
    draft_model + num_draft_tokens are honored when draft_kind == 'model'.
    Other draft_kinds (mtp/medusa/eagle) are metadata-only for now; callers
    that want them have to pass additional flags explicitly.
    """
    argv: list[str] = []
    if cfg.get("model"):
        argv.append(cfg["model"])
    if socratic:
        argv.append("--socratic")
    draft_kind = cfg.get("draft_kind", "model")
    draft_model = cfg.get("draft_model") or ""
    if draft_kind == "model" and draft_model:
        argv += ["--draft-model", draft_model]
        ndt = int(cfg.get("num_draft_tokens") or 0)
        if ndt > 0:
            argv += ["--num-draft-tokens", str(ndt)]
    return argv


def _cmd_pool(argv: list[str]) -> int:
    """KV pool registry: named, parkable slices of the server's LRU.

    Subcommands: list | new | info | activate | save | park | evict | remove | autosave
    """
    from mlxs import pools as _pools

    if not argv or argv[0] in ("-h", "--help"):
        names = _pools.list_pools()
        print(_bold(_yellow("mlx pool")) + " — named KV caches persisted as safetensors")
        print()
        print(f"  {_cyan('registry')}   {_pools.registry_dir()}")
        print(f"  {_cyan('drive')}      {_pools.default_drive_dir()}")
        print(f"  {_cyan('count')}      {len(names)}")
        print()
        print(_bold("Subcommands"))
        print(f"  {_cyan('mlx pool list')}                        List all pools + last-activation")
        print(f"  {_cyan('mlx pool new NAME [opts]')}             Register a new pool")
        print(f"    {_dim('--kind discourse|oracle|project|ad-hoc')}")
        print(f"    {_dim('--model ALIAS')}      bind to a model (required for load)")
        print(f"    {_dim('--project NAME')}     link to a project")
        print(f"    {_dim('--session NAME')}     explicit session file (default: pool name)")
        print(f"  {_cyan('mlx pool info NAME')}                   Show config + drive-file status")
        print(f"  {_cyan('mlx pool activate NAME [--port P]')}    Load drive safetensors into LRU")
        print(f"  {_cyan('mlx pool save NAME [--port P]')}        Save current KV to drive")
        print(f"  {_cyan('mlx pool park NAME [--port P]')}        Save + evict (frees LRU memory)")
        print(f"  {_cyan('mlx pool evict NAME [--port P]')}       Evict from LRU without saving")
        print(f"  {_cyan('mlx pool remove NAME [--delete-drive]')} Unregister (and optionally delete)")
        print(f"  {_cyan('mlx pool autosave {start|stop|status} [--interval N]')}")
        print(f"    {_dim('Background daemon; periodic save of every pool with an active session.')}")
        return 0

    sub = argv[0]
    rest = argv[1:]

    if sub == "list":
        names = _pools.list_pools()
        if not names:
            print(_dim("no pools yet — try:  mlx pool new <name> --kind discourse"))
            return 0
        name_w = max(len(n) for n in names)
        import datetime as _dt
        print(_bold("  " + "name".ljust(name_w) + "   kind       model                       tokens   last-active    drive"))
        for n in names:
            cfg = _pools.read(n) or {}
            kind = cfg.get("kind", "ad-hoc")
            model = _shortname_for(cfg.get("model", "") or "")
            tok = int(cfg.get("tokens", 0) or 0)
            last_act = cfg.get("last_activated_at")
            when = _dt.datetime.fromtimestamp(last_act).strftime("%m-%d %H:%M") if last_act else "-"
            drive = cfg.get("drive_path", "")
            drive_ok = Path(drive).exists() if drive else False
            drive_tag = _green("✓") if drive_ok else _dim("·")
            print(f"  {_cyan(n.ljust(name_w))}   {_magenta(kind):10s} "
                  f"{(model or '-'):27s}  {tok:>7}   {_dim(when):12s}  {drive_tag}")
        return 0

    if sub == "new":
        ap = argparse.ArgumentParser(prog="mlx pool new", add_help=False)
        ap.add_argument("name")
        ap.add_argument("--kind", default="ad-hoc", choices=list(_pools.POOL_KINDS))
        ap.add_argument("--model", default="")
        ap.add_argument("--draft-model", default="",
                        help="Speculative-decoding draft (baked in so activate can "
                             "auto-spawn a matching server)")
        ap.add_argument("--draft-kind", default="model",
                        choices=list(_pools.DRAFT_KINDS),
                        help="Speculation strategy (model/mtp/medusa/eagle/none). "
                             "Only 'model' and 'none' are fully wired today; "
                             "medusa/eagle are reserved metadata.")
        ap.add_argument("--num-draft-tokens", type=int, default=0,
                        help="Draft lookahead (0 = server default)")
        ap.add_argument("--project", default=None)
        ap.add_argument("--session", default=None)
        ap.add_argument("--drive-path", default=None)
        ap.add_argument("-h", "--help", action="store_true")
        args = ap.parse_args(rest)
        if args.help:
            return _cmd_pool([])
        try:
            cfg = _pools.new_pool(args.name, kind=args.kind, model=args.model,
                                  draft_model=args.draft_model,
                                  draft_kind=args.draft_kind,
                                  num_draft_tokens=args.num_draft_tokens,
                                  project=args.project, session=args.session,
                                  drive_path=args.drive_path)
        except (FileExistsError, ValueError) as e:
            print(_red(str(e)), file=sys.stderr)
            return 1
        draft_tag = ""
        if args.draft_model:
            draft_tag = _dim(f"  draft={args.draft_model}")
            if args.num_draft_tokens:
                draft_tag += _dim(f"  n={args.num_draft_tokens}")
        print(_green(f"created pool {args.name}") + _dim(f"  (kind={args.kind})") + draft_tag)
        print(_dim(f"  drive_path: {cfg['drive_path']}"))
        return 0

    if sub == "info":
        if not rest:
            print(_red("usage: mlx pool info NAME"), file=sys.stderr)
            return 2
        cfg = _pools.read(rest[0])
        if cfg is None:
            print(_red(f"no such pool: {rest[0]!r}"), file=sys.stderr)
            return 1
        import datetime as _dt
        print(_bold(f"Pool: {cfg['name']}"))
        print(f"  kind     {_magenta(cfg.get('kind','ad-hoc'))}")
        print(f"  model    {cfg.get('model') or _dim('-')}")
        print(f"  project  {cfg.get('project') or _dim('-')}")
        print(f"  session  {cfg.get('session') or _dim('-')}")
        drive = cfg.get("drive_path", "")
        dp = Path(drive) if drive else None
        if dp and dp.exists():
            sz = dp.stat().st_size / 1e9
            mt = _dt.datetime.fromtimestamp(dp.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            print(f"  drive    {_green(str(dp))}  {_dim(f'{sz:.2f} GB  {mt}')}")
        else:
            print(f"  drive    {_dim(str(drive) if drive else '(unset)')}  {_dim('(no file yet)')}")
        print(f"  tokens   {cfg.get('tokens', 0):,}")
        for label, key in (("created", "created_at"), ("activated", "last_activated_at"),
                           ("saved", "last_saved_at"), ("parked", "last_parked_at")):
            if cfg.get(key):
                ts = _dt.datetime.fromtimestamp(cfg[key]).strftime("%Y-%m-%d %H:%M")
                print(f"  {label:8s} {_dim(ts)}")
        sess = _pools.session_file(cfg["name"])
        if sess:
            import json as _j
            try:
                msgs = _j.loads(sess.read_text())
                turns = sum(1 for m in msgs if m.get("role") == "user")
                print(f"  session  {_cyan(str(sess))}  {_dim(f'{turns} turns')}")
            except (OSError, _j.JSONDecodeError):
                pass
        return 0

    if sub == "activate":
        ap = argparse.ArgumentParser(prog="mlx pool activate", add_help=False)
        ap.add_argument("name")
        ap.add_argument("--port", default=None)
        ap.add_argument("-h", "--help", action="store_true")
        args = ap.parse_args(rest)
        if args.help:
            return _cmd_pool([])
        cfg = _pools.read(args.name)
        if cfg is None:
            print(_red(f"no such pool: {args.name!r}"), file=sys.stderr)
            return 1

        # Ensure a server exists — auto-start if not
        target = _resolve_server(args.port)
        if target is None:
            print(_yellow(f"[pool] no server running — starting one…"))
            serve_argv = _pool_serve_argv(cfg, socratic=False)
            rc = _cmd_serve(serve_argv)
            if rc != 0:
                return rc
            target = _resolve_server(None)
            if target is None:
                print(_red("[pool] server did not come up"), file=sys.stderr)
                return 1

        drive = cfg.get("drive_path")
        if not drive or not Path(drive).exists():
            print(_yellow(f"[pool] no drive safetensors for {args.name} yet — "
                          f"pool is registered but cold"))
            _pools.mark_activated(args.name)
            return 0
        rc = _cmd_cache(["load", drive])
        if rc == 0:
            _pools.mark_activated(args.name)
            print(_green(f"[pool] {args.name} activated"))
        return rc

    if sub in ("save", "park", "evict"):
        ap = argparse.ArgumentParser(prog=f"mlx pool {sub}", add_help=False)
        ap.add_argument("name")
        ap.add_argument("--port", default=None)
        ap.add_argument("-h", "--help", action="store_true")
        args = ap.parse_args(rest)
        if args.help:
            return _cmd_pool([])
        cfg = _pools.read(args.name)
        if cfg is None:
            print(_red(f"no such pool: {args.name!r}"), file=sys.stderr)
            return 1
        target = _resolve_server(args.port)
        if target is None:
            print(_red("no server running"), file=sys.stderr)
            return 1
        host, port = target

        # Build the messages list (if any session exists) so save/evict finds
        # the exact cache entry for this pool.
        import json as _j
        import urllib.request as _ureq
        import urllib.error as _uerr
        messages: list[dict] = []
        sess = _pools.session_file(args.name)
        if sess:
            try:
                messages = _j.loads(sess.read_text())
            except (OSError, _j.JSONDecodeError):
                messages = []

        if sub in ("save", "park"):
            body = {"path": cfg.get("drive_path")}
            if messages:
                body["messages"] = messages
            req = _ureq.Request(f"http://{host}:{port}/v1/cache/save",
                data=_j.dumps(body).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            try:
                with _ureq.urlopen(req, timeout=120) as resp:
                    result = _j.loads(resp.read())
            except _uerr.HTTPError as e:
                print(_red(f"save failed ({e.code}): {e.read().decode()}"), file=sys.stderr)
                return 1
            except Exception as e:
                print(_red(f"save error: {e}"), file=sys.stderr)
                return 1
            if not result.get("saved"):
                print(_red(f"save failed: {result}"), file=sys.stderr)
                return 1
            tokens = result.get("tokens", 0)
            _pools.mark_saved(args.name, tokens)
            print(_green(f"[pool] saved {args.name}") + _dim(f"  ({tokens:,} tok)"))
            if sub == "save":
                return 0
            # fall through to evict

        # evict (or park's second half)
        ebody: dict = {}
        if messages:
            ebody["messages"] = messages
        req = _ureq.Request(f"http://{host}:{port}/v1/cache/evict",
            data=_j.dumps(ebody).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with _ureq.urlopen(req, timeout=30) as resp:
                result = _j.loads(resp.read())
        except _uerr.HTTPError as e:
            body_s = e.read().decode()
            if e.code == 404 and "was it saved by an older" not in body_s:
                print(_yellow(f"[pool] /v1/cache/evict not available — "
                              f"server needs restart to pick up the new endpoint"),
                      file=sys.stderr)
            else:
                print(_red(f"evict failed ({e.code}): {body_s}"), file=sys.stderr)
            return 1
        except Exception as e:
            print(_red(f"evict error: {e}"), file=sys.stderr)
            return 1
        if sub == "park":
            _pools.mark_parked(args.name)
            print(_green(f"[pool] parked {args.name}") +
                  _dim(f"  (dropped {result.get('tokens_dropped',0)} tok;  "
                       f"{result.get('entries_remaining','?')} entries remain)"))
        else:
            print(_green(f"[pool] evicted {args.name}") +
                  _dim(f"  (dropped {result.get('tokens_dropped',0)} tok)"))
        return 0

    if sub in ("remove", "delete"):
        ap = argparse.ArgumentParser(prog="mlx pool remove", add_help=False)
        ap.add_argument("name")
        ap.add_argument("--delete-drive", action="store_true",
                        help="Also delete the safetensors file on drive")
        ap.add_argument("-h", "--help", action="store_true")
        args = ap.parse_args(rest)
        if args.help:
            return _cmd_pool([])
        if not _pools.exists(args.name):
            print(_red(f"no such pool: {args.name!r}"), file=sys.stderr)
            return 1
        ok = _pools.remove(args.name, delete_drive=args.delete_drive)
        if ok:
            print(_yellow(f"removed pool {args.name}") +
                  (_dim("  (drive file deleted)") if args.delete_drive else ""))
        return 0 if ok else 1

    if sub == "autosave":
        return _cmd_pool_autosave(rest)

    print(_red(f"unknown: mlx pool {sub}"), file=sys.stderr)
    return 2


_POOL_AUTOSAVE_PID = Path.home() / ".mlx" / "pools" / ".autosave.pid"


def _cmd_pool_autosave(argv: list[str]) -> int:
    """Background periodic-save daemon for activated pools."""
    ap = argparse.ArgumentParser(prog="mlx pool autosave", add_help=False)
    ap.add_argument("op", nargs="?", default="status", choices=("start", "stop", "status", "run"),
                    help="start | stop | status | run (foreground, internal)")
    ap.add_argument("--interval", type=int, default=180, help="save interval in seconds (default 180)")
    ap.add_argument("-h", "--help", action="store_true")
    args = ap.parse_args(argv)
    if args.help:
        return _cmd_pool([])

    if args.op == "status":
        if _POOL_AUTOSAVE_PID.exists():
            try:
                pid_i = int(_POOL_AUTOSAVE_PID.read_text().strip())
                os.kill(pid_i, 0)
                print(_green(f"autosave running (pid {pid_i})"))
                return 0
            except (OSError, ValueError):
                print(_dim("(stale pidfile; autosave not running)"))
                _POOL_AUTOSAVE_PID.unlink(missing_ok=True)
                return 1
        print(_dim("autosave not running"))
        return 1

    if args.op == "stop":
        if not _POOL_AUTOSAVE_PID.exists():
            print(_dim("autosave not running"))
            return 0
        try:
            pid_i = int(_POOL_AUTOSAVE_PID.read_text().strip())
            os.kill(pid_i, 15)
            print(_yellow(f"stopped autosave (pid {pid_i})"))
        except (OSError, ValueError) as e:
            print(_yellow(f"autosave stop: {e}"), file=sys.stderr)
        _POOL_AUTOSAVE_PID.unlink(missing_ok=True)
        return 0

    if args.op == "start":
        if _POOL_AUTOSAVE_PID.exists():
            try:
                pid_i = int(_POOL_AUTOSAVE_PID.read_text().strip())
                os.kill(pid_i, 0)
                print(_dim(f"autosave already running (pid {pid_i})"))
                return 0
            except (OSError, ValueError):
                _POOL_AUTOSAVE_PID.unlink(missing_ok=True)
        _POOL_AUTOSAVE_PID.parent.mkdir(parents=True, exist_ok=True)
        log_path = Path.home() / ".mlx" / "logs" / "pool-autosave.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "mlxs", "pool", "autosave", "run",
                 "--interval", str(args.interval)],
                stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        _POOL_AUTOSAVE_PID.write_text(str(proc.pid) + "\n")
        print(_green(f"autosave started (pid {proc.pid}, interval {args.interval}s)"))
        print(_dim(f"  log: {log_path}"))
        return 0

    # op == "run" — foreground loop (called by `start` under nohup)
    import time as _t
    from mlxs import pools as _pools
    pid_i = os.getpid()
    _POOL_AUTOSAVE_PID.parent.mkdir(parents=True, exist_ok=True)
    _POOL_AUTOSAVE_PID.write_text(str(pid_i) + "\n")
    print(f"[autosave] running (pid {pid_i}) every {args.interval}s")
    try:
        while True:
            _t.sleep(args.interval)
            target = _resolve_server(None)
            if target is None:
                continue
            for name in _pools.list_pools():
                cfg = _pools.read(name) or {}
                if not cfg.get("last_activated_at"):
                    continue
                # Only save pools whose last save is older than activation
                if cfg.get("last_saved_at", 0) >= cfg.get("last_activated_at", 0):
                    continue
                try:
                    _cmd_pool(["save", name])
                except Exception as e:
                    print(f"[autosave] {name}: {e}")
    except KeyboardInterrupt:
        print("[autosave] stopped")
        return 0
    finally:
        _POOL_AUTOSAVE_PID.unlink(missing_ok=True)


def _cmd_train_from_cache(argv: list[str]) -> int:
    """Read a saved KV safetensors, identify the model, and stage a training run.

    Phase-4 scaffolding: since the precise tuning method is still being defined,
    this emits the exact command line the user should run (and their candidate
    queue path) rather than kicking training itself. Consistent with
    `mlx train apply --dry-run` semantics.
    """
    ap = argparse.ArgumentParser(prog="mlx train from-cache",
        description="Prepare a training run seeded by an existing KV snapshot.")
    ap.add_argument("path", help="Path to the .safetensors KV snapshot")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true", default=True,
                    help="Print the command only (default; no actual training run yet)")
    args = ap.parse_args(argv)

    sf_path = Path(args.path).expanduser()
    if not sf_path.exists():
        print(_red(f"no such file: {sf_path}"), file=sys.stderr)
        return 1

    # Read metadata: model, target_layers, draft_layers, num_layers_total
    try:
        import safetensors as _sf, json as _j
        st = _sf.safe_open(str(sf_path), framework="numpy")
        meta = st.metadata() or {}
    except Exception as e:
        print(_red(f"cannot open {sf_path}: {e}"), file=sys.stderr)
        return 1

    def _m(k: str) -> str | None:
        return meta.get(k) or meta.get(f"1.{k}")
    target = _m("target_model") or _m("model") or ""
    draft = _m("draft_model") or ""
    tl = _m("target_layers") or ""
    dl = _m("draft_layers") or ""
    tot = _m("num_layers_total") or ""

    print(_bold(f"KV snapshot: {sf_path.name}"))
    print(f"  target model  {target or _dim('(unknown)')}")
    if draft:
        print(f"  draft model   {draft}")
    if tl or dl or tot:
        print(f"  layers        target={tl or '?'}  draft={dl or '?'}  total={tot or '?'}")
    tokens_json = _m("tokens")
    if tokens_json:
        try:
            tok_n = len(_j.loads(tokens_json))
            print(f"  cached tokens {tok_n:,}")
        except Exception:
            pass
    print()

    # Candidates queue — reuse the Socratic training-candidates JSONL
    from pathlib import Path as _P
    q = _P.home() / ".mlx" / "candidates.jsonl"
    if not q.exists() or q.stat().st_size == 0:
        print(_yellow("no training candidates queued at ~/.mlx/candidates.jsonl"))
        print(_dim("  populate one first:  mlx train-candidates --threshold 0.10"))
        return 1

    # Stage a training directory alongside the snapshot
    import time as _t
    ts = _t.strftime("%Y-%m-%dT%H-%M-%S")
    out_dir = sf_path.parent / f"train-{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / "data.jsonl"

    import json as _j2
    rows = 0
    with open(q) as fh, open(data_path, "w") as out:
        for ln in fh:
            try:
                rec = _j2.loads(ln)
            except _j2.JSONDecodeError:
                continue
            msgs = rec.get("messages", [])
            user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            asst = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            if user and asst:
                out.write(_j2.dumps({"prompt": user, "completion": asst}, ensure_ascii=False) + "\n")
                rows += 1
    if rows == 0:
        print(_yellow("no usable (user,assistant) pairs in candidates queue"), file=sys.stderr)
        return 1

    manifest = {
        "from_cache": str(sf_path),
        "target_model": target,
        "draft_model": draft,
        "num_layers_total": tot,
        "rows": rows,
        "created_at": _t.time(),
        "iters": args.iters,
    }
    (out_dir / "manifest.json").write_text(_j2.dumps(manifest, indent=2) + "\n")

    print(_green(f"staged training run → {out_dir}"))
    print(_dim(f"  data   {data_path}"))
    print(_dim(f"  rows   {rows}"))
    print()
    print(_bold("Run:"))
    model_arg = target or "<MODEL>"
    print(f"  python -m mlx_lm.lora --model {model_arg} --train --data {data_path} --iters {args.iters}")
    if args.dry_run:
        print()
        print(_dim("(dry-run: nothing launched — the specific training method is still being defined)"))
    return 0


def _cmd_train_router(argv: list[str]) -> int:
    """Dispatch `mlx train apply|from-cache|...`.
    Back-compat: `mlx train` with no sub defers to the old candidates-queue apply.
    """
    if argv and argv[0] == "from-cache":
        return _cmd_train_from_cache(argv[1:])
    # Fallthrough: existing apply-based train implementation
    return _cmd_train(argv)


# ─────────────────────────── mlx use — contextual next steps ────────────────
# Reads current state (servers, pools, projects, sessions) and shows 5–15
# tailored next-step commands. Complements `mlx paths` (task wizards).

def _cmd_use(argv: list[str]) -> int:
    """Show what to do right now based on current state."""
    import datetime as _dt
    from mlxs import pools as _pools_mod, projects as _prj_mod
    from mlxs import context as _ctx_mod

    servers = [s for s in _find_servers() if s.get("kind") == "serve"]
    pools = _pools_mod.list_pools()
    pool_cfgs = {n: (_pools_mod.read(n) or {}) for n in pools}
    projects = _prj_mod.list_projects()
    stack = _ctx_mod.get_stack()

    activated = sorted(
        ((n, c.get("last_activated_at") or 0) for n, c in pool_cfgs.items()
         if c.get("last_activated_at")),
        key=lambda t: t[1], reverse=True,
    )
    recent_sessions: list[tuple[str, float]] = []
    try:
        for p in _SESSIONS_DIR.glob("*.json"):
            if p.name.startswith("."):
                continue
            recent_sessions.append((p.stem, p.stat().st_mtime))
        recent_sessions.sort(key=lambda t: t[1], reverse=True)
    except OSError:
        pass

    items: list[tuple[str, str]] = []

    if not servers:
        items.append((
            "Start your server (no serve process running right now)",
            "mlx ensure-server --model llama --socratic",
        ))

    if activated:
        top_pool = activated[0][0]
        last = _dt.datetime.fromtimestamp(activated[0][1]).strftime("%Y-%m-%d %H:%M")
        items.append((
            f"Resume your most recently active pool ({top_pool}, last used {last})",
            f"mlx discourse start --pool {top_pool} --chat",
        ))

    if recent_sessions:
        top_sess, mt = recent_sessions[0]
        when = _dt.datetime.fromtimestamp(mt).strftime("%Y-%m-%d %H:%M")
        items.append((
            f"Continue chat in session {top_sess} (last modified {when})",
            f"mlx chat --session {top_sess} --port 8082",
        ))

    for proj in projects[:2]:
        items.append((f"Resume project {proj}", f"mlx project resume {proj}"))

    items.append((
        "Start a new discourse session on a fresh pool",
        "mlx discourse start --pool NEW-NAME --new --chat",
    ))
    if servers:
        port = servers[0].get("port", "8082")
        items.append((
            "Fan out prompts in parallel against the oracle",
            f"mlx swarm --port {port} --file prompts.txt --workers 1",
        ))

    items.append(("See what's running + memory pressure", "mlx status && mlx memory"))
    items.append(("See your pools (hot / cold / size on drive)", "mlx pool list"))
    if stack:
        items.append((
            f"Inspect current context stack ({len(stack)} blocks)",
            "mlx context stack",
        ))
    else:
        items.append((
            "Compose a context stack (architecture, personas, etc.)",
            "mlx context list && mlx context stack add llama-local",
        ))
    items.append(("Open the live dashboard", "mlx tui"))

    items.append(("Browse task-named workflows (wizards)", "mlx paths"))
    items.append(("Read the quickstart", "mlx docs quickstart"))
    items.append(("Read the full discourse-loop walkthrough", "mlx docs discourse-loop"))

    print(_bold(_yellow("mlx use")) + _dim(" — contextual next steps\n"))
    for i, (why, cmd) in enumerate(items, 1):
        print(f"  {_cyan(f'{i:>2}.')}  {why}")
        print(f"       {_green(cmd)}")
        print()
    print(_dim("  Human-named task menu: mlx paths"))
    return 0


# ─────────────────────────── mlx paths — task wizards ────────────────────────

def _paths_ask(prompt: str, default: str = "") -> str:
    hint = f" [{default}]" if default else ""
    try:
        val = input(f"  {prompt}{hint}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        raise SystemExit(130)
    return val if val else default


def _paths_confirm(prompt: str = "Execute?") -> bool:
    try:
        val = input(f"  {prompt} [Y/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return val in ("", "y", "yes")


def _paths_run_cmd_seq(cmds: list[list[str]]) -> int:
    for argv in cmds:
        if not argv:
            continue
        sub = argv[0]
        fn = _COMMANDS.get(sub)
        if fn is None:
            print(_red(f"  unknown subcommand: {sub}"), file=sys.stderr)
            return 1
        rc = fn(argv[1:])
        if rc not in (0, None):
            return rc
    return 0


def _paths_pick_contexts(default_selected: list[str] | None = None) -> list[str] | None:
    """Render every available context as a numbered toggle list.

    Selection order is preserved — that order becomes the stack order, which
    matters for the `behavioral-blocks-last` cross-check. Returns the ordered
    list of selected names; empty list means "no stack". Returns None on abort.
    """
    from mlxs import context as _ctx_m
    avail = [p.stem for p in _ctx_m.list_contexts()]
    if not avail:
        print(_dim("  no contexts available — see `mlx context add NAME`"))
        return []

    order: list[str] = [n for n in (default_selected or []) if n in avail]

    def _render() -> None:
        print()
        print(_dim("  contexts (toggle by #; selection order = stack order):"))
        for i, name in enumerate(avail, 1):
            if name in order:
                pos = order.index(name) + 1
                mark = _green(f"[{pos}]")
            else:
                mark = _dim("[ ]")
            print(f"    {mark} {_cyan(str(i).rjust(2))}  {name}")
        if order:
            print(_dim("  stack: ") + " → ".join(_cyan(n) for n in order))
        else:
            print(_dim("  stack: (empty)"))

    while True:
        _render()
        try:
            raw = input("  toggle # (Enter to confirm, q to abort): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not raw:
            return order
        if raw.lower() in ("q", "quit", "abort"):
            return None
        bad = False
        for tok in raw.replace(",", " ").split():
            if not tok.isdigit():
                print(_red(f"  not a number: {tok}"))
                bad = True
                continue
            idx = int(tok) - 1
            if not (0 <= idx < len(avail)):
                print(_red(f"  out of range: {tok}"))
                bad = True
                continue
            n = avail[idx]
            if n in order:
                order.remove(n)
            else:
                order.append(n)
        if bad:
            continue


def _paths_task_new_project() -> int:
    print(_bold("── Set up a new project ──"))
    print(_dim("  A project ties a model + context stack + KV pool together."))
    print(_dim("  `mlx project resume <name>` reapplies stack and activates the pool."))
    print()
    name = _paths_ask("Project name")
    if not name:
        print(_red("  project name required"))
        return 2
    model = _paths_ask("Model alias/path", "llama")
    default_stack = "llama-local" if model.lower().startswith("llama") else ""
    selected = _paths_pick_contexts([default_stack] if default_stack else [])
    if selected is None:
        print(_dim("  cancelled"))
        return 0
    stack_s = ",".join(selected)
    pool = _paths_ask("Pool name", f"{name}-kv")
    print()
    print(_dim("  fine print:"))
    cmd1 = ["project", "new", name, "--model", model, "--stack", stack_s, "--pool", pool]
    cmd2 = ["pool", "new", pool, "--kind", "discourse", "--model", model, "--project", name]
    print(f"    {_green('mlx ' + ' '.join(cmd1))}")
    print(f"    {_green('mlx ' + ' '.join(cmd2))}")
    print()
    if not _paths_confirm():
        print(_dim("  cancelled"))
        return 0
    return _paths_run_cmd_seq([cmd1, cmd2])


def _paths_task_discourse_new() -> int:
    print(_bold("── Start a new discourse session ──"))
    print(_dim("  Creates a pool (if --new) and drops you into chat against shape-b."))
    print()
    pool = _paths_ask("Pool name")
    if not pool:
        print(_red("  pool name required"))
        return 2
    model = _paths_ask("Model", "llama")
    kind = _paths_ask("Kind (discourse/oracle/project/ad-hoc)", "discourse")
    # Draft model — bakes into the pool so future activates auto-spawn the
    # matching server config. Skip by pressing Enter on the blank default.
    default_draft = "mlx-community/Llama-3.2-1B-Instruct-4bit" if model.lower().startswith("llama") else ""
    draft = _paths_ask(
        "Draft model (speculative decoding; blank = none)",
        default_draft,
    )
    ndt = ""
    if draft:
        ndt = _paths_ask("Draft lookahead (--num-draft-tokens)", "4")
    # Context stack — inject from creation so chat doesn't fall back to default.
    default_stack = "llama-local" if model.lower().startswith("llama") else ""
    selected = _paths_pick_contexts([default_stack] if default_stack else [])
    if selected is None:
        print(_dim("  cancelled"))
        return 0
    stack_hint = ",".join(selected)
    print()
    # Pool-new step (if we're going to stash draft config, we have to create
    # the pool ourselves so we can pass --draft-model). Then discourse start
    # against that pre-created pool without --new.
    pool_cmd = ["pool", "new", pool, "--kind", kind, "--model", model]
    if draft:
        pool_cmd += ["--draft-model", draft, "--draft-kind", "model"]
        if ndt:
            pool_cmd += ["--num-draft-tokens", ndt]
    cmd = ["discourse", "start", "--pool", pool, "--model", model, "--chat"]
    if stack_hint != "-":
        cmd += ["--stack", stack_hint]   # may be "" → clears stack explicitly
    print(_dim("  fine print:"))
    print(f"    {_green('mlx ' + ' '.join(pool_cmd))}")
    print(f"    {_green('mlx ' + ' '.join(cmd))}")
    print()
    if not _paths_confirm():
        print(_dim("  cancelled"))
        return 0
    return _paths_run_cmd_seq([pool_cmd, cmd])


def _paths_task_discourse_resume() -> int:
    print(_bold("── Resume a discourse session ──"))
    print()
    from mlxs import pools as _pools_mod
    names = _pools_mod.list_pools()
    if not names:
        print(_dim("  no pools exist — use 'Start a new discourse session' first"))
        return 0
    print(_dim("  available pools:"))
    import datetime as _dt
    for n in names:
        cfg = _pools_mod.read(n) or {}
        last = cfg.get("last_activated_at") or cfg.get("last_saved_at") or 0
        when = _dt.datetime.fromtimestamp(last).strftime("%Y-%m-%d %H:%M") if last else "never"
        kind = cfg.get("kind", "?")
        print(f"    {_cyan(n)}  {_dim(f'({kind}, last {when})')}")
    print()
    pool = _paths_ask("Pool to resume", names[0])
    open_chat = _paths_confirm("Open chat after activation?")
    cmd = ["discourse", "start", "--pool", pool]
    if open_chat:
        cmd.append("--chat")
    print()
    print(_dim("  fine print:"))
    print(f"    {_green('mlx ' + ' '.join(cmd))}")
    if not _paths_confirm():
        print(_dim("  cancelled"))
        return 0
    return _paths_run_cmd_seq([cmd])


def _paths_task_park_pool() -> int:
    print(_bold("── Save + park a pool (free memory) ──"))
    print(_dim("  Saves the pool's KV to drive, then evicts from LRU."))
    print()
    from mlxs import pools as _pools_mod
    names = _pools_mod.list_pools()
    if not names:
        print(_dim("  no pools registered"))
        return 0
    pool = _paths_ask("Pool to park", names[0])
    cmd = ["pool", "park", pool]
    print()
    print(_dim("  fine print:"))
    print(f"    {_green('mlx ' + ' '.join(cmd))}")
    if not _paths_confirm():
        print(_dim("  cancelled"))
        return 0
    return _paths_run_cmd_seq([cmd])


def _paths_task_swarm() -> int:
    print(_bold("── Run many prompts in parallel (swarm) ──"))
    print(_dim("  Reads prompts one-per-line from a file; fans out to the oracle."))
    print()
    prompts_file = _paths_ask("Prompts file")
    if not prompts_file:
        print(_red("  prompts file required"))
        return 2
    workers = _paths_ask("Worker count (1 is safe; higher risks connection resets)", "1")
    max_tokens = _paths_ask("Max tokens per response", "256")
    pool = _paths_ask("Pool to share as prefix (blank = no shared prefix)", "")
    output = _paths_ask("Output JSONL path (blank = stdout)", "")
    cmd = ["swarm", "--file", prompts_file, "--workers", workers, "--max-tokens", max_tokens]
    if pool:
        cmd += ["--pool", pool]
    if output:
        cmd += ["--output", output]
    print()
    print(_dim("  fine print:"))
    print(f"    {_green('mlx ' + ' '.join(cmd))}")
    if not _paths_confirm():
        print(_dim("  cancelled"))
        return 0
    return _paths_run_cmd_seq([cmd])


def _paths_task_add_context() -> int:
    print(_bold("── Add a context block ──"))
    print(_dim("  Creates a new markdown block in ~/.mlx/mind/contexts/ and opens $EDITOR."))
    print()
    name = _paths_ask("Context name (slug)")
    if not name:
        print(_red("  name required"))
        return 2
    cmd = ["context", "add", name]
    print()
    print(_dim("  fine print:"))
    print(f"    {_green('mlx ' + ' '.join(cmd))}")
    if not _paths_confirm():
        print(_dim("  cancelled"))
        return 0
    return _paths_run_cmd_seq([cmd])


def _paths_task_inspect() -> int:
    print(_bold("── Inspect everything right now ──"))
    print()
    _paths_run_cmd_seq([["status"], ["pool", "list"], ["context", "stack"], ["memory"]])
    return 0


def _paths_task_read_docs() -> int:
    print(_bold("── Show me the docs ──"))
    print()
    docs = [
        ("quickstart",     "Get productive in 5 minutes"),
        ("discourse-loop", "Full walkthrough of the discourse workflow"),
        ("pools",          "Pool architecture + lifecycle"),
        ("tui-guide",      "TUI keybindings + panels"),
        ("mlxs",        "Top-level project doc"),
    ]
    for i, (n, desc) in enumerate(docs, 1):
        print(f"    {_cyan(f'{i}.')}  {n}   {_dim(desc)}")
    print()
    sel = _paths_ask("Pick a doc (number, name, or blank to skip)", "quickstart")
    if not sel:
        return 0
    if sel.isdigit():
        idx = int(sel) - 1
        if 0 <= idx < len(docs):
            sel = docs[idx][0]
        else:
            print(_red("  out of range"))
            return 1
    return _paths_run_cmd_seq([["docs", sel]])


def _paths_task_extract_lora() -> int:
    """Distill a discourse pool's accumulated turns into a LoRA training run."""
    print(_bold("── Extract a LoRA from a discourse session ──"))
    print(_dim("  Stages a training run seeded by a pool's saved KV cache"))
    print(_dim("  + the candidate turns queued by `mlx train-candidates`."))
    print()

    from mlxs import pools as _pools_mod
    from pathlib import Path as _P

    names = _pools_mod.list_pools()
    discourse_pools = [
        n for n in names
        if (_pools_mod.read(n) or {}).get("kind") in ("discourse", "training")
    ]
    if not discourse_pools and not names:
        print(_dim("  no pools exist — first run 'Start a new discourse session'"))
        return 0
    candidates = discourse_pools or names
    if not discourse_pools:
        print(_dim("  (no discourse-kind pools — showing all pools)"))

    print(_dim("  available pools:"))
    for n in candidates:
        cfg = _pools_mod.read(n) or {}
        drv = _P(cfg.get("drive_path", ""))
        state = "✓ on drive" if drv.exists() else "cold (no safetensors)"
        kind = cfg.get("kind", "?")
        print(f"    {_cyan(n)}  {_dim(f'({kind}, {state})')}")
    print()

    pool = _paths_ask("Pool to train from", candidates[0])
    cfg = _pools_mod.read(pool)
    if not cfg:
        print(_red(f"  no such pool: {pool!r}"))
        return 1

    # Verify the two inputs the from-cache path needs: a drive safetensors + a
    # candidates queue. Report the shortest-distance fix if either is missing.
    queue = _P.home() / ".mlx" / "candidates.jsonl"
    drive = _P(cfg.get("drive_path", ""))
    problems: list[str] = []
    if not drive.exists():
        problems.append(f"pool has no saved safetensors at {drive}"
                        f"  →  mlx pool save {pool}")
    if not queue.exists() or queue.stat().st_size == 0:
        problems.append(f"no training candidates at {queue}"
                        "  →  mlx train-candidates --threshold 0.10")
    if problems:
        print(_yellow("  prerequisites missing:"))
        for p in problems:
            print(_dim(f"    - {p}"))
        print()
        if not _paths_confirm("Proceed anyway (will likely fail)?"):
            return 1

    iters = _paths_ask("Training iterations", "200")
    launch = _paths_confirm("Launch training now (vs. dry-run — print command only)?")
    cmd = ["train", "from-cache", str(drive), "--iters", iters]
    if not launch:
        cmd.append("--dry-run")
    print()
    print(_dim("  fine print:"))
    print(f"    {_green('mlx ' + ' '.join(cmd))}")
    print()
    if not _paths_confirm():
        print(_dim("  cancelled"))
        return 0
    return _paths_run_cmd_seq([cmd])


_PATHS_TASKS = [
    ("Start a new discourse session",                _paths_task_discourse_new),
    ("Resume a discourse session",                   _paths_task_discourse_resume),
    ("Set up a new project",                         _paths_task_new_project),
    ("Save + park a pool (free memory)",             _paths_task_park_pool),
    ("Run many prompts in parallel (swarm)",         _paths_task_swarm),
    ("Add a context block",                          _paths_task_add_context),
    ("Extract a LoRA from a discourse session",      _paths_task_extract_lora),
    ("Inspect everything right now",                 _paths_task_inspect),
    ("Show me the docs",                             _paths_task_read_docs),
]


def _cmd_paths(argv: list[str]) -> int:
    """Human-named task menu. Pick a number; wizard walks you through."""
    if argv and argv[0] in ("-h", "--help"):
        print(_bold(_yellow("mlx paths")) + _dim(" — human-named task wizards"))
        print()
        for i, (label, _fn) in enumerate(_PATHS_TASKS, 1):
            print(f"    {_cyan(f'{i:>2}.')}  {label}")
        print()
        print(_dim("  Interactive menu:  mlx paths"))
        print(_dim("  Jump to task N:    mlx paths N  (or a substring of the name)"))
        return 0

    direct: int | None = None
    if argv:
        try:
            direct = int(argv[0])
        except ValueError:
            needle = argv[0].lower()
            for i, (label, _fn) in enumerate(_PATHS_TASKS, 1):
                if needle in label.lower():
                    direct = i
                    break
    if direct and 1 <= direct <= len(_PATHS_TASKS):
        return _PATHS_TASKS[direct - 1][1]()

    print(_bold(_yellow("mlx paths")) + _dim(" — pick a task (number or partial name), 'q' to quit\n"))
    for i, (label, _fn) in enumerate(_PATHS_TASKS, 1):
        print(f"    {_cyan(f'{i:>2}.')}  {label}")
    print()
    try:
        sel = input("  > ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return 0
    if not sel or sel.lower() in ("q", "quit", "exit"):
        return 0
    try:
        n = int(sel)
    except ValueError:
        n = 0
        for i, (label, _fn) in enumerate(_PATHS_TASKS, 1):
            if sel.lower() in label.lower():
                n = i
                break
        if not n:
            print(_red(f"  no task matched: {sel!r}"))
            return 1
    if not (1 <= n <= len(_PATHS_TASKS)):
        print(_red(f"  pick 1–{len(_PATHS_TASKS)}"))
        return 1
    print()
    return _PATHS_TASKS[n - 1][1]()


# ─────────────────────────── mlx companions ──────────────────────────────────
# Speculative-decoding accompaniments for target models: draft models, MTP
# heads, Medusa heads, Eagle heads, LoRA adapters. Mix of a curated
# compatibility registry + local-cache scanner + optional HF search.

def _cmd_companions(argv: list[str]) -> int:
    """Speculative-decoding companions — draft models, MTP/Medusa/Eagle heads, adapters."""
    from mlxs import companions as _comp

    if not argv or argv[0] in ("-h", "--help"):
        print(_bold(_yellow("mlx companions")) + _dim(" — draft models + speculative heads + adapters"))
        print()
        print(_bold("Subcommands"))
        print(f"  {_cyan('mlx companions list')}                   What's already on disk (HF cache + ~/models)")
        print(f"  {_cyan('mlx companions for <target>')}           Curated + compatible companions for a target model")
        print(f"  {_cyan('mlx companions search <query>')}          HF-wide search (medusa llama, eagle qwen, …)")
        print(f"  {_cyan('mlx companions install <repo>')}         Download a HF repo into the shared cache")
        print()
        print(_dim("  Companion kinds: draft-model | mtp-heads | medusa-heads | eagle-heads | lora-adapter"))
        return 0

    sub = argv[0]
    rest = argv[1:]

    if sub == "list":
        rows = _comp.installed()
        if not rows:
            print(_dim("no companions found on disk (empty ~/.cache/huggingface/hub and ~/models)"))
            return 0
        by_kind: dict[str, list[dict]] = {}
        for r in rows:
            by_kind.setdefault(r.get("kind", "?"), []).append(r)
        for kind in ("draft-model", "mtp-heads", "medusa-heads", "eagle-heads", "lora-adapter", "target"):
            if kind not in by_kind:
                continue
            label = kind if kind != "target" else "target (not a companion)"
            print(_bold(_cyan(label)) + _dim(f"  ({len(by_kind[kind])})"))
            for r in by_kind[kind]:
                src = r.get("source", "?")
                print(f"  {r['repo']}  {_dim(f'[{src}]')}")
            print()
        return 0

    if sub == "for":
        if not rest:
            print(_red("usage: mlx companions for <target>"), file=sys.stderr)
            return 2
        target = " ".join(rest)
        known = _comp.known_for(target)
        installed = {r["repo"] for r in _comp.installed()}
        print(_bold(f"Companions compatible with {target}") +
              _dim(f"  (curated)"))
        if not known:
            print(_dim("  (no curated entries — add to companions.KNOWN_COMPANIONS "
                      "or try: mlx companions search \"draft " + target.split('/')[-1] + "\")"))
            return 0
        for entry in known:
            kind = entry.get("kind", "?")
            repo = entry.get("repo", "?")
            note = entry.get("note", "")
            present = _green("✓ installed") if repo in installed else _dim("not installed")
            print(f"  {_magenta(kind):16s}  {_cyan(repo)}")
            print(f"    {_dim(note)}")
            print(f"    {present}")
            if repo not in installed:
                print(_dim(f"    install: mlx companions install {repo}"))
            print()
        return 0

    if sub in ("search", "find"):
        if not rest:
            print(_red("usage: mlx companions search <query>"), file=sys.stderr)
            return 2
        query = " ".join(rest)
        print(_dim(f"searching Hugging Face for {query!r}…"))
        hits = _comp.hf_search(query, limit=15)
        if not hits:
            print(_dim("  no hits (or huggingface_hub missing / network error)"))
            return 1
        installed = {r["repo"] for r in _comp.installed()}
        for h in hits:
            repo = h["repo"]
            mark = _green("✓") if repo in installed else " "
            dl = h["downloads"]
            lk = h["likes"]
            when = h["last_modified"][:10]
            print(f"  {mark} {_cyan(repo):50s}  "
                  f"{_dim(f'↓{dl:,}  ♥{lk}  {when}')}")
        print()
        print(_dim("  install one: mlx companions install <repo>"))
        return 0

    if sub == "install":
        if not rest:
            print(_red("usage: mlx companions install <repo>"), file=sys.stderr)
            return 2
        repo = rest[0]
        print(_dim(f"downloading {repo}…  (this may take minutes for large models)"))
        ok, msg = _comp.install(repo)
        if ok:
            print(_green(f"installed → {msg}"))
            return 0
        print(_red(f"install failed: {msg}"), file=sys.stderr)
        return 1

    print(_red(f"unknown: mlx companions {sub}"), file=sys.stderr)
    return 2


_COMMANDS = {
    "serve": _cmd_serve,
    "profiles": _cmd_profiles,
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
    "cache": _cmd_cache,
    "memory": _cmd_memory,
    "capacity": _cmd_capacity,
    "optimizations": _cmd_opts,
    "models": _cmd_models,
    "tools": _cmd_tools,
    "tool": _cmd_tool,  # singular form: add/edit/inspect/remove/run/schema
    "model": _cmd_model,  # manage persistent default
    "sessions": _cmd_sessions,  # list saved conversation sessions
    "legacy": _cmd_legacy,    # preserve/resume conversations from any server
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
    # Socratic-tuner absorption — require server started with --socratic
    "signals":          _cmd_signals,
    "zones":            _cmd_zones,
    "train-candidates": _cmd_train_candidates,
    "train":            _cmd_train_router,   # apply | from-cache
    # Camel absorption — offline except `diagnose ask` which needs a chat server
    "self":     _cmd_self,
    "diagnose": _cmd_diagnose,
    # Shared-server operational commands (pool-based)
    "ensure-server":  _cmd_ensure_server,
    "swarm":          _cmd_swarm,
    "discourse":      _cmd_discourse,
    "project":        _cmd_project,
    "projects":       _cmd_project,   # alias
    "pool":           _cmd_pool,
    "pools":          _cmd_pool,      # alias
    # Guides — answer "what do I do now?"
    "use":            _cmd_use,       # state-aware contextual suggestions
    "work":           _cmd_use,       # alias
    "paths":          _cmd_paths,     # human-named task wizards
    # Speculative-decoding companions — drafts / MTP / Medusa / Eagle / adapters
    "companions":     _cmd_companions,
    "companion":      _cmd_companions,   # alias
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
        ("cache",         "Export or inspect live KV cache (mlx cache save [alias] <path>)"),
        ("legacy",        "Preserve/resume conversations from any server (save, load, resume, protect, list)"),
        ("models",        "List locally cached models (HuggingFace cache)"),
        ("model",         "Manage the persistent default model (get/set/clear)"),
        ("profiles",      "List serve profiles (bundled flag sets; use with mlx serve --profile <name>)"),
        ("context",       "Manage context blocks injected into chat (mlx context list|add|default)"),
        ("precontext",    "Always-on system prefix injected before every session (mlx precontext edit)"),
        ("memory",        "Memory diagnostics: health | heal | watch | diff | leak | wired | pools | kv | drive | guardian | forecast"),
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
        ("docs",          "Render the mlxs documentation (glow > bat > less > stdout)"),
        ("tui",           "Live curses dashboard: servers, memory pressure, tasks (mlx tui)"),
    ]),
    ("Signals (require `mlx serve ... --socratic`)", [
        ("signals",          "Print 9 signal arrays from the last forward pass (layer/attention/residual/gate/rmsnorm/q_proj/logit_lens/entropy_lens/spectral)"),
        ("zones",            "Aggregate layer_stats into 5 neurotransmitter zones (GLU/GABA/ACh/NE/DA) + DA learning-moment score"),
        ("train-candidates", "Queue turns with DA above threshold to ~/.mlx/candidates.jsonl"),
        ("train",            "Training runner (subs: apply | from-cache)"),
    ]),
    ("Self-awareness + healing", [
        ("self",      "Emit a compact summary of mlxs's own source, pipe-able into a system prompt (mlx self [tree|functions|full])"),
        ("diagnose",  "Capture / list / ask-server-about local errors (mlx diagnose capture -- <cmd>; diagnose ask <id>)"),
    ]),
    ("Shared server + pools", [
        ("ensure-server", "Idempotent: start a serve process if none is running"),
        ("pool",          "Named KV caches: new / activate / save / park / evict / info / remove / autosave"),
        ("discourse",     "Conversation lifecycle on top of a pool (start/stop/status)"),
        ("swarm",         "Fan-out parallel queries; --pool NAME rides a pool's prefix for LRU cache-sharing"),
        ("project",       "Project registry — name → model + context stack + pool linkage"),
    ]),
    ("Guides (friendly entry points)", [
        ("use",           "Contextual next steps based on current state (alias: work)"),
        ("paths",         "Human-named task wizards (Set up a new project, Resume, Swarm, …)"),
        ("docs",          "Render / search / concepts for the mlxs documentation"),
        ("companions",    "Draft models + MTP/Medusa/Eagle heads + adapters — list/for/search/install"),
    ]),
]

_INTERFACE_CMDS = [
    ("wizard",   "Guided wizard: pick model, start server, enter chat (mlx wizard)"),
    ("chat",     "Interactive chat against a running server (mlx chat [alias] [--session NAME])"),
    ("sessions", "List saved conversation sessions (mlx sessions)"),
    ("query",    "One-shot query against a running server (mlx query <alias> <prompt>)"),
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
    print()
    print(_bold(_yellow("→ Not sure what to do?")))
    print(f"  {_green('mlx use')}    {_dim('contextual next steps based on what is running now')}")
    print(f"  {_green('mlx paths')}  {_dim('human-named task wizards (Start a discourse, Set up a project, …)')}")
    print(f"  {_green('mlx docs quickstart')}   {_dim('5-minute walkthrough')}")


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
