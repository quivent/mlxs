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
    Spinner as _Spinner, ProgressBar as _ProgressBar,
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
    print(f"  {_green('--backend lithos')}    lithos inference (.lion artifacts)")
    print(f"  {_green('--backend gemma4')}    Gemma 4 target + MTP assistant (mlxs.server.gemma4_mtp; needs --assistant or a preset with one)")


# Flags mlxs.server.gemma4_mtp's argparse understands beyond --model/--assistant/
# --host/--port. Anything else from the CLI is dropped before launch — its
# parser is strict and would otherwise die on an mlx-lm-only flag.
_GEMMA4_VALUE_FLAGS = {"--draft-tokens", "--cache-mib"}
_GEMMA4_BOOL_FLAGS = {"--thinking"}


def _build_serve_cmd(
    backend: str,
    model: str,
    port: int,
    host: str,
    fg: bool,
    log_level: str,
    extra_argv: list[str],
    assistant: str | None = None,
) -> list[str]:
    """Build the subprocess argv for launching a serve backend."""
    if backend == "gemma4":
        # Gemma 4 MTP server: target + assistant (draft) checkpoint. Both may
        # be HF repo ids or local dirs — the server resolves repo ids to their
        # cached snapshot (downloading on first use).
        if not assistant:
            raise ValueError("gemma4 backend needs an assistant checkpoint "
                             "(preset `assistant=` or --assistant <repo|path>)")
        cmd = [
            sys.executable, "-m", "mlxs.server.gemma4_mtp",
            "--model", model,
            "--assistant", assistant,
            "--host", host,
            "--port", str(port),
        ]
        _i = 0
        while _i < len(extra_argv):
            tok = extra_argv[_i]
            if tok in _GEMMA4_VALUE_FLAGS and _i + 1 < len(extra_argv):
                cmd += [tok, extra_argv[_i + 1]]
                _i += 2
                continue
            if tok in _GEMMA4_BOOL_FLAGS:
                cmd.append(tok)
            _i += 1
        return cmd
    if backend == "llamacpp":
        # Binary resolution order:
        #   1. $MLXS_LLAMA_SERVER_BIN (explicit override)
        #   2. ~/llama-mtp/build/bin/llama-server (MTP fork — gives ~1.5x on Qwen)
        #   3. "llama-server" on PATH (stock llama.cpp)
        bin_override = os.environ.get("MLXS_LLAMA_SERVER_BIN", "").strip()
        mtp_bin = os.path.expanduser("~/llama-mtp/build/bin/llama-server")
        if bin_override and os.path.isfile(os.path.expanduser(bin_override)):
            llama_bin = os.path.expanduser(bin_override)
        elif os.path.isfile(mtp_bin):
            llama_bin = mtp_bin
        else:
            llama_bin = "llama-server"
        # Default context window: 32768 (matches Hans's ContextBar reference
        # and keeps a 9B's KV cache to ~2 GB). Caller can still override via
        # extra_argv (`-c <N>` will override since llama.cpp takes the last
        # value for repeated flags).
        cmd = [
            llama_bin,
            "-m", model,
            "--port", str(port),
            "--host", host,
            "-c", "32768",
            "--jinja",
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


def _gemma4_translate_argv(argv: list[str]) -> tuple[list[str], str]:
    """Map `mlx serve` flags onto what mlxs.server.gemma4_mtp accepts.

    Returns (extra_argv, note). `--mtp-chain N` (max tokens drafted per step)
    is the same knob as gemma4's `--draft-tokens N`, so it's translated;
    the remaining MTP flags describe the Qwen sibling-head bank and have no
    gemma4 equivalent — they're dropped and named in `note`. Native gemma4
    flags (--draft-tokens, --cache-mib, --thinking) pass straight through;
    everything else (mlx-lm-only flags) is dropped silently — the gemma4
    parser is strict.
    """
    out: list[str] = []
    ignored: list[str] = []
    _MTP_VALUE = {"--mtp-heads", "--mtp-conf-threshold", "--mtp-sigma-step"}
    _MTP_BOOL = {"--mtp-per-pos-bank", "--no-mtp-per-pos-bank", "--no-mtp"}
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--mtp-chain" and i + 1 < len(argv):
            out += ["--draft-tokens", argv[i + 1]]
            i += 2
            continue
        if tok in _MTP_VALUE:
            ignored.append(tok)
            i += 2
            continue
        if tok in _MTP_BOOL:
            ignored.append(tok)
            i += 1
            continue
        if tok in _GEMMA4_VALUE_FLAGS and i + 1 < len(argv):
            out += [tok, argv[i + 1]]
            i += 2
            continue
        if tok in _GEMMA4_BOOL_FLAGS:
            out.append(tok)
        i += 1
    note = f"[mtp flags ignored for gemma4 backend: {' '.join(ignored)}]" if ignored else ""
    return out, note


def _rotate_serve_log(log_path: Path, keep: int = 5) -> None:
    """Archive the current serve log under a timestamp suffix and prune.

    The stderr tee is the only record of native aborts (Metal OOM, SIGKILL
    from OOM killer) — truncating on relaunch destroys the evidence of
    whatever killed the previous server. This rotation policy keeps the
    last `keep` archives per alias and writes new output to a fresh file.
    """
    if log_path.exists() and log_path.stat().st_size > 0:
        import time as _time
        ts = _time.strftime("%Y%m%d-%H%M%S")
        archived = log_path.with_name(f"{log_path.name}.{ts}")
        # If a rotation already happened within the same second, tack on a
        # counter so we don't clobber it.
        n = 1
        while archived.exists():
            archived = log_path.with_name(f"{log_path.name}.{ts}.{n}")
            n += 1
        try:
            log_path.rename(archived)
        except OSError:
            return
    try:
        archives = sorted(
            log_path.parent.glob(f"{log_path.name}.20*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return
    for old in archives[keep:]:
        try:
            old.unlink()
        except OSError:
            pass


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

    # Extract --backend <mlx|llamacpp|lithos> before forwarding argv to mlx-lm argparse.
    explicit_backend: str | None = None
    if "--backend" in argv:
        i = argv.index("--backend")
        if i + 1 < len(argv):
            explicit_backend = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
        else:
            print(_red("--backend requires a value (mlx, llamacpp, lithos, or gemma4)"), file=sys.stderr)
            return 1
        if explicit_backend not in ("mlx", "llamacpp", "lithos", "gemma4"):
            print(_red(f"--backend must be 'mlx', 'llamacpp', 'lithos', or 'gemma4', got {explicit_backend!r}"),
                  file=sys.stderr)
            return 1

    # Extract --assistant <repo|path> (gemma4 backend: the MTP draft checkpoint).
    # Overrides the preset's `assistant=`; meaningless for other backends.
    explicit_assistant: str | None = None
    if "--assistant" in argv:
        i = argv.index("--assistant")
        if i + 1 < len(argv):
            explicit_assistant = argv[i + 1]
            argv = argv[:i] + argv[i + 2:]
        else:
            print(_red("--assistant requires a value (HF repo id or local path)"), file=sys.stderr)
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

    # Track the alias for downstream MTP gating; None = not yet resolved.
    _resolved_preset = None

    # Alias as first positional: `mlx serve qwen ...` → `--model <repo/path> ...`
    if argv and not argv[0].startswith("-"):
        preset = by_alias(argv[0])
        if preset is not None:
            if preset.backend == "llamacpp":
                model_val = os.path.expanduser(preset.path) if preset.path else ""
                if explicit_backend is None:
                    explicit_backend = "llamacpp"
            elif preset.backend == "lithos":
                model_val = os.path.expanduser(preset.path) if preset.path else ""
                if explicit_backend is None:
                    explicit_backend = "lithos"
            else:
                model_val = preset.repo
            argv = ["--model", model_val] + argv[1:]
            _resolved_preset = preset
        else:
            # First positional is neither alias, profile, nor model path — refuse
            # rather than silently leaving it in argv (mlx-lm's argparse rejects
            # it later with a confusing "unrecognized arguments" line).
            from mlxs.models_registry import all_presets as _all_presets
            print(_red(f"[mlx] {argv[0]!r} is not a known model alias or profile"),
                  file=sys.stderr)
            aliases = ", ".join(p.alias for p in _all_presets()[:8])
            print(_dim(f"  known aliases: {aliases}, …  (mlx models)"), file=sys.stderr)
            print(_dim("  to serve a raw repo or path, use: mlx serve --model <repo|path>"),
                  file=sys.stderr)
            return 1

    # If no model specified (no alias, no --model), use the persistent default
    if "--model" not in argv:
        from mlxs import default_model as _dm
        default_alias = _dm.get()
        default = by_alias(default_alias)
        if default is not None:
            argv = ["--model", default.repo] + argv
            print(_dim(f"[mlx] no model specified — defaulting to {default.alias}"))
            _resolved_preset = default
        else:
            print(_yellow(f"[mlx] default {default_alias!r} is not a known preset"))
            return 1
    elif _resolved_preset is None:
        # User passed --model directly with a raw repo — try to recognize it via by_repo.
        from mlxs.models_registry import by_repo as _by_repo
        _i = argv.index("--model")
        if _i + 1 < len(argv):
            _resolved_preset = _by_repo(argv[_i + 1])

    # MTP gating: MTP head weights ship for Qwen3.5 only. Auto-disable for any
    # preset whose tags don't include "mtp", unless the user opted in/out explicitly.
    if (_resolved_preset is not None
            and "mtp" not in _resolved_preset.tags
            and "--no-mtp" not in argv
            and "--mtp-heads" not in argv):
        argv = argv + ["--no-mtp"]
        print(_dim(f"[mlx] {_resolved_preset.alias} has no MTP heads — adding --no-mtp"))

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

    # Heavy-model KV-cap default — large models (>= 30 GB est) pre-allocate
    # their KV cache aggressively. Default mlx-lm picks the model's full
    # native context (131k for llama-3.3-70B), which spikes resident memory
    # before the model is even ready to chat. 8192 tokens of pre-allocated
    # KV is plenty for any chat session and slashes that up-front spike,
    # which is what was getting the 70B SIGSTOP'd by jetsam under typical
    # macOS load. Skipped if the user supplied an explicit cap.
    _kv_already_set = any(
        a == "--max-kv-size" or (isinstance(a, str) and a.startswith("--max-kv-size="))
        for a in argv
    )
    if "--model" in argv and not _kv_already_set:
        _mi = argv.index("--model")
        _model_for_cap = argv[_mi + 1] if _mi + 1 < len(argv) else None
        _est = _parse_model_memory_gb(_model_for_cap) if _model_for_cap else None
        if isinstance(_est, (int, float)) and _est >= 30:
            argv = argv + ["--max-kv-size", "8192"]
            print(_dim(
                f"[mlx] heavy model (~{_est:.0f} GB est) — capping "
                "pre-allocated KV at 8192 tokens to keep startup memory "
                "in check (override with --max-context N or --ctx N)"
            ))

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
        elif model_repo.endswith(".lion") or (os.path.isfile(model_repo) and "lion" in model_repo.lower()):
            _preset_backend = "lithos"
    effective_backend: str = explicit_backend or _preset_backend or "mlx"

    # gemma4: resolve the assistant (draft) checkpoint — explicit flag wins,
    # then the preset's `assistant=`. Refuse early with a usable hint rather
    # than letting the server subprocess die on argparse.
    _assistant: str | None = None
    if effective_backend == "gemma4":
        _assistant = explicit_assistant
        if _assistant is None and model_repo:
            _pa = by_repo(model_repo)
            if _pa is not None:
                _assistant = getattr(_pa, "assistant", None)
        if not _assistant:
            print(_red(f"[mlx] gemma4 backend needs an MTP assistant checkpoint for {alias}"),
                  file=sys.stderr)
            print(_dim("       pass --assistant <repo|path>, e.g. "
                       "--assistant mlx-community/gemma-4-12B-it-qat-assistant-4bit"),
                  file=sys.stderr)
            return 1

    # Duplicate-model guard: refuse if a live server is already on the same
    # model, regardless of port/backend. Compares canonical keys so aliased
    # and path variants are treated as equal. Bypass: --force / MLX_FORCE=1.
    # Runs before --dry so a dry run surfaces the conflict too.
    if not foreground and not force:
        dup = _duplicate_serve_check(model_repo, alias)
        if dup is not None:
            print(_red(f"[mlx] refusing to start {alias}: this model is already being served"),
                  file=sys.stderr)
            print(_yellow(
                f"       live: {dup['live_model']} on port {dup['port']} "
                f"(pid {dup['pid']}, backend {dup['backend']})"
            ), file=sys.stderr)
            chat_target = dup['port'] if dup['port'] and dup['port'] != "?" else alias
            print(_dim(f"       chat:  mlx chat {chat_target}"), file=sys.stderr)
            print(_dim(f"       stop:  mlx stop {dup['port']}"), file=sys.stderr)
            print(_dim("       override: re-run with --force or MLX_FORCE=1"),
                  file=sys.stderr)
            return 1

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
        elif effective_backend == "gemma4":
            _dry_extra, _dry_note = _gemma4_translate_argv(argv)
            if _dry_note:
                print(_dim(_dry_note))
            child_cmd = _build_serve_cmd(
                backend="gemma4", model=model_repo or "",
                port=chosen_port, host="127.0.0.1", fg=True,
                log_level="WARNING", extra_argv=_dry_extra,
                assistant=_assistant,
            )
        elif effective_backend == "lithos":
            _MTP_FLAGS_DRY = {"--mtp-heads", "--mtp-chain", "--mtp-conf-threshold",
                              "--mtp-sigma-step", "--mtp-per-pos-bank",
                              "--no-mtp-per-pos-bank", "--no-mtp"}
            _dry_mtp = [a for a in argv if a in _MTP_FLAGS_DRY]
            if _dry_mtp:
                print(_dim(f"[mtp flags ignored for lithos backend: {' '.join(_dry_mtp)}]"))
            from mlxs.backends.lithos import build_lithos_cmd
            child_cmd = build_lithos_cmd(
                model=model_repo or "",
                port=chosen_port, host="127.0.0.1",
                log_level="WARNING",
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

    # Ghost sweep — clear orphan mlx processes / stale pidfiles before we
    # consume more memory. Silent when nothing is found. Skipped on --force
    # so explicit overrides don't touch anything the user wants preserved.
    if not foreground and not force:
        try:
            _preflight_ghost_sweep()
        except Exception as _e:
            # Never let preflight hygiene block a serve — log and continue.
            print(_dim(f"[mlx] ghost sweep skipped: {_e}"), file=sys.stderr)

    # OOM safeguard — runs for new background launches, skipped for foreground respawn or --force.
    if not foreground and not force:
        guard = _memory_guard(model_repo, alias)
        if guard is not None:
            print(_red(guard["message"]), file=sys.stderr)
            print(_yellow(f"  hint: {guard['hint']}"), file=sys.stderr)
            print(_dim("  override with --force or MLX_FORCE=1"), file=sys.stderr)
            return 1

    # Memory-aware refusal — if jetsam has killed this large model
    # repeatedly in the last hour, refuse with a plain-English message
    # naming the cause and the heavy apps competing for memory.
    # Skipped for foreground respawn / --force / MLX_FORCE_LARGE=1.
    _force_large = bool(os.environ.get("MLX_FORCE_LARGE"))
    if not foreground and not force and not _force_large:
        history = _jetsam_history_guard(model_repo, alias)
        if history is not None:
            print(history["message"], file=sys.stderr)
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
    elif effective_backend == "gemma4":
        _g_extra, _g_note = _gemma4_translate_argv(argv)
        if _g_note:
            print(_dim(_g_note))
        _serve_cmd = _build_serve_cmd(
            backend="gemma4",
            model=model_repo or "",
            port=chosen_port,
            host=_host,
            fg=True,
            log_level=_log_level,
            extra_argv=_g_extra,
            assistant=_assistant,
        )
    elif effective_backend == "lithos":
        if _mtp_extra:
            print(_dim(f"[mtp flags ignored for lithos backend: {' '.join(_mtp_extra)}]"))
        # For lithos, strip mlx-lm-only flags before forwarding as extra_argv.
        _MLXLM_ONLY = {
            "--log-level", "--host", "--port", "--model",
            "--prompt-cache-limit", "--max-tokens", "--draft-model",
            "--num-draft-tokens", "--chat-template-args", "--adapter-path",
        }
        _lithos_extra: list[str] = []
        _j = 0
        while _j < len(_clean_argv):
            tok = _clean_argv[_j]
            if tok in _MLXLM_ONLY:
                _j += 2
                continue
            _lithos_extra.append(tok)
            _j += 1
        from mlxs.backends.lithos import build_lithos_cmd
        _serve_cmd = build_lithos_cmd(
            model=model_repo or "",
            port=chosen_port,
            host=_host,
            log_level=_log_level,
        )
        # Forwarded flags (post-strip) tack onto the back; lithos-server
        # decides what to do with anything it doesn't recognize.
        _serve_cmd += _lithos_extra
    else:
        # MLX: pass all argv (including MTP flags) through as extra_argv is already in argv.
        # The respawn command for bg mode uses argv directly; fg uses serve_main.
        _serve_cmd = None  # unused for mlx bg mode (uses argv directly)

    # Background mode: respawn self with _MLX_SERVE_FG=1, detached, and stream phase transitions.
    if not foreground:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Failsafe log retention: rotate the previous session's tee to a
        # timestamped archive before opening. Never truncate — a process
        # that dies between rotation and the next start would otherwise
        # erase its own crash evidence.
        _rotate_serve_log(log_path, keep=5)
        # Banner offset — phase detection scans only from here, so stale
        # markers in (now-rotated) older sessions can't confuse us.
        import time as _time
        banner_ts = _time.strftime("%Y-%m-%dT%H:%M:%S")
        banner = (f"\n===== started {banner_ts} "
                  f"alias={alias} port={chosen_port} backend={effective_backend} =====\n")
        with open(log_path, "a") as _banner_fh:
            _banner_fh.write(banner)
            _banner_fh.flush()
        banner_offset = log_path.stat().st_size

        if effective_backend in ("llamacpp", "gemma4"):
            # llamacpp / gemma4: launch the backend directly, writing output to same log_path.
            with open(log_path, "a") as log:
                proc = subprocess.Popen(
                    _serve_cmd,
                    stdout=log, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
        elif effective_backend == "lithos":
            # lithos: launch the lithos backend subprocess directly. Fail loud if it can't start.
            with open(log_path, "a") as log:
                proc = subprocess.Popen(
                    _serve_cmd,
                    stdout=log, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
        else:
            env = {
                **os.environ,
                "_MLX_SERVE_FG": "1",
                "_MLX_SERVE_ALIAS": alias,
                "_MLX_SERVE_LOG_PATH": str(log_path),
                # Recorded on the `started` shutdown-log row so the
                # watchdog can restart with the same profile on crash.
                "_MLX_SERVE_PROFILE": profile_name or "",
            }
            with open(log_path, "a") as log:
                proc = subprocess.Popen(
                    [sys.executable, "-m", "mlxs", "serve", "--fg"] + argv,
                    stdout=log, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True, env=env,
                )
        print(_yellow(f"[mlx] {alias} starting") + _dim(f"  (pid {proc.pid}, port {chosen_port})"))

        # Each phase prints its own line with color + elapsed time. Detection is
        # substring-based against the log tail.
        if effective_backend == "llamacpp":
            _PHASES = [  # llamacpp phase markers (llama-server log strings)
                ("llm_load_tensors",    "loading weights"),
                ("llama_kv_cache",      "KV cache allocated"),
                ("HTTP server listening", "HTTP server ready"),
            ]
        elif effective_backend == "gemma4":
            _PHASES = [  # mlxs.server.gemma4_mtp phase markers
                ("Loading text target", "loading target weights"),
                ("Loading assistant",   "loading MTP assistant"),
                ("Ready:",              "warmup done — starting HTTP server"),
                ("Listening on",        "HTTP server ready"),
            ]
        elif effective_backend == "lithos":
            from mlxs.backends.lithos import get_phase_markers
            _PHASES = get_phase_markers()
        else:
            _PHASES = [  # mlx phase markers
                ("loading ",            "loading weights"),
                ("patch_model applied", "kernels compiled (V5 mx.compile)"),
                ("MTP bank ready",      "MTP bank ready"),
                ("MTP warmup done",     "warmup done — starting HTTP server"),
            ]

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
                # Read only from banner_offset so markers from prior (rotated)
                # sessions can't produce false positives on a fresh start.
                try:
                    with open(log_path, "r", errors="replace") as _lf:
                        _lf.seek(banner_offset)
                        log_text = _lf.read()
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

    if effective_backend == "gemma4":
        # Foreground gemma4: exec the MTP server directly (replaces this process).
        os.execvp(_serve_cmd[0], _serve_cmd)

    if effective_backend == "lithos":
        # Foreground lithos: exec the lithos subprocess directly (replaces this process).
        # No try/except fallback per spec — fail loud if the binary isn't found.
        os.execvp(_serve_cmd[0], _serve_cmd)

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


def _probe_mtp_available(host: str, port: int) -> bool:
    """Return True if the server has MTP loaded and the /v1/mtp endpoint is live.

    Probes with a 1-token request. 200 → MTP is on. 503 → bank not loaded. Other →
    unknown, treat as off. The probe counts as one inference but with max_tokens=1.
    """
    import json as _json, urllib.request as _ureq, urllib.error as _uerr
    payload = _json.dumps({
        "messages": [{"role": "user", "content": "x"}],
        "max_tokens": 1,
        "stream": False,
    }).encode()
    req = _ureq.Request(f"http://{host}:{port}/v1/mtp/chat/completions",
                        data=payload,
                        headers={"Content-Type": "application/json"})
    try:
        with _ureq.urlopen(req, timeout=30) as r:
            return r.status == 200
    except _uerr.HTTPError:
        return False
    except Exception:
        return False


def _bench_running_server(host: str, port: int, *, prompt: str, runs: int,
                           max_tokens: int, label: str = "",
                           endpoint: str = "/v1/chat/completions",
                           mtp_tag: str = "") -> dict:
    """Run N completions against a live server, return timing stats.

    `endpoint` selects the URL path; `/v1/mtp/chat/completions` exercises MTP,
    `/v1/chat/completions` is stock mlx-lm (classical spec decode only if
    --draft-model was set at serve time). `mtp_tag` is a short string shown in
    each per-run line so the user can see at a glance which path was hit.
    """
    import json as _json, urllib.request as _ureq, time as _time
    samples: list[dict] = []
    payload = _json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()
    for _n in range(runs):
        req = _ureq.Request(f"http://{host}:{port}{endpoint}",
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
        _tag = f"  {mtp_tag}" if mtp_tag else ""
        print(f"  {_dim(f'run {_n+1}/{runs}')}  {_green(_tps_str + ' tok/s')}  "
              f"{_cyan(f'{completion} tok / {elapsed:.2f}s')}{_tag}")
    if not samples:
        return {"label": label, "runs": 0, "endpoint": endpoint}
    tpss = [s["server_tps"] or s["wall_tps"] for s in samples]
    tpss.sort()
    mean = sum(tpss) / len(tpss)
    p50 = tpss[len(tpss) // 2]
    p95 = tpss[int(len(tpss) * 0.95)] if len(tpss) >= 2 else tpss[-1]
    return {
        "label": label, "runs": len(samples), "endpoint": endpoint,
        "mean": mean, "p50": p50, "p95": p95, "min": min(tpss), "max": max(tpss),
        "samples": samples,
    }


def _resolve_bench_endpoints(host: str, port: int, mtp_flag: str, compare: bool) -> list[tuple[str, str]]:
    """Return list of (endpoint_path, display_tag) pairs to bench.

    mtp_flag: 'auto' (probe), 'on' (force MTP), 'off' (force stock).
    compare: if True, always return both paths back-to-back.
    """
    stock = ("/v1/chat/completions", _dim("mtp=off"))
    mtp   = ("/v1/mtp/chat/completions", _magenta("mtp=on"))
    if compare:
        return [stock, mtp]
    if mtp_flag == "on":
        return [mtp]
    if mtp_flag == "off":
        return [stock]
    # auto: probe, pick MTP if available
    if _probe_mtp_available(host, port):
        return [mtp]
    return [stock]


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


def _cmd_ab(argv: list[str]) -> int:
    """mlx ab — A/B two inference backends on identical prompts."""
    from mlxs.bench.ab import main as ab_main
    return ab_main(argv)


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
    _add_mtp_bench_args(ap)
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
        results.extend(_bench_target(host, port, label,
            prompt=args.prompt, runs=args.runs, max_tokens=args.tokens,
            mtp=args.mtp, compare=args.compare))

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
    print(_dim("        mlx benchmark <choice> --compare                   (A/B MTP on vs off)"))
    print(_dim("        mlx benchmark <choice> --mtp on|off|auto           (force MTP routing)"))
    print(_dim("Advanced: mlx benchmark --mode v7|v5|adaptive   (full harness)"))
    return 0


def _add_mtp_bench_args(ap: argparse.ArgumentParser) -> None:
    """Add --mtp / --compare flags to a bench argparse parser."""
    ap.add_argument("--mtp", choices=("auto", "on", "off"), default="auto",
        help="Route to MTP endpoint: auto=probe, on=force /v1/mtp/chat/completions, off=force /v1/chat/completions")
    ap.add_argument("--compare", action="store_true",
        help="Bench both endpoints back-to-back (MTP on vs off) so the delta is visible")


def _bench_target(host: str, port: int, label: str, *, prompt: str, runs: int,
                   max_tokens: int, mtp: str, compare: bool) -> list[dict]:
    """Bench one (host, port) target, possibly across both endpoints. Returns list of results."""
    results: list[dict] = []
    endpoints = _resolve_bench_endpoints(host, port, mtp, compare)
    for path, tag in endpoints:
        tag_plain = "mtp=on" if path.endswith("/mtp/chat/completions") else "mtp=off"
        row_label = f"{label} {tag_plain}" if len(endpoints) > 1 else label
        results.append(_bench_running_server(
            host, port,
            prompt=prompt, runs=runs, max_tokens=max_tokens,
            label=row_label, endpoint=path, mtp_tag=tag,
        ))
    return results


def _cmd_bench_port(port: int, rest: list[str]) -> int:
    """Bench a single running server identified by port."""
    ap = argparse.ArgumentParser(prog=f"mlx benchmark {port}")
    ap.add_argument("--prompt", default="Count from 1 to 100, separated by commas.")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=256)
    _add_mtp_bench_args(ap)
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
    results = _bench_target(host, port_n, label,
        prompt=args.prompt, runs=args.runs, max_tokens=args.tokens,
        mtp=args.mtp, compare=args.compare)
    _print_bench_summary(results, head="port")
    return 0


def _cmd_bench_servers(rest: list[str]) -> int:
    """Bench every running server, looped by port."""
    ap = argparse.ArgumentParser(prog="mlx benchmark servers")
    ap.add_argument("--prompt", default="Count from 1 to 100, separated by commas.")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=256)
    _add_mtp_bench_args(ap)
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
        results.extend(_bench_target(host, port, label,
            prompt=args.prompt, runs=args.runs, max_tokens=args.tokens,
            mtp=args.mtp, compare=args.compare))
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
        description="Consume a candidates JSONL and run mlx_lm.lora.",
    )
    ap.add_argument("--model", default=None,
                    help="Filter/override target model (must match target_model in queue)")
    ap.add_argument("--iters", type=int, default=200, help="LoRA iterations (default 200)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Only emit the command; do not run it")
    ap.add_argument("--queue", default=None,
                    help="Override queue path (default ~/.mlx/candidates.jsonl). "
                         "Use this to stage from candidates.fabricated.jsonl for evaluation data, "
                         "or any other JSONL whose records carry {target_model, messages}.")
    args = ap.parse_args(rest)

    qp = Path(args.queue).expanduser() if args.queue else _train_queue_path()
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
    from mlxs.models_registry import resolve as _resolve_alias
    ap = argparse.ArgumentParser(prog="mlx generate", description="One-shot MTP generation")
    ap.add_argument("--model", default=_resolve_alias("qwen"))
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

# _CHAT_TOOLS_ADDENDUM and _SOFT_TOOLS_ADDENDUM removed 2026-04-24.
# The OpenAI schema-tool register is poison on this system. The model never
# receives a `tools` array and never emits `<call>...</call>` blocks. The
# cooperative grammar (`mlx chat --execute`) is the way: prose with backticked
# commands, parsed and gated by the human, output returned as a transcript.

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


def _pid_listen_port(pid: int) -> int | None:
    """Return the TCP port `pid` is LISTENing on, or None if not bound.

    Authoritative: lsof asks the kernel which port the process actually
    owns. This is what fixes the argv-says-8081-but-really-8082 drift
    that `mlx serve`'s auto-port-pick introduces when the requested port
    was busy. Picks the first LISTEN port if the process has several
    (rare for mlx serve — one bind).
    """
    if pid <= 0:
        return None
    try:
        out = subprocess.run(
            ["lsof", "-a", "-p", str(pid), "-iTCP", "-sTCP:LISTEN", "-n", "-P"],
            capture_output=True, text=True, timeout=2,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    # lsof lines look like:
    # Python  10519 josh  9u IPv4 0x... 0t0 TCP 127.0.0.1:8082 (LISTEN)
    for line in out.stdout.splitlines()[1:]:
        m = re.search(r":(\d+)\s+\(LISTEN\)", line)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                continue
    return None


def _port_listening(port: str | int) -> bool:
    """True if any process holds a TCP LISTEN on `port`. Cheap — used to
    filter out ps-matching processes that are mid-startup, dying, or
    zombied without a bound socket. Avoids the class of bug where
    `mlx status` lists a server that the menubar's health probe (and
    reality) both say is gone."""
    try:
        port_i = int(port)
    except (TypeError, ValueError):
        return False
    try:
        out = subprocess.run(
            ["lsof", f"-iTCP:{port_i}", "-sTCP:LISTEN", "-n", "-P"],
            capture_output=True, text=True, timeout=2,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return True  # can't probe — don't hide the row, fail open
    return out.returncode == 0 and bool(out.stdout.strip())


def _find_servers(verify_listening: bool = True) -> list[dict]:
    """Return a list of running MLX server/proxy processes.

    Primary source: ps scan matching `_SERVER_PATTERN`.
    Secondary source: union with the pidfile-tracked proxy at ~/.mlx/proxy.pid,
    so a proxy whose argv doesn't match the regex is still counted (belt-and-suspenders).

    When `verify_listening=True` (default), each server row is filtered to
    those actually holding the declared port. A process that matches the
    pattern but isn't listening is almost always a zombie or mid-shutdown
    — it's the source of the classic "CLI says served, menubar disagrees"
    divergence. Disable via `verify_listening=False` for diagnostics
    (`mlx health` uses this path to see mid-startup servers).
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
        # Port resolution: argv says what was requested, lsof says what
        # actually bound. They diverge when `mlx serve` auto-rolls past a
        # busy port (--port 8081 requested, auto-rolled to 8082). Without
        # lsof-authority, the listener-verification filter below drops
        # the row — the "mlx status sees nothing" bug.
        actual_port = _pid_listen_port(pid_i)
        argv_port_match = re.search(r"--port[= ](\d+)", args)
        argv_port = argv_port_match.group(1) if argv_port_match else None
        port = str(actual_port) if actual_port else (argv_port or "?")
        model_match = re.search(r"--model[= ](\S+)", args) or re.search(r"\s-m\s+(\S+)", args)
        # `serve` exposes /v1/chat/completions; `proxy` exposes /v1/messages.
        # Chat/query must filter to serve only — see _resolve_server.
        kind = "proxy" if re.search(r"\bproxy\b", args) else "serve"
        # Detect backend from process args
        if re.search(r"\bllama-server\b|\bllama\.cpp\b", args):
            backend = "llamacpp"
        elif "mlxs.server.gemma4_mtp" in args:
            backend = "gemma4"
        else:
            backend = "mlx"
        servers.append({
            "pid": pid_i,
            "port": port,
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

    # Listener-verification filter: drop rows whose declared port has no
    # TCP LISTEN owner. Keeps remotes (handled separately) and rows with
    # unknown ports. Ghost-hunting callers pass verify_listening=False.
    if verify_listening:
        verified: list[dict] = []
        for s in servers:
            if s.get("backend") == "remote":
                verified.append(s)
                continue
            port = s.get("port")
            # Drop rows with no discoverable port — these are short-lived
            # transitional processes (a Popen parent that's still resolving
            # argv, a test-runner, etc.). Keeping them made the menubar
            # flash a "?" row with 0 GB on every poll.
            if not port or port == "?":
                continue
            if _port_listening(port):
                verified.append(s)
        return verified
    return servers


def _print_health_banner() -> None:
    """One-line health summary atop `mlx status` when anything isn't OK.

    Reads through mlxs.health so it benefits from detect_missing_shutdowns
    on every invocation — a tracked server that died silently gets moved
    into the crash list and surfaced here before you can miss it.
    """
    try:
        from mlxs import health as _h
        report = _h.health_report()
    except Exception:
        return
    sev = report.get("severity", "ok")
    if sev == "ok":
        return
    sev_c = {"warn": _yellow, "crit": _red}.get(sev, _yellow)
    icon = "!" if sev == "warn" else "!!"
    # If there are auto-safe actions queued, the fastest fix is `mlx heal`.
    # Otherwise point at `mlx health` so the user can see the detail and
    # decide (interactive ghost-kill, sudo confirmation, etc.).
    auto_actions = [a for a in report.get("actions", []) or [] if a.get("auto_safe")]
    tail = "— run `mlx heal`" if auto_actions else "— run `mlx health` for detail"
    print(f"{sev_c(icon)} {report.get('banner', '')}  {_dim(tail)}")


def _cmd_ps(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mlx status", description="List running MLX servers")
    ap.add_argument("-v", "--verbose", action="store_true", help="show full command line")
    ap.add_argument("--no-health", action="store_true",
                    help="suppress the health banner")
    args = ap.parse_args(argv)

    if not args.no_health:
        _print_health_banner()

    servers = _find_servers()
    if not servers:
        print(_dim("No MLX servers running."))
        print(_dim("  start one:  mlx serve <model>"))
        return 0

    _render_servers(servers, verbose=args.verbose)
    return 0


def _cmd_servers(argv: list[str]) -> int:
    """`mlx servers` — one line per running server, launch details, no banner.

    Distinct from `mlx status` (which prepends the health banner and
    uses the multi-line renderer). This is the "just show me what's
    running" surface: scriptable, tight, no nagging.
    """
    ap = argparse.ArgumentParser(
        prog="mlx servers",
        description="One line per running MLX server with launch details",
    )
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="show full argv and RSS")
    args = ap.parse_args(argv)

    servers = _find_servers()
    if not servers:
        print(_dim("no mlx servers running"))
        return 0

    # Probe health for every server in parallel so the total wait is
    # max(per-server probe latency) rather than the sum.
    import threading as _thr_sv
    _health_results: dict[int, bool] = {}  # pid → healthy

    def _probe(s: dict) -> None:
        host = s.get("host", "127.0.0.1")
        try:
            port_i = int(s["port"])
        except (TypeError, ValueError, KeyError):
            _health_results[s["pid"]] = False
            return
        _health_results[s["pid"]] = (_server_health(host, port_i) is not None)

    _probe_threads = [_thr_sv.Thread(target=_probe, args=(s,), daemon=True) for s in servers]
    for t in _probe_threads:
        t.start()
    for t in _probe_threads:
        t.join(timeout=3)

    # Compute column widths once for alignment across rows.
    aliases = []
    for s in servers:
        aliases.append(s.get("alias") or _shortname_for(s.get("model", "?")))
    name_w = max(len(a) for a in aliases) if aliases else 6
    port_w = max(len(str(s.get("port", "?"))) for s in servers)

    for s, alias in zip(servers, aliases):
        port = str(s.get("port", "?"))
        pid = s.get("pid", "?")
        model_short = _shortname_for(s.get("model", "") or "")
        args_str = s.get("args", "") or ""

        # Launch details: flags from argv that differ from defaults.
        # Priority order — what matters for "why did this launch like this":
        #   --profile (if present on cmdline — usually not, but sometimes)
        #   --port (as requested, may differ from actual bound port)
        #   --model (redundant with model_short but shows exact path)
        #   --socratic, --no-mtp, --fg — boolean mode flags
        #   --max-kv-size, --prompt-cache-limit, --max-tokens
        #   --temp, --top-p if non-default
        #   --draft-model --num-draft-tokens
        cfg = _parse_server_args(args_str)
        details: list[str] = []

        # Mode flags (booleans) — concise.
        mode_bits: list[str] = []
        if "--socratic" in cfg: mode_bits.append("socratic")
        if "--no-mtp" in cfg:   mode_bits.append("no-mtp")
        if "--fg" in args_str.split():  mode_bits.append("fg")
        if mode_bits:
            details.append(_yellow(",".join(mode_bits)))

        # Context
        kv_cap = cfg.get("--max-kv-size")
        if kv_cap and kv_cap.isdigit():
            details.append(f"ctx={int(kv_cap):,}")

        cache = cfg.get("--prompt-cache-limit")
        if cache:
            details.append(f"cache={cache}")

        mt = cfg.get("--max-tokens")
        if mt:
            details.append(f"max-out={mt}")

        # Draft / speculative
        draft = cfg.get("--draft-model")
        if draft:
            ndt = cfg.get("--num-draft-tokens", "?")
            details.append(f"draft={_shortname_for(draft)}/n={ndt}")

        # Metal heap (highest-signal for diagnosing the cap situation)
        metal = cfg.get("--metal-memory-gb")
        if metal:
            details.append(f"metal={metal}G")

        # Temperature / sampling — only surface if non-default (temp=0.0 is default)
        temp = cfg.get("--temp")
        if temp and temp not in ("0.0", "0"):
            details.append(f"temp={temp}")
        top_p = cfg.get("--top-p")
        if top_p and top_p not in ("1.0", "1"):
            details.append(f"top-p={top_p}")

        # Argv-requested port (surface when it differs from actual bound
        # port — this is the "--port 8081 but really on 8082" case that
        # makes auto-rolled servers confusing).
        argv_port = cfg.get("--port")
        if argv_port and argv_port != port:
            details.append(_yellow(f"argv --port={argv_port}"))

        kind_tag = ""
        if s.get("kind") == "proxy":
            kind_tag = _dim("[proxy]")
        elif s.get("backend") == "remote":
            kind_tag = _dim("[remote]")

        healthy = _health_results.get(s.get("pid"), True)
        health_tag = _green("[ok]") if healthy else _red("[down — run: mlx stop --force " + port + "]")

        line = (f"{_cyan(alias.ljust(name_w))}  "
                f"{_green(':' + port.ljust(port_w))}  "
                f"{_dim('pid=' + str(pid))}  "
                f"{health_tag}  "
                f"{model_short}")
        if kind_tag:
            line += f"  {kind_tag}"
        if details:
            line += "  " + "  ".join(details)
        print(line)

        if args.verbose:
            # RSS probe
            try:
                rss_kb = subprocess.check_output(
                    ["ps", "-o", "rss=", "-p", str(pid)],
                    text=True, stderr=subprocess.DEVNULL,
                ).strip()
                rss_gb = int(rss_kb) / 1024 / 1024 if rss_kb else 0.0
            except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
                rss_gb = 0.0
            print(_dim(f"  rss={rss_gb:.1f}G  uptime={_server_uptime(int(pid)) if str(pid).isdigit() else '?'}"))
            print(_dim(f"  argv: {args_str}"))
    return 0


_HF_CACHE_SNAPSHOT_RE = re.compile(r"models--([^/]+?)--([^/]+?)/snapshots/[0-9a-f]+/?$")


def _hf_cache_repo_id(path: str) -> str | None:
    """Decode an HF hub cache snapshot path back to its `org/name` repo id.

    `~/.cache/huggingface/hub/models--mlx-community--gemma-4-12B-it-qat-OptiQ-4bit/snapshots/63912b8…`
    → `mlx-community/gemma-4-12B-it-qat-OptiQ-4bit`. Servers launched with a
    resolved snapshot dir as --model (e.g. mlxs.server.gemma4_mtp) otherwise
    show up as a bare commit hash in `mlx status` / `mlx chat`.
    Returns None when `path` isn't a snapshot path.
    """
    if not path:
        return None
    m = _HF_CACHE_SNAPSHOT_RE.search(path.rstrip("/") + "/")
    if not m:
        return None
    org, name = m.group(1), m.group(2)
    return f"{org}/{name}"


def _shortname_for(model: str) -> str:
    from mlxs.models_registry import all_presets, by_repo
    if not model or model == "?":
        return _dim("?")
    p = by_repo(model)
    if p:
        return p.alias
    # HF cache snapshot dir → repo id → preset alias, or the repo's name segment.
    _repo_id = _hf_cache_repo_id(model)
    if _repo_id:
        p = by_repo(_repo_id)
        if p:
            return p.alias
        model = _repo_id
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
    Returns GB including empirical overhead for KV cache + activations + MLX
    buffers + tokenizer + initial context allocation. None if unparseable.

    Overhead factor: empirically 1.9× to 2.3× observed in practice. The
    old 1.25× value was systematically optimistic — it under-estimated
    by ~60% on real workloads, leading to OOM kills under jetsam
    pressure. Default is now 2.0×; override with MLX_MEM_OVERHEAD env
    var if your workload's KV usage is unusual.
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
    try:
        overhead = float(os.environ.get("MLX_MEM_OVERHEAD", "2.0"))
    except ValueError:
        overhead = 2.0
    return params_bytes * overhead / 1e9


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
    # Unfiltered — mid-startup processes consume memory too; including
    # them prevents the OOM guard from letting a second serve squeeze in
    # while the first is still loading weights.
    return sum(_rss_gb(s["pid"]) for s in _find_servers(verify_listening=False))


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


# ─── memory-aware refusal: jetsam history + competing apps ───────────────
# When a model alias has been jetsam-killed repeatedly in the recent past,
# refuse to spawn it again with a plain-English explanation. The user's
# explicit ask: "build in actually english that says jetsam stopped this
# for this reason not computer talk".

def _recent_jetsam_kills(alias: str, *, window_s: float = 3600) -> list[dict]:
    """Read shutdown.jsonl + jetsam.jsonl, return entries in the last
    ``window_s`` seconds that look jetsam-caused for ``alias``.

    Sources:
      - ``~/.mlx/logs/shutdown.jsonl`` — server-death log. Match when
        ``diagnostic`` mentions "jetsam" OR ``system_evidence.signatures``
        / ``kernel_evidence.signatures`` contain "pressure_kill" / "jetsam",
        AND the row's alias or model resolves to ``alias``.
      - ``~/.mlx/logs/jetsam.jsonl`` — pressure event log written by
        ``mlxs.jetsam``. Match ``graceful_sacrifice`` rows whose model
        resolves to ``alias``, and ``pressure_state`` rows with
        ``state == "critical"``.

    Returns ``list[dict]`` sorted by ``ts`` ascending. Each dict carries at
    least ``ts``, ``source`` ("shutdown" | "jetsam"), and ``event``.
    """
    import json as _json
    import time as _time

    now = _time.time()
    cutoff = now - max(0.0, float(window_s))
    out: list[dict] = []

    # Resolve alias → canonical key so we can match shutdown rows whose
    # only identifier is ``model``.
    target_key = ""
    target_alias = (alias or "").strip().lower()
    try:
        from mlxs.models_registry import by_alias as _by_alias
        _p = _by_alias(alias) if alias else None
        if _p is not None:
            target_key = _canonical_model_key(_p.repo) or ""
    except Exception:  # noqa: BLE001
        target_key = ""

    def _matches_alias(row: dict) -> bool:
        ra = (row.get("alias") or "").strip().lower()
        if target_alias and ra and ra == target_alias:
            return True
        rm = row.get("model") or ""
        if rm:
            if target_key and _canonical_model_key(rm) == target_key:
                return True
            # Fallback: alias name appears inside the model repo (covers
            # "Llama-3.3-70B" ↔ "llama").
            if target_alias and target_alias in rm.lower():
                return True
        return False

    # 1. shutdown.jsonl — server-death log.
    shutdown_path = Path.home() / ".mlx" / "logs" / "shutdown.jsonl"
    if shutdown_path.exists():
        try:
            with shutdown_path.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = _json.loads(line)
                    except _json.JSONDecodeError:
                        continue
                    ts = row.get("ts")
                    if not isinstance(ts, (int, float)) or ts < cutoff:
                        continue
                    diag = (row.get("diagnostic") or "").lower()
                    sys_sigs = (row.get("system_evidence") or {}).get("signatures") or []
                    kern_sigs = (row.get("kernel_evidence") or {}).get("signatures") or []
                    is_jetsam = (
                        "jetsam" in diag
                        or "pressure_kill" in sys_sigs
                        or "jetsam" in kern_sigs
                        or "pressure_kill" in kern_sigs
                    )
                    if not is_jetsam:
                        continue
                    if not _matches_alias(row):
                        continue
                    out.append({
                        "ts": float(ts),
                        "source": "shutdown",
                        "event": row.get("event", "disappeared"),
                        "alias": row.get("alias"),
                        "model": row.get("model"),
                        "diagnostic": row.get("diagnostic"),
                    })
        except OSError:
            pass

    # 2. jetsam.jsonl — pressure event log.
    pressure_path = Path.home() / ".mlx" / "logs" / "jetsam.jsonl"
    if pressure_path.exists():
        try:
            with pressure_path.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = _json.loads(line)
                    except _json.JSONDecodeError:
                        continue
                    ts = row.get("ts")
                    if not isinstance(ts, (int, float)) or ts < cutoff:
                        continue
                    ev = row.get("event") or ""
                    if ev == "graceful_sacrifice":
                        if not _matches_alias(row):
                            continue
                        out.append({
                            "ts": float(ts),
                            "source": "jetsam",
                            "event": ev,
                            "model": row.get("model"),
                            "reason": row.get("reason"),
                        })
                    elif ev == "pressure_state" and (row.get("state") == "critical"):
                        # Critical pressure isn't alias-specific, but it
                        # still witnesses the same hostile environment.
                        out.append({
                            "ts": float(ts),
                            "source": "jetsam",
                            "event": ev,
                            "state": row.get("state"),
                            "level": row.get("level"),
                        })
        except OSError:
            pass

    out.sort(key=lambda r: r.get("ts", 0.0))
    return out


def _competing_memory_apps(top_n: int = 3) -> list[dict]:
    """Return up to ``top_n`` heavy non-mlxs processes by RSS.

    Uses ``ps -axm -o rss=,comm=``. Filters out kernel tasks, mlx-related
    processes, and items below ~200 MB. Returns dicts shaped
    ``{name, rss_gb}`` sorted by RSS descending. Best-effort: returns ``[]``
    on any failure (the caller should treat absence as "couldn't check").
    """
    try:
        out = subprocess.check_output(
            ["ps", "-axm", "-o", "rss=,comm="],
            text=True, stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []

    # Aggregate by friendly app name. macOS apps spawn many helper procs
    # (Chrome alone has ~30); we want the sum, not 30 separate rows.
    totals: dict[str, float] = {}
    for raw in out.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        try:
            rss_kb = int(parts[0])
        except ValueError:
            continue
        if rss_kb < 50_000:  # below ~50 MB — noise
            continue
        comm = parts[1].strip()
        comm_lower = comm.lower()
        # Skip kernel + mlx + python harness procs.
        if not comm or comm.startswith("/kernel") or comm == "kernel_task":
            continue
        if "mlx" in comm_lower or "/mlxs/" in comm_lower:
            continue
        if comm.endswith("/mlx") or comm.endswith("/mlx-server"):
            continue
        # Friendly names: collapse Helper variants to the parent app.
        base = os.path.basename(comm) or comm
        # Strip ".app/Contents/MacOS/Foo" → "Foo"
        if ".app/" in comm:
            try:
                app_part = comm.split(".app/", 1)[0]
                base = os.path.basename(app_part) or base
            except Exception:  # noqa: BLE001
                pass
        # Common helper-process collapsing.
        for prefix in ("Google Chrome", "Microsoft Edge", "Slack", "Signal",
                       "Cursor", "Code", "Visual Studio Code", "Firefox",
                       "Safari", "Spotify", "Notion", "Discord", "Zoom",
                       "Docker", "OrbStack"):
            if prefix.lower() in comm_lower:
                base = prefix
                break
        # Filter the python harness running this very check.
        if base.lower() in ("python", "python3", "python3.11", "python3.12"):
            continue
        totals[base] = totals.get(base, 0.0) + (rss_kb / 1024 / 1024)  # KB → GB

    ranked = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
    out_rows: list[dict] = []
    for name, gb in ranked:
        if gb < 0.2:  # under 200 MB — not really competing
            continue
        out_rows.append({"name": name, "rss_gb": round(gb, 1)})
        if len(out_rows) >= max(1, int(top_n)):
            break
    return out_rows


def _jetsam_history_guard(model_repo: str | None, alias: str,
                          *, min_kills: int = 2,
                          large_threshold_gb: float = 30.0,
                          window_s: float = 3600) -> dict | None:
    """If this alias has been jetsam-killed ``>= min_kills`` times in the
    last ``window_s`` and the model is large (``>= large_threshold_gb``),
    return a plain-English refusal payload. Else None.

    The returned dict has ``message`` (multi-line, color-formatted) and
    ``snap`` (the underlying memory snapshot).
    """
    if not alias:
        return None
    est = _parse_model_memory_gb(model_repo) if model_repo else None
    # Don't refuse small models — the user explicitly asked that 3B and
    # smaller never trigger this.
    if est is None or est < float(large_threshold_gb):
        return None

    events = _recent_jetsam_kills(alias, window_s=window_s)
    # Count alias-attributed kills (graceful_sacrifice + shutdown
    # disappeared rows). Bare critical-pressure rows are environmental
    # context, not per-alias kills, so they don't count toward the
    # threshold but DO get reported in the message.
    kill_events = [
        e for e in events
        if e.get("event") in ("disappeared", "graceful_sacrifice")
    ]
    if len(kill_events) < int(min_kills):
        return None

    import time as _time
    now = _time.time()
    most_recent = max((e["ts"] for e in kill_events), key=lambda t: t)
    earliest = min((e["ts"] for e in kill_events), key=lambda t: t)
    age_recent_min = max(0.0, (now - most_recent) / 60.0)
    span_min = max(0.0, (now - earliest) / 60.0)

    free_gb = _available_memory_gb()
    apps = _competing_memory_apps(top_n=3)

    # ── Build the message in plain English. ─────────────────────────────
    def _fmt_age(min_v: float) -> str:
        if min_v < 1.0:
            secs = int(round(min_v * 60))
            return f"{secs} seconds ago" if secs != 1 else "1 second ago"
        if min_v < 90:
            m = int(round(min_v))
            return f"{m} minutes ago" if m != 1 else "1 minute ago"
        h = min_v / 60.0
        return f"{h:.1f} hours ago"

    n = len(kill_events)
    times_word = "time" if n == 1 else "times"
    lines: list[str] = []
    lines.append(_red(_bold(f"Refusing to start {alias}.")))
    lines.append("")
    lines.append(
        f"macOS jetsam has killed this model {_bold(str(n))} {times_word} "
        f"in the last {_fmt_age(span_min)[:-4].strip() or 'hour'} "
        f"because the system was running out of memory. "
        f"The most recent kill was {_bold(_fmt_age(age_recent_min))}."
    )
    lines.append("")

    if apps:
        lines.append("Right now you have these heavy processes competing for memory:")
        for a in apps:
            name = str(a.get("name", "?"))
            gb = float(a.get("rss_gb", 0.0))
            lines.append(f"  {_yellow('•')} {name.ljust(18)} {_bold(f'{gb:.1f} GB')}")
        lines.append("")
    else:
        lines.append(_dim("(could not enumerate heavy processes — ps unavailable)"))
        lines.append("")

    free_str = f"{free_gb:.0f} GB free" if free_gb > 0 else "(free memory unknown)"
    lines.append(
        f"This model needs {_bold(f'~{est:.0f} GB')} and your system has "
        f"{_bold(free_str)}, but free memory is fragile — pressure events "
        f"have been frequent. To proceed:"
    )
    lines.append("")

    # Suggest closing the top apps if they sum to a meaningful number.
    if apps:
        recoverable = sum(float(a.get("rss_gb", 0.0)) for a in apps)
        names = " / ".join(str(a.get("name", "?")) for a in apps[:3])
        lines.append(
            f"  {_yellow('•')} Close {names} "
            f"{_dim(f'(recommended: frees ~{recoverable:.0f} GB)')}"
        )
    lines.append(
        f"  {_yellow('•')} Or override:  {_bold(f'MLX_FORCE_LARGE=1 mlx serve {alias}')}"
    )
    lines.append(
        f"  {_yellow('•')} Or use a smaller model:  "
        f"{_bold('mlx serve mlx-community/Llama-3.2-3B-Instruct-4bit')}"
    )

    return {
        "message": "\n".join(lines),
        "n_kills": n,
        "most_recent_min": age_recent_min,
        "span_min": span_min,
        "est_gb": est,
        "free_gb": free_gb,
        "apps": apps,
    }


def _canonical_model_key(model: str | None) -> str:
    """Normalize a model string to a comparable key.

    Resolution order: preset by_repo → preset by_alias → strip a local path
    down to its basename. Two servers compare equal when their canonical
    keys are equal — catches `qwen` vs `mlx-community/Qwen3.5-27B-4bit`
    vs `/Volumes/.../Qwen3.5-27B-4bit`.
    """
    if not model:
        return ""
    from mlxs.models_registry import by_repo as _by_repo, by_alias as _by_alias
    p = _by_repo(model) or _by_alias(model)
    if p:
        return f"preset:{p.alias}"
    # HF cache snapshot dir (how gemma4_mtp gets launched) → repo id → preset.
    _repo_id = _hf_cache_repo_id(model)
    if _repo_id:
        p = _by_repo(_repo_id)
        if p:
            return f"preset:{p.alias}"
        model = _repo_id
    m = model.rstrip("/")
    base = os.path.basename(m)
    if base == "current":
        base = os.path.basename(os.path.dirname(m))
    return f"path:{base.lower()}"


def _duplicate_serve_check(model_repo: str | None, alias: str) -> dict | None:
    """If a live server is already serving this model, return a blocker
    dict. Compares canonical keys, so aliased / path variants match."""
    if not model_repo:
        return None
    want_key = _canonical_model_key(model_repo)
    if not want_key:
        return None
    # Unfiltered — a mid-startup duplicate is still a duplicate, and
    # preventing the race is the whole point of this check.
    for s in _find_servers(verify_listening=False):
        if s.get("kind") == "proxy":
            continue
        live_key = _canonical_model_key(s.get("model", ""))
        if live_key and live_key == want_key:
            return {
                "port": s.get("port"),
                "pid": s.get("pid"),
                "backend": s.get("backend", "?"),
                "live_model": s.get("model", ""),
                "requested_alias": alias,
                "requested_model": model_repo,
            }
    return None


def _preflight_ghost_sweep() -> int:
    """Kill orphan mlx processes + remove stale pidfiles before a new
    serve. Runs detect_missing_shutdowns first so any silent crash since
    last time is sealed in the log before we decide what to clean up.
    Returns the number of ghosts acted on (0 = nothing to do)."""
    from mlxs import health as _h
    from mlxs.shutdown_log import detect_missing_shutdowns
    import signal as _signal
    import time as _time

    try:
        detect_missing_shutdowns()
    except Exception:
        pass
    ghosts = _h.scan_ghosts().get("items", [])
    actionable = [g for g in ghosts
                  if g.get("kind") in ("orphan_mlx_process", "unknown_port_owner",
                                        "stale_pidfile")]
    if not actionable:
        return 0

    print(_yellow(f"[mlx] preflight: found {len(actionable)} ghost(s) — clearing before start"))
    acted = 0
    for it in actionable:
        kind = it.get("kind")
        if kind == "stale_pidfile":
            path = Path(it.get("path") or "")
            try:
                path.unlink()
                print(_dim(f"       removed stale pidfile {path}"))
                acted += 1
                _h.append_health_event({
                    "action": "preflight_rm_pidfile",
                    "path": str(path),
                    "pid": it.get("pid"),
                })
            except OSError as e:
                print(_red(f"       rm failed: {e}"))
            continue
        pid = int(it.get("pid") or 0)
        if pid <= 0:
            continue
        try:
            os.kill(pid, _signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            continue
        deadline = _time.time() + 3.0
        alive = True
        while _time.time() < deadline:
            try:
                os.kill(pid, 0)
            except (ProcessLookupError, PermissionError):
                alive = False
                break
            _time.sleep(0.15)
        escalated = None
        if alive:
            try:
                os.kill(pid, _signal.SIGKILL)
                print(_red(f"       SIGKILL pid {pid}  ")
                      + _dim(f"(port {it.get('port') or '?'}, kind {kind})"))
                escalated = "SIGKILL"
            except (ProcessLookupError, PermissionError):
                pass
        else:
            print(_green(f"       stopped pid {pid}  ")
                  + _dim(f"(port {it.get('port') or '?'}, kind {kind})"))
        acted += 1
        _h.append_health_event({
            "action": "preflight_kill",
            "pid": pid,
            "port": it.get("port"),
            "kind": kind,
            "escalated": escalated,
        })
    return acted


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


def _cmd_tail(argv: list[str]) -> int:
    """`mlx tail [alias|port]` — stream live queries + responses from server(s)."""
    ap = argparse.ArgumentParser(
        prog="mlx tail",
        description="Stream chat-completion requests + responses from running mlxs servers",
    )
    ap.add_argument("target", nargs="?",
                    help="Server alias or port (default: all running)")
    ap.add_argument("-n", "--lines", type=int, default=50,
                    help="Initial backlog records to show (default 50)")
    ap.add_argument("-F", "--no-follow", action="store_true",
                    help="One-shot: print backlog and exit (no live tail)")
    ap.add_argument("--raw", action="store_true",
                    help="Print full JSONL records instead of pretty format")
    ap.add_argument("-w", "--width", type=int, default=200,
                    help="Per-field truncation width (default 200; use 0 for no limit)")
    args = ap.parse_args(argv)

    log_dir = Path.home() / ".mlx/logs"

    def _resolve_targets() -> list[tuple[str, int, Path]]:
        """Return list of (alias, port, path) for tail files we'll read."""
        servers = _find_servers()
        port_to_alias: dict[int, str] = {}
        for s in servers:
            try:
                port_to_alias[int(s["port"])] = _shortname_for(s.get("model", ""))
            except (TypeError, ValueError, KeyError):
                continue

        all_files = sorted(log_dir.glob("tail-*.jsonl")) if log_dir.exists() else []
        results: list[tuple[str, int, Path]] = []

        if args.target is None:
            for p in all_files:
                try:
                    port = int(p.stem.split("-", 1)[1])
                except (IndexError, ValueError):
                    continue
                alias = port_to_alias.get(port, f"port{port}")
                results.append((alias, port, p))
            return results

        # Target by port?
        if args.target.isdigit():
            port = int(args.target)
            p = log_dir / f"tail-{port}.jsonl"
            alias = port_to_alias.get(port, f"port{port}")
            results.append((alias, port, p))
            return results

        # Target by alias — match against running servers; fall back to filename match
        wanted = args.target.lower()
        for port, alias in port_to_alias.items():
            if alias.lower() == wanted:
                results.append((alias, port, log_dir / f"tail-{port}.jsonl"))
        if not results:
            for p in all_files:
                try:
                    port = int(p.stem.split("-", 1)[1])
                except (IndexError, ValueError):
                    continue
                if port_to_alias.get(port, "").lower() == wanted:
                    results.append((port_to_alias[port], port, p))
        return results

    targets = _resolve_targets()
    if not targets:
        print(_yellow("no tail logs found"))
        if log_dir.exists():
            print(_dim(f"  looked in: {log_dir}/tail-*.jsonl"))
        print(_dim("  servers must be (re)started since the tail tap was added;"))
        print(_dim("  disable per-server with MLX_TAIL=0 in the environment."))
        return 1

    def _trunc(s: str, w: int) -> str:
        if w <= 0 or len(s) <= w:
            return s
        return s[:w].rstrip() + _dim("…")

    def _last_user_msg(messages: list) -> str:
        for m in reversed(messages or []):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    return c
                if isinstance(c, list):
                    return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
        return ""

    def _render(rec: dict, alias: str, port: int) -> str:
        import datetime as _dt
        ts = _dt.datetime.fromtimestamp(rec.get("ts", 0)).strftime("%H:%M:%S")
        model = rec.get("model") or ""
        usage = rec.get("usage") or {}
        msgs = rec.get("messages") or []
        prompt_t = usage.get("prompt_tokens", "?")
        comp_t = usage.get("completion_tokens", "?")
        ms = rec.get("ms", 0)
        finish = rec.get("finish_reason", "")
        flags = []
        if rec.get("stream"):
            flags.append("stream")
        if rec.get("tools"):
            flags.append("tools")
        if finish and finish != "stop":
            flags.append(f"finish={finish}")
        flag_str = (_dim(" [" + ",".join(flags) + "]")) if flags else ""

        head = (f"{_dim(ts)}  {_cyan(f'{alias}:{port}')}  {_dim(model)}  "
                f"{_dim(f'{len(msgs)} msgs · {prompt_t} in / {comp_t} out · {ms}ms')}"
                + flag_str)

        user = _last_user_msg(msgs).strip().replace("\n", " ")
        resp = (rec.get("response") or "").strip().replace("\n", " ")
        w = args.width
        out = [head]
        if user:
            out.append(f"  {_yellow('USER:')} {_trunc(user, w)}")
        if resp:
            out.append(f"  {_green('ASST:')} {_trunc(resp, w)}")
        return "\n".join(out)

    def _print_record(line: str, alias: str, port: int) -> None:
        line = line.rstrip()
        if not line:
            return
        if args.raw:
            print(line)
            return
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            print(_red(f"  [{alias}:{port}] malformed line: {line[:80]}"))
            return
        print(_render(rec, alias, port))

    import json
    # Backlog: read last N records from each file
    print(_bold(_yellow("mlx tail")) + _dim(
        f"  ({len(targets)} server{'s' if len(targets) != 1 else ''}, "
        f"backlog={args.lines}, follow={'no' if args.no_follow else 'yes'})"
    ))
    print(_dim("─" * 72))

    file_state: list[dict] = []
    for alias, port, path in targets:
        if not path.exists():
            print(_dim(f"  [{alias}:{port}] no log yet at {path}"))
            file_state.append({"alias": alias, "port": port, "path": path, "pos": 0})
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as e:
            print(_red(f"  [{alias}:{port}] read failed: {e}"))
            file_state.append({"alias": alias, "port": port, "path": path, "pos": 0})
            continue
        for ln in lines[-args.lines:]:
            _print_record(ln, alias, port)
        file_state.append({"alias": alias, "port": port, "path": path,
                           "pos": path.stat().st_size})

    if args.no_follow:
        return 0

    print(_dim("─ following ─ (Ctrl-C to stop)"))
    import time as _time
    try:
        while True:
            saw_any = False
            for st in file_state:
                p: Path = st["path"]
                if not p.exists():
                    continue
                try:
                    size = p.stat().st_size
                except OSError:
                    continue
                if size <= st["pos"]:
                    if size < st["pos"]:
                        st["pos"] = 0  # truncated; reread from start
                    continue
                with p.open("r", encoding="utf-8", errors="replace") as f:
                    f.seek(st["pos"])
                    chunk = f.read()
                    st["pos"] = f.tell()
                for ln in chunk.splitlines():
                    _print_record(ln, st["alias"], st["port"])
                    saw_any = True
            if not saw_any:
                _time.sleep(0.5)
    except KeyboardInterrupt:
        print()
        return 0


def _server_serve_only() -> list[dict]:
    """Return only `serve`-kind entries from _find_servers()."""
    return [s for s in _find_servers() if s.get("kind", "serve") == "serve"]


def _server_resolve(name: str | None) -> tuple[dict | None, int]:
    """Resolve the target server. Returns (server_dict, exit_code).

    Behavior:
      - 0 servers          → (None, 1)  + error message
      - 1 server, no name  → (that server, 0)
      - N servers, no name → (None, 2)  + list + hint
      - name matches       → (server, 0)
      - name no match      → (None, 1)  + error
    """
    servers = _server_serve_only()
    if not servers:
        print(_red("No MLX servers running."), file=sys.stderr)
        return None, 1

    if name is None:
        if len(servers) == 1:
            return servers[0], 0
        print(_yellow(f"{len(servers)} servers running — specify alias or port:"))
        for s in servers:
            sn = _shortname_for(s["model"])
            print(f"  {_cyan(sn.ljust(14))} {_dim(':' + str(s['port']))}  {_dim('pid ' + str(s['pid']))}")
        return None, 2

    for s in servers:
        if str(s["port"]) == name or _shortname_for(s["model"]) == name:
            return s, 0
    print(_red(f"No running server matching {name!r}"), file=sys.stderr)
    print(_dim("List with: mlx servers"), file=sys.stderr)
    return None, 1


def _server_extract_serve_argv(args_str: str, fallback_alias: str, fallback_port: str) -> list[str]:
    """Pull the `serve <alias> [flags...]` portion out of a process cmdline string."""
    import shlex as _shlex
    try:
        toks = _shlex.split(args_str)
    except ValueError:
        toks = args_str.split()
    for i, t in enumerate(toks):
        if t == "serve":
            tail = toks[i + 1:]
            if tail:
                return tail
    return [fallback_alias, "--port", str(fallback_port)]


def _server_wait_dead(pid: int, port: str, timeout_s: float = 10.0) -> None:
    """SIGTERM, wait for process to exit; escalate to SIGKILL if needed; wait for port to free."""
    import time as _time, socket as _socket
    deadline = _time.time() + timeout_s
    while _time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        _time.sleep(0.2)
    else:
        print(_yellow(f"  pid {pid} did not exit in {timeout_s:.0f}s — SIGKILL"))
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        _time.sleep(0.5)

    deadline = _time.time() + 5
    while _time.time() < deadline:
        try:
            with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as sk:
                sk.settimeout(0.3)
                if sk.connect_ex(("127.0.0.1", int(port))) != 0:
                    return
        except (OSError, ValueError):
            return
        _time.sleep(0.3)


def _server_respawn(serve_argv: list[str], alias: str, port: str,
                    *, health_timeout_s: int = 120) -> int:
    """Spawn `mlx serve <serve_argv...>` and wait for /health on the given port."""
    import time as _time
    log_path = Path(os.path.expanduser(f"~/.mlx/logs/serve-{alias}.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mlx_bin = sys.argv[0] if sys.argv and "mlx" in sys.argv[0] else "mlx"
    print(_dim(f"  → mlx serve {' '.join(serve_argv)}"))
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [mlx_bin, "serve"] + serve_argv,
            stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    print(_dim(f"  → spawned pid {proc.pid}, logs: {log_path}"))

    deadline = _time.time() + health_timeout_s
    spinner = _Spinner(_dim(f"{alias} loading (up to {health_timeout_s}s)"))
    spinner.start()
    try:
        while _time.time() < deadline:
            if proc.poll() is not None:
                spinner.stop()
                print(_red(f"serve process exited early (code {proc.returncode})"), file=sys.stderr)
                try:
                    tail = log_path.read_text().splitlines()[-10:]
                    for ln in tail:
                        print(_dim(f"    {ln}"), file=sys.stderr)
                except OSError:
                    pass
                return 1
            h = _server_health("127.0.0.1", int(port))
            if h is not None:
                spinner.stop()
                elapsed = int(health_timeout_s - (deadline - _time.time()))
                print(_green(f"  ✓ ready on :{port}  ({elapsed}s)"))
                return 0
            _time.sleep(1)
    finally:
        spinner.stop()
    print(_red("  ✗ timeout waiting for server health"), file=sys.stderr)
    return 1


def _server_restart_one(target: dict) -> int:
    """Stop `target` and re-spawn with its original flags."""
    pid = target["pid"]
    port = target["port"]
    alias = _shortname_for(target["model"])
    serve_argv = _server_extract_serve_argv(target.get("args", ""), alias, port)

    print(_bold(_yellow("mlx server restart"))
          + _dim(f"  ({alias} on :{port}, pid {pid})"))
    from mlxs.shutdown_log import record_request as _shutdown_request
    try:
        port_i = int(port) if str(port).isdigit() else None
        _shutdown_request(port_i, pid, "mlx server restart", signal_name="SIGTERM")
    except (ValueError, TypeError):
        pass
    print(_dim(f"  → SIGTERM {pid}"))
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        print(_dim(f"  pid {pid} already gone"))
    except PermissionError:
        print(_red(f"  permission denied for pid {pid}"), file=sys.stderr)
        return 1
    _server_wait_dead(pid, port)
    return _server_respawn(serve_argv, alias, port)


def _cmd_heartbeat(argv: list[str]) -> int:
    """`mlx heartbeat {start|stop|status|tail}` — continuous pre-mortem log.

    Samples every running mlx server every 5 s (rss, /health latency,
    KV token count, system memory, iogpu cap) to
    `~/.mlx/logs/heartbeat.jsonl`, trimmed to ~1 hour rolling. When a
    silent death happens, the last ~minute of samples gets attached to
    the `disappeared` row so `mlx diagnose` can replay it.

    Doubles as the "constant log" for live-watching production — run
    `mlx heartbeat tail` in a terminal and never wonder again.
    """
    from mlxs import heartbeat as _hb

    # Internal dispatch: `_run` is how `start` invokes the daemon loop
    # in a child process. Not a user-facing subcommand, so it bypasses
    # argparse's `choices` guard.
    if argv and argv[0] == "_run":
        interval = 5.0
        if "--interval" in argv:
            try:
                interval = float(argv[argv.index("--interval") + 1])
            except (ValueError, IndexError):
                pass
        return _hb.run_daemon(interval_s=interval)

    ap = argparse.ArgumentParser(
        prog="mlx heartbeat",
        description="Continuous pre-mortem sampler + live log",
    )
    ap.add_argument("sub", nargs="?", default="status",
                    choices=["start", "stop", "status", "tail"])
    ap.add_argument("--interval", type=float, default=5.0,
                    help="seconds between samples (default 5.0)")
    ap.add_argument("-n", "--tail", type=int, default=50,
                    help="tail: lines to print before following (default 50)")
    ap.add_argument("-f", "--follow", action="store_true",
                    help="tail: stream new lines as they arrive")
    args = ap.parse_args(argv)

    if args.sub == "status":
        pid = _hb.running_pid()
        if pid:
            print(_green(f"✓ heartbeat running (pid {pid})"))
            print(_dim(f"  log: {_hb.HEARTBEAT_LOG}"))
            # Latest sample summary
            rec = _hb.read_recent(n=1)
            if rec:
                r = rec[0]
                import datetime as _dt
                when = _dt.datetime.fromtimestamp(r["ts"]).strftime("%H:%M:%S")
                srv_bits = []
                for s in r.get("servers", []) or []:
                    tag = "✓" if s.get("health_ok") else "✗"
                    srv_bits.append(f"{s.get('alias','?')}:{s.get('port')} {tag}")
                print(_dim(f"  last sample {when}  "
                           + (" | ".join(srv_bits) if srv_bits else "no servers")))
            return 0
        print(_dim("heartbeat not running"))
        print(_dim("  start with: mlx heartbeat start"))
        return 1

    if args.sub == "start":
        if _hb.running_pid():
            print(_yellow("heartbeat already running"))
            return 0
        mlx_bin = sys.argv[0] if sys.argv and "mlx" in sys.argv[0] else "mlx"
        log = Path.home() / ".mlx" / "logs" / "heartbeat-daemon.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as lf:
            proc = subprocess.Popen(
                [mlx_bin, "heartbeat", "_run", "--interval", str(args.interval)],
                stdout=lf, stderr=lf, stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        import time as _time
        _time.sleep(0.3)  # let pidfile land
        pid = _hb.running_pid()
        if pid:
            print(_green(f"✓ heartbeat started (pid {pid})"))
            print(_dim(f"  sampling every {args.interval}s → {_hb.HEARTBEAT_LOG}"))
            return 0
        print(_red(f"heartbeat failed to start — check {log}"), file=sys.stderr)
        return 1

    if args.sub == "stop":
        pid = _hb.running_pid()
        if not pid:
            print(_dim("heartbeat not running"))
            return 0
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError) as e:
            print(_red(f"stop failed: {e}"), file=sys.stderr)
            return 1
        print(_green(f"✓ SIGTERM → heartbeat pid {pid}"))
        return 0

    if args.sub == "tail":
        import time as _time
        log = _hb.HEARTBEAT_LOG
        if not log.exists():
            print(_dim(f"no heartbeat log yet ({log})"))
            print(_dim("  start with: mlx heartbeat start"))
            return 1
        # Initial tail
        try:
            lines = log.read_text(encoding="utf-8").splitlines()
        except OSError as e:
            print(_red(f"read failed: {e}"), file=sys.stderr)
            return 1
        import json as _json
        import datetime as _dt
        def _render(line: str) -> None:
            try:
                r = _json.loads(line)
            except _json.JSONDecodeError:
                return
            ts = r.get("ts", 0)
            when = _dt.datetime.fromtimestamp(ts).strftime("%H:%M:%S") if ts else "????????"
            free = r.get("free_gb", "?")
            wired = r.get("wired_gb", "?")
            press = r.get("pressure_pct")
            press_s = f"{press:.0f}%" if isinstance(press, (int, float)) else "?"
            cap = r.get("iogpu_limit_mb")
            cap_s = f"cap={cap}" if cap is not None else "cap=?"
            srv_bits = []
            for s in r.get("servers", []) or []:
                alias = s.get("alias", "?")
                port = s.get("port", "?")
                rss = s.get("rss_gb")
                hm = s.get("health_ms")
                ok = s.get("health_ok")
                mark = _green("✓") if ok else _red("✗")
                rss_s = f"{rss:.1f}G" if isinstance(rss, (int, float)) else "?"
                ms_s = f"{hm}ms" if isinstance(hm, int) else "—"
                srv_bits.append(f"{mark}{alias}:{port} {rss_s} {ms_s}")
            print(f"{_dim(when)}  {_cyan('free')}={free:>5}G  "
                  f"{_cyan('wired')}={wired:>5}G  press={press_s:>3}  "
                  f"{_dim(cap_s)}  "
                  + " | ".join(srv_bits))
        for ln in lines[-args.tail:]:
            _render(ln)
        if not args.follow:
            return 0
        # Follow
        try:
            with log.open("r", encoding="utf-8") as f:
                f.seek(0, 2)  # end
                while True:
                    pos = f.tell()
                    line = f.readline()
                    if not line:
                        _time.sleep(0.5)
                        f.seek(pos)
                        continue
                    _render(line.rstrip())
        except KeyboardInterrupt:
            print()
            return 0
        except OSError as e:
            print(_red(f"follow error: {e}"), file=sys.stderr)
            return 1

    return 0


def _cmd_postmortem(argv: list[str]) -> int:
    """`mlx postmortem [port]` — full post-mortem for the most recent death.

    Pulls the most recent `disappeared` or `crash` event (optionally
    filtered by port) and prints every scrap of evidence we have:
    diagnostic label, stderr tail, pid-filtered kernel log, system-wide
    kernel log, and the heartbeat pre-mortem. This is the "I refuse to
    see llama down without a full diagnosis" surface.
    """
    ap = argparse.ArgumentParser(
        prog="mlx postmortem",
        description="Full post-mortem dump for the most recent server death",
    )
    ap.add_argument("port", nargs="?", type=int, default=None,
                    help="filter to a specific port (default: most recent any port)")
    ap.add_argument("-n", "--index", type=int, default=0,
                    help="0 = most recent, 1 = next most recent, ...")
    args = ap.parse_args(argv)

    from mlxs.shutdown_log import recent as _recent
    import datetime as _dt
    events = _recent(limit=0)
    deaths = [e for e in events
              if e.get("event") in ("crash", "disappeared")
              and (args.port is None or e.get("port") == args.port)]
    if not deaths:
        print(_dim(f"no crash/disappeared events recorded"
                   + (f" for port {args.port}" if args.port else "")))
        return 1

    deaths.sort(key=lambda e: float(e.get("ts") or 0.0), reverse=True)
    if args.index >= len(deaths):
        print(_red(f"index {args.index} out of range — only {len(deaths)} deaths on file"),
              file=sys.stderr)
        return 1
    ev = deaths[args.index]

    ts = ev.get("ts", 0)
    when = _dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    port = ev.get("port", "?")
    alias = ev.get("alias") or "?"
    kind = ev.get("event", "?")

    print(_bold(f"mlx diagnose — {kind} #{args.index}"))
    print(f"  {_cyan(alias + ':' + str(port))}  {_dim(when)}")
    if ev.get("started_at"):
        ran_s = (ts - ev["started_at"]) if ts else None
        if ran_s:
            print(f"  ran for {_fmt_dur(ran_s)} before death")
    print()

    # Diagnosis
    diag = ev.get("diagnostic")
    print(_bold("diagnosis"))
    if diag:
        print(f"  {_red(diag)}")
    else:
        print(f"  {_dim('no specific diagnostic matched')}")
    if ev.get("exc_type"):
        print(f"  python: {_red(ev['exc_type'])}: {ev.get('exc_msg', '')[:200]}")

    # Evidence: stderr tail
    tail = ev.get("evidence_tail", "") or ""
    print()
    print(_bold("stderr tail") + _dim(f"  ({ev.get('log_path', '?')})"))
    if tail.strip():
        for ln in tail.splitlines()[-15:]:
            print(f"  {_dim('|')} {ln[:200]}")
    else:
        print(_dim("  (empty — process died without writing to stderr)"))

    # Kernel pid-filtered
    kev = ev.get("kernel_evidence") or {}
    print()
    print(_bold("kernel log (pid-filtered)"))
    if kev.get("summary"):
        print(f"  {_red(kev['summary'])}")
        for ln in (kev.get("raw_lines") or [])[:5]:
            print(f"  {_dim('|')} {ln[:200]}")
    else:
        print(_dim("  (no pid-attributed kernel event in the window)"))

    # System-wide (GPU/IOGPU/jetsam fallback)
    sev = ev.get("system_evidence") or {}
    print()
    print(_bold("system log (GPU/IOGPU/jetsam, system-wide)"))
    if sev.get("summary"):
        print(f"  {_red(sev['summary'])}"
              + _dim(f"  [sigs: {', '.join(sev.get('signatures', []))}]"))
        for ln in (sev.get("raw_lines") or [])[:5]:
            print(f"  {_dim('|')} {ln[:200]}")
    else:
        print(_dim("  (no Metal/GPU/pressure event in the 120s window)"))

    # Pre-mortem heartbeat
    pm = ev.get("premortem") or []
    print()
    print(_bold("pre-mortem heartbeat") + _dim(f"  (last {len(pm)} sample(s) before detection)"))
    if not pm:
        print(_dim("  (no heartbeat log for this window — run `mlx heartbeat start` next time)"))
    else:
        for r in pm:
            when_s = _dt.datetime.fromtimestamp(r.get("ts", 0)).strftime("%H:%M:%S")
            free = r.get("free_gb", "?")
            wired = r.get("wired_gb", "?")
            press = r.get("pressure_pct")
            press_s = f"{press:.0f}%" if isinstance(press, (int, float)) else "?"
            srv_bits = []
            for s in r.get("servers", []) or []:
                if args.port and s.get("port") != args.port:
                    continue
                alias_s = s.get("alias", "?")
                port_s = s.get("port", "?")
                rss = s.get("rss_gb")
                hm = s.get("health_ms")
                ok = s.get("health_ok")
                mark = _green("✓") if ok else _red("✗")
                rss_s = f"{rss:.1f}G" if isinstance(rss, (int, float)) else "?"
                ms_s = f"{hm}ms" if isinstance(hm, int) else "—"
                srv_bits.append(f"{mark}{alias_s}:{port_s} {rss_s} {ms_s}")
            print(f"  {_dim(when_s)}  free={free}G wired={wired}G press={press_s}  "
                  + " | ".join(srv_bits))

    return 0


def _find_server_by_alias(alias: str) -> dict | None:
    """Return the live serve-only server whose model shortname matches
    `alias`, or None. Returns the first match — duplicates should have
    been caught by `mlx memory heal` before they ever get here.
    """
    try:
        servers = _server_serve_only()
    except Exception:
        return None
    alias = alias.strip()
    for s in servers:
        if _shortname_for(s.get("model", "")) == alias:
            return s
        if str(s.get("port", "")) == alias:
            return s
    return None


def _cmd_start(argv: list[str]) -> int:
    """`mlx start <alias>` — idempotent ensure-up.

    Special targets routed to dedicated subsystems:
      * `mlx start body`       → animate the self-healing mesh (mend + sentinel)
      * `mlx start mend`       → mend cell only
      * `mlx start sentinel`   → sentinel only

    Otherwise the contract, written for callers that know nothing:
      * If a server matching <alias> is already healthy → exit 0, print
        where it is. No spawn, no reload, no duplicate.
      * If no such server is running → spawn it (same code path as
        `mlx serve`), wait for /health, exit 0 on success.
      * If a matching server exists but is NOT healthy → exit non-zero
        with a pointer to `mlx restart`. We refuse to clobber — an
        unhealthy-but-running process might be in the middle of loading
        weights, and starting a second one doubles the Metal pressure.

    Calling `mlx start llama` twice in a row produces the same end
    state as calling it once. That's the whole point — safe to put in
    agent prompts, CI, cron, anywhere.
    """
    # Body-model targets — route to the dedicated subsystem before
    # treating the first arg as a model alias.
    if argv and argv[0] in ("body", "mend", "sentinel"):
        from mlxs.body import main as _body_main
        target = argv[0]
        if target == "body":
            return _body_main(["start"] + argv[1:])
        # mend / sentinel — start just that one cell via body
        return _body_main(["start"] + (
            ["--no-sentinel"] if target == "mend" else []
        ) + argv[1:])

    ap = argparse.ArgumentParser(
        prog="mlx start",
        description="Idempotent: ensure a server for <alias> is up",
    )
    ap.add_argument("alias", help="Model alias (llama, qwen, ...) or existing port number")
    ap.add_argument("--port", type=str, default=None,
                    help="Preferred port — defaults to the model preset's port")
    ap.add_argument("--health-timeout", type=int, default=None,
                    help="Seconds to wait for /health before giving up. "
                         "Default scales with model size (3B→60s, 27B→324s, "
                         "70B→840s); override with MLX_HEALTH_TIMEOUT env var.")
    ap.add_argument("--quiet", "-q", action="store_true",
                    help="Suppress progress output; only print final status")
    args = ap.parse_args(argv)

    existing = _find_server_by_alias(args.alias)
    if existing is not None:
        port = existing.get("port")
        pid = existing.get("pid")
        alias = _shortname_for(existing.get("model", "")) or args.alias
        healthy = False
        try:
            healthy = _server_health("127.0.0.1", int(port)) is not None
        except (ValueError, TypeError):
            healthy = False
        if healthy:
            print(_green(f"✓ {alias} already up on :{port}")
                  + _dim(f"  (pid {pid})"))
            return 0
        # Running but not /health — refuse to double-start. This is the
        # dangerous case for agents: they retry `start`, a second process
        # spawns, Metal pressure doubles, everything dies. Fail loudly.
        print(_yellow(f"⚠ {alias} is running on :{port} (pid {pid}) but not answering /health"),
              file=sys.stderr)
        print(_dim("  it may still be loading weights (large models take 30–90s). Options:"),
              file=sys.stderr)
        print(_dim(f"    wait and re-run:    mlx start {alias}"), file=sys.stderr)
        print(_dim(f"    force restart:      mlx restart {alias}"), file=sys.stderr)
        print(_dim(f"    inspect:            mlx log {alias} -f"), file=sys.stderr)
        return 2

    # Not running anywhere → spawn a fresh one. `mlx serve` auto-picks
    # the port (default 8080, scans up 20), so we don't know the final
    # port until after the child binds. Strategy:
    #   - Spawn `mlx serve <alias> [--port N]` detached, log to file.
    #   - Poll _find_server_by_alias() every second until it surfaces
    #     AND /health returns 200, or we hit --health-timeout.
    # This removes the need to statically know a per-alias default port,
    # and matches how `mlx serve` itself picks ports in real use.
    import time as _time
    if not args.quiet:
        port_hint = f" → :{args.port}" if args.port else ""
        print(_bold(_yellow("mlx start"))
              + _dim(f"  ({args.alias}{port_hint})"))

    log_path = Path(os.path.expanduser(f"~/.mlx/logs/serve-{args.alias}.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mlx_bin = sys.argv[0] if sys.argv and "mlx" in sys.argv[0] else "mlx"
    cmd = [mlx_bin, "serve", args.alias]
    if args.port:
        cmd += ["--port", str(args.port)]
    if not args.quiet:
        print(_dim(f"  → {' '.join(cmd)}"))
    try:
        with open(log_path, "a") as log:
            proc = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
            )
    except OSError as e:
        print(_red(f"mlx start: spawn failed: {e}"), file=sys.stderr)
        return 1
    if not args.quiet:
        print(_dim(f"  → spawned pid {proc.pid}, logs: {log_path}"))

    if args.health_timeout is None:
        args.health_timeout = _scaled_health_timeout(args.alias)
        if not args.quiet:
            print(_dim(f"  health timeout = {args.health_timeout}s "
                        f"(scaled by model size; override with --health-timeout "
                        f"or MLX_HEALTH_TIMEOUT)"))
    deadline = _time.time() + args.health_timeout
    spinner = _Spinner(_dim(f"{args.alias} loading (up to {args.health_timeout}s)")) if not args.quiet else None
    if spinner:
        spinner.start()
    try:
        while _time.time() < deadline:
            if proc.poll() is not None:
                if spinner:
                    spinner.stop()
                print(_red(f"mlx start: serve process exited early (code {proc.returncode})"),
                      file=sys.stderr)
                try:
                    tail = log_path.read_text().splitlines()[-10:]
                    for ln in tail:
                        print(_dim(f"    {ln}"), file=sys.stderr)
                except OSError:
                    pass
                return 1
            found = _find_server_by_alias(args.alias)
            if found is not None:
                fport = found.get("port")
                try:
                    if _server_health("127.0.0.1", int(fport)) is not None:
                        if spinner:
                            spinner.stop()
                        elapsed = args.health_timeout - (deadline - _time.time())
                        print(_green(f"✓ {args.alias} up on :{fport}")
                              + _dim(f"  ({int(elapsed)}s, pid {found.get('pid')})"))
                        return 0
                except (ValueError, TypeError):
                    pass
            _time.sleep(1.0)
    finally:
        if spinner:
            spinner.stop()
    print(_red(f"mlx start: timeout after {args.health_timeout}s waiting for /health"),
          file=sys.stderr)
    print(_dim(f"  process may still be loading weights — check `mlx log {args.alias} -f`"),
          file=sys.stderr)
    return 1


def _cmd_restart(argv: list[str]) -> int:
    """`mlx restart <alias>` — idempotent end-state = running.

    Unlike `mlx start`, this command always ends with a *fresh* server
    for <alias>. Behavior:
      * If matching server exists → stop cleanly (SIGTERM + wait, with
        SIGKILL escalation if stuck), then spawn with the original flag
        set, then wait for /health.
      * If not running → same as `mlx start` (just spawn).
      * End state on success: exactly one healthy server for <alias>.

    Safe to call in a loop; never leaves zombies, never leaves
    duplicates. `mlx restart llama && mlx restart llama` does the right
    thing — the second call just restarts the one the first call
    created.
    """
    ap = argparse.ArgumentParser(
        prog="mlx restart",
        description="Idempotent: stop (if running) and start a server for <alias>",
    )
    ap.add_argument("alias", help="Model alias (llama, qwen, ...) or port number")
    ap.add_argument("--port", type=str, default=None,
                    help="Preferred port when starting fresh (ignored if server exists)")
    ap.add_argument("--health-timeout", type=int, default=180,
                    help="Seconds to wait for /health (default 180)")
    args = ap.parse_args(argv)

    existing = _find_server_by_alias(args.alias)
    if existing is None:
        # Nothing to restart — delegate to start. Idempotent by
        # definition: `restart` on a missing service = `start`.
        start_argv = [args.alias]
        if args.port:
            start_argv += ["--port", str(args.port)]
        start_argv += ["--health-timeout", str(args.health_timeout)]
        return _cmd_start(start_argv)

    # Have a target — full stop + respawn using the original argv so
    # the replacement matches the original flag set (port, socratic
    # mode, mtp settings, etc.).
    return _server_restart_one(existing)


def _cmd_server(argv: list[str]) -> int:
    # Subcommand dispatch first
    if argv and argv[0] in ("restart", "heal"):
        sub = argv[0]
        ap = argparse.ArgumentParser(prog=f"mlx server {sub}",
                                     description=f"{sub.capitalize()} an MLX serve process")
        ap.add_argument("name", nargs="?",
                        help="Server alias or port (default: the only one running)")
        sub_args = ap.parse_args(argv[1:])
        target, rc = _server_resolve(sub_args.name)
        if target is None:
            return rc
        if sub == "restart":
            return _server_restart_one(target)
        # heal: re-test health, restart only if down
        port = target["port"]
        alias = _shortname_for(target["model"])
        try:
            h = _server_health("127.0.0.1", int(port))
        except (ValueError, TypeError):
            h = None
        if h is not None:
            print(_green(f"✓ {alias}:{port} is healthy — nothing to heal"))
            return 0
        print(_yellow(f"⚠ {alias}:{port} reports down — restarting"))
        return _server_restart_one(target)

    ap = argparse.ArgumentParser(prog="mlx server",
                                 description="Show detail for one server (or restart/heal it)")
    ap.add_argument("name", nargs="?",
                    help="Server alias or port (default: the only one running)")
    args = ap.parse_args(argv)

    target, rc = _server_resolve(args.name)
    if target is None:
        return rc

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
        # Estimate load time: NVMe → unified memory ~5 GB/s effective throughput.
        try:
            _sz_gb = Path(in_path).stat().st_size / 1e9
            _load_est_s = max(_sz_gb / 5.0, 0.3)
            _tok_hint = (f"  {_saved_tokens_n:,} tok" if isinstance(_saved_tokens_n, int) else "")
            _cache_label = _dim(f"loading KV cache  {_sz_gb:.2f} GB{_tok_hint}")
        except OSError:
            _load_est_s = 2.0
            _cache_label = _dim("loading KV cache")
        try:
            with _ProgressBar(_cache_label, total_s=_load_est_s):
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
    sig_name = "SIGKILL" if args.force else "SIGTERM"
    # Name the initiator so `mlx shutdowns` / the menubar can show "why".
    if args.all:
        reason = "mlx stop --all"
    elif args.port:
        reason = f"mlx stop --port {args.port}"
    elif args.pid:
        reason = f"mlx stop {args.pid}"
    else:
        reason = "mlx stop"
    from mlxs.shutdown_log import record_request as _shutdown_request
    for s in targets:
        try:
            port_i = int(s["port"]) if str(s["port"]).isdigit() else None
            _shutdown_request(port_i, s["pid"], reason, signal_name=sig_name)
        except (ValueError, TypeError):
            port_i = None
        pid = s["pid"]
        port_s = str(s["port"])
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            print(f"PID {pid} already gone")
            continue
        except PermissionError:
            print(f"PID {pid}: permission denied", file=sys.stderr)
            continue

        # Wait for the process to actually die; escalate to SIGKILL if it
        # doesn't exit in time (Metal GPU ops ignore SIGTERM while running).
        import time as _t
        deadline = _t.time() + 5.0
        alive = True
        while _t.time() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                alive = False
                break
            _t.sleep(0.2)
        if alive:
            print(_yellow(f"  PID {pid} still alive after SIGTERM — escalating to SIGKILL"))
            try:
                os.kill(pid, signal.SIGKILL)
                _t.sleep(0.5)
            except ProcessLookupError:
                pass

        # Confirm port is free before returning.
        port_free = False
        deadline2 = _t.time() + 3.0
        while _t.time() < deadline2:
            if not _port_listening(port_s):
                port_free = True
                break
            _t.sleep(0.2)
        if port_free:
            print(f"Stopped PID {pid} (port {port_s})")
        else:
            print(_yellow(f"Stopped PID {pid} (port {port_s} still bound — may need a moment)"))
    return 0


def _cmd_shutdowns(argv: list[str]) -> int:
    """`mlx shutdowns` — show why recent servers died.

    The log is appended to by the server (signal / atexit / crash) and by
    the CLI (`mlx stop`, `mlx server restart`). Correlated by port.
    """
    ap = argparse.ArgumentParser(
        prog="mlx shutdowns",
        description="Show recent server shutdown events with their reasons",
    )
    ap.add_argument("target", nargs="?",
                    help="Filter by server alias or port (default: all)")
    ap.add_argument("-n", "--limit", type=int, default=20,
                    help="Number of events to show (default 20)")
    ap.add_argument("--all", action="store_true",
                    help="Show every event type (including 'started' markers)")
    ap.add_argument("--raw", action="store_true",
                    help="Emit raw JSONL records")
    args = ap.parse_args(argv)

    from mlxs.shutdown_log import LOG_PATH, recent

    if not LOG_PATH.exists():
        print(_dim("No shutdown log yet."))
        print(_dim(f"  file will appear at: {LOG_PATH}"))
        print(_dim("  populated once a server starts (and is armed with hooks)"))
        return 0

    # Port filter: numeric → port; otherwise alias → resolve via latest 'started'.
    port_filter: int | None = None
    if args.target:
        if args.target.isdigit():
            port_filter = int(args.target)
        else:
            wanted = args.target.lower()
            # Walk all 'started' events; last one for matching alias wins.
            for ev in recent(limit=0):
                if ev.get("event") != "started":
                    continue
                alias = (ev.get("alias") or "").lower()
                model = (ev.get("model") or "").lower()
                if alias == wanted or wanted in model:
                    try:
                        port_filter = int(ev.get("port"))
                    except (TypeError, ValueError):
                        pass
            if port_filter is None:
                # Fall back: does the target happen to be a shortname of a logged model?
                for ev in recent(limit=0):
                    model = ev.get("model") or ""
                    if _shortname_for(model).lower() == wanted:
                        try:
                            port_filter = int(ev.get("port"))
                        except (TypeError, ValueError):
                            pass
            if port_filter is None:
                print(_red(f"no shutdowns logged for {args.target!r}"), file=sys.stderr)
                return 1

    events = recent(port=port_filter, limit=0)
    if not args.all:
        events = [e for e in events if e.get("event") != "started"]
    events = events[-args.limit:]

    if args.raw:
        for ev in events:
            print(json.dumps(ev, ensure_ascii=False, default=str))
        return 0

    if not events:
        print(_dim("No shutdown events recorded."))
        return 0

    import datetime as _dt

    # Build port→alias from the most-recent 'started' per port so each row
    # can show a friendly name even after the server is long gone.
    alias_by_port: dict[int, str] = {}
    model_by_port: dict[int, str] = {}
    for ev in recent(limit=0):
        if ev.get("event") != "started":
            continue
        try:
            p = int(ev.get("port"))
        except (TypeError, ValueError):
            continue
        alias_by_port[p] = ev.get("alias") or _shortname_for(ev.get("model") or "")
        model_by_port[p] = ev.get("model") or ""

    def _fmt_ts(ts: float) -> str:
        try:
            return _dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError, OSError):
            return str(ts)

    def _fmt_uptime(sec) -> str:
        try:
            sec = float(sec)
        except (TypeError, ValueError):
            return ""
        if sec < 60:
            return f"{sec:.1f}s"
        if sec < 3600:
            return f"{sec / 60:.1f}m"
        return f"{sec / 3600:.1f}h"

    for ev in events:
        ts = _fmt_ts(ev.get("ts", 0))
        port = ev.get("port")
        alias = alias_by_port.get(int(port), "?") if isinstance(port, int) else "?"
        kind = ev.get("event", "?")
        detail_parts: list[str] = []
        if kind == "requested":
            detail_parts.append(ev.get("reason") or "")
            if ev.get("signal"):
                detail_parts.append(_dim(f"→ {ev['signal']}"))
        elif kind == "signal":
            detail_parts.append(_red(ev.get("signal") or "?"))
            if ev.get("uptime_s") is not None:
                detail_parts.append(_dim(f"up {_fmt_uptime(ev.get('uptime_s'))}"))
        elif kind == "exited":
            via = ev.get("via") or "normal"
            detail_parts.append(_green("exited") if via == "normal" else _yellow(f"exited via {via}"))
            if ev.get("uptime_s") is not None:
                detail_parts.append(_dim(f"up {_fmt_uptime(ev.get('uptime_s'))}"))
        elif kind == "crash":
            detail_parts.append(_red(f"{ev.get('exc_type', 'Exception')}: {ev.get('exc_msg', '')[:120]}"))
            if ev.get("uptime_s") is not None:
                detail_parts.append(_dim(f"up {_fmt_uptime(ev.get('uptime_s'))}"))
        elif kind == "started":
            detail_parts.append(_green("started"))
            if ev.get("model"):
                detail_parts.append(_dim(ev["model"]))
        elif kind == "disappeared":
            diag = ev.get("diagnostic")
            if diag:
                detail_parts.append(_red(f"no terminal event · {diag}"))
            else:
                detail_parts.append(_red("no terminal event — process gone"))
            if ev.get("age_s") is not None:
                detail_parts.append(_dim(f"ran {_fmt_uptime(ev.get('age_s'))}"))
        else:
            detail_parts.append(str(kind))

        kind_color = {
            "started":     _green,
            "requested":   _yellow,
            "signal":      _red,
            "crash":       _red,
            "disappeared": _red,
            "exited":      _dim,
        }.get(kind, _dim)
        print(f"{_dim(ts)}  {_cyan(f'{alias}:{port}')}  "
              f"{kind_color(kind.ljust(9))}  " + "  ".join(p for p in detail_parts if p))
    return 0


def _fmt_dur(sec) -> str:
    try:
        sec = float(sec)
    except (TypeError, ValueError):
        return "?"
    if sec < 60:
        return f"{sec:.0f}s"
    if sec < 3600:
        return f"{sec / 60:.0f}m"
    if sec < 86400:
        return f"{sec / 3600:.1f}h"
    return f"{sec / 86400:.1f}d"


def _severity_color(sev: str):
    return {"ok": _green, "warn": _yellow, "crit": _red}.get(sev, _dim)


def _cmd_watchdog(argv: list[str]) -> int:
    """`mlx watchdog` — self-healing daemon that restarts crashed servers.

    Subcommands: start | stop | status | tail | now
    """
    ap = argparse.ArgumentParser(
        prog="mlx watchdog",
        description="Self-healing daemon — restart crashed mlx serve processes",
    )
    ap.add_argument("command", nargs="?", default="status",
                    choices=["start", "stop", "status", "tail", "now", "fg"])
    ap.add_argument("--interval", type=float, default=5.0,
                    help="poll interval in seconds (default 5)")
    ap.add_argument("--no-restart", action="store_true",
                    help="observe-only: detect disappearances, don't relaunch")
    ap.add_argument("-n", "--lines", type=int, default=20,
                    help="watchdog tail/status: rows to show (default 20)")
    ap.add_argument("--follow", "-f", action="store_true",
                    help="tail: follow new rows as they arrive")
    args = ap.parse_args(argv)

    from mlxs import watchdog as _wd

    if args.command == "start":
        return _watchdog_start(args, _wd)
    if args.command == "stop":
        return _watchdog_stop(_wd)
    if args.command == "status":
        return _watchdog_status(_wd, args.lines)
    if args.command == "tail":
        return _watchdog_tail(_wd, args.lines, args.follow)
    if args.command == "now":
        return _watchdog_now(_wd, restart=not args.no_restart)
    if args.command == "fg":
        # Foreground — used by `start` as the child, also usable
        # directly for debugging.
        return _wd.run_daemon(
            interval_s=args.interval,
            restart_enabled=not args.no_restart,
        )
    return 2


def _watchdog_start(args, _wd) -> int:
    if _wd.running_pid():
        print(_yellow(f"[watchdog] already running (pid {_wd.running_pid()})"))
        return 0
    log_dir = Path.home() / ".mlx" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / "watchdog-stdout.log"
    env = {**os.environ, "MLX_WATCHDOG_FG": "1"}
    cmd = [sys.executable, "-m", "mlxs", "watchdog", "fg",
           "--interval", str(args.interval)]
    if args.no_restart:
        cmd.append("--no-restart")
    try:
        with stdout_path.open("a") as lf:
            proc = subprocess.Popen(
                cmd,
                stdout=lf, stderr=lf,
                stdin=subprocess.DEVNULL,
                start_new_session=True, env=env,
            )
    except OSError as e:
        print(_red(f"[watchdog] spawn failed: {e}"), file=sys.stderr)
        return 1
    # Wait briefly for pidfile to appear.
    import time as _t
    for _ in range(20):
        _t.sleep(0.1)
        if _wd.running_pid():
            break
    pid = _wd.running_pid()
    if pid:
        print(_green(f"[watchdog] started (pid {pid})"))
        print(_dim(f"  log:    {_wd.WATCHDOG_LOG}"))
        print(_dim(f"  stdout: {stdout_path}"))
        print(_dim(f"  stop:   mlx watchdog stop"))
        return 0
    print(_red("[watchdog] started but pidfile never appeared"), file=sys.stderr)
    print(_dim(f"  check {stdout_path}"), file=sys.stderr)
    return 1


def _watchdog_stop(_wd) -> int:
    pid = _wd.running_pid()
    if not pid:
        print(_dim("[watchdog] not running"))
        return 0
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        print(_dim("[watchdog] process already gone"))
        return 0
    import time as _t
    for _ in range(40):
        _t.sleep(0.1)
        if not _wd.running_pid():
            break
    if _wd.running_pid():
        print(_yellow(f"[watchdog] pid {pid} did not exit in 4s — sending SIGKILL"))
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    print(_green(f"[watchdog] stopped (pid {pid})"))
    return 0


def _watchdog_status(_wd, lines: int) -> int:
    pid = _wd.running_pid()
    if pid:
        print(_green(f"[watchdog] running") + _dim(f"  pid {pid}"))
    else:
        print(_dim("[watchdog] not running") + _dim("  (mlx watchdog start)"))
    print(_dim(f"  log: {_wd.WATCHDOG_LOG}"))
    events = _wd.recent_events(n=lines)
    if not events:
        print(_dim("  no activity recorded"))
        return 0
    print()
    print(_bold("recent events:"))
    _render_watchdog_events(events)
    return 0


def _render_watchdog_events(events: list[dict]) -> None:
    import datetime as _dt
    color = {
        "START":      _green,
        "STOP":       _dim,
        "RESTART":    _green,
        "OBSERVE":    _yellow,
        "SKIP":       _dim,
        "QUARANTINE": _red,
        "ERROR":      _red,
    }
    for ev in events:
        ts = _dt.datetime.fromtimestamp(ev.get("ts", 0)).strftime("%H:%M:%S")
        action = ev.get("action", "?")
        c = color.get(action, _dim)
        alias = ev.get("alias", "")
        profile = ev.get("profile", "")
        tail_bits: list[str] = []
        if alias:
            tail_bits.append(alias + (f":{profile}" if profile else ""))
        if ev.get("reason"):
            tail_bits.append(_dim(ev["reason"]))
        if ev.get("kernel_summary"):
            tail_bits.append(_red(ev["kernel_summary"]))
        if ev.get("detail") and action in ("RESTART", "ERROR"):
            tail_bits.append(_dim(str(ev["detail"])[:80]))
        print(f"  {_dim(ts)}  {c(action.ljust(10))}  " + "  ".join(tail_bits))


def _watchdog_tail(_wd, lines: int, follow: bool) -> int:
    events = _wd.recent_events(n=lines)
    _render_watchdog_events(events)
    if not follow:
        return 0
    # Naive follow: remember offset, poll file for new rows.
    path = _wd.WATCHDOG_LOG
    try:
        offset = path.stat().st_size
    except OSError:
        offset = 0
    import time as _t, json as _json
    try:
        while True:
            _t.sleep(0.5)
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size <= offset:
                continue
            with path.open("r") as f:
                f.seek(offset)
                chunk = f.read()
                offset = f.tell()
            new_events = []
            for ln in chunk.splitlines():
                try:
                    new_events.append(_json.loads(ln))
                except _json.JSONDecodeError:
                    continue
            if new_events:
                _render_watchdog_events(new_events)
    except KeyboardInterrupt:
        return 0


def _watchdog_now(_wd, restart: bool) -> int:
    """One-shot: poll, act on any new disappearances, exit."""
    budget = _wd.RestartBudget()
    # Don't seed seen — the user explicitly asked for action on all
    # current disappearances. But in practice detect_missing_shutdowns
    # only writes new ones, so `now` is also idempotent.
    seen: set = set()
    # Seed with anything older than 1h so we act only on fresh failures.
    import time as _t
    cutoff = _t.time() - 3600
    from mlxs.shutdown_log import recent as _recent
    for ev in _recent(limit=0):
        if ev.get("event") != "disappeared":
            continue
        if float(ev.get("ts") or 0.0) < cutoff:
            try:
                key = (int(ev.get("port")), int(ev.get("pid") or 0),
                       float(ev.get("started_at") or 0.0))
                seen.add(key)
            except (TypeError, ValueError):
                continue
    actions = _wd.poll_once(budget, seen, restart_enabled=restart)
    if not actions:
        print(_dim("[watchdog] nothing to act on"))
        return 0
    for a in actions:
        print(f"  {a.get('action', '?')}  alias={a.get('alias', '')}  {a.get('detail', '')}")
    return 0


def _cmd_health(argv: list[str]) -> int:
    """`mlx health` — unified ghost / memory-pressure / crash surface.

    `detect_missing_shutdowns` runs as a side effect on every invocation
    so any server whose pid vanished without a terminal event is
    retroactively logged as `disappeared` before the report is rendered.
    """
    ap = argparse.ArgumentParser(
        prog="mlx health",
        description="Unified health: ghosts, memory pressure, silent crashes",
    )
    ap.add_argument("command", nargs="?", default="show",
                    choices=["show", "watch", "fix", "log", "clear"],
                    help="show (default) | watch | fix | log | clear")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="full detail including log tails")
    ap.add_argument("--json", action="store_true",
                    help="machine-readable JSON for menubar / scripting")
    ap.add_argument("--window", type=int, default=3600,
                    help="crash window in seconds (default 3600)")
    ap.add_argument("--interval", type=float, default=5.0,
                    help="watch refresh interval in seconds (default 5.0)")
    ap.add_argument("--yes", "-y", action="store_true",
                    help="fix: don't prompt before killing ghost pids")
    args = ap.parse_args(argv)

    import json as _json
    from mlxs import health as _h

    if args.command == "log":
        return _cmd_health_log(args)
    if args.command == "watch":
        return _cmd_health_watch(args)
    if args.command == "fix":
        return _cmd_health_fix(args)
    if args.command == "clear":
        ts = _h.mark_cleared()
        import datetime as _dt
        when = _dt.datetime.fromtimestamp(ts).strftime("%H:%M:%S")
        print(_green(f"cleared all crash alerts with ts <= {when}"))
        print(_dim(f"  {_h.CLEARED_UNTIL}"))
        print(_dim("  new crashes after this moment will still show up"))
        return 0

    # Default: show
    report = _h.health_report(crash_window_s=args.window)
    if args.json:
        print(_json.dumps(report, default=str))
        return 0
    return _render_health(report, verbose=args.verbose)


def _render_health(report: dict, verbose: bool = False) -> int:
    sev = report.get("severity", "ok")
    sev_c = _severity_color(sev)
    banner = report.get("banner", "ok")
    print(f"{_bold(sev_c(sev.upper().ljust(4)))}  {banner}")

    # pressure
    p = report.get("pressure", {})
    ptotal = p.get("total_gb", 0) or 0
    pfree = p.get("free_gb", 0) or 0
    pwired = p.get("wired_gb", 0) or 0
    pcompressed = p.get("compressed_gb", 0) or 0
    pswap = p.get("swap_used_gb", 0) or 0
    ppct = p.get("pressure_pct")
    pc = _severity_color(p.get("severity", "ok"))
    pct_s = f"{ppct:.0f}%" if isinstance(ppct, (int, float)) else "?"
    print()
    print(_bold("memory") + _dim(f"  (total {ptotal:.0f} GB)"))
    print(f"  free      {pc(f'{pfree:.1f} GB')}")
    print(f"  wired     {pwired:.1f} GB  " + _dim(f"({(p.get('wired_frac') or 0)*100:.0f}% of total)"))
    print(f"  compressed {pcompressed:.1f} GB")
    # File cache is mmap'd disk content (safetensors, dylibs) — reclaimable
    # without swap. Anonymous is heap/stack/Metal — NOT reclaimable. The
    # split matters because a high "wired + active" number can look scary
    # when most of it is actually file cache that will evaporate on demand.
    pfile = p.get("file_cache_gb", 0) or 0
    panon = p.get("anon_gb", 0) or 0
    if pfile or panon:
        print(f"  file cache {pfile:.1f} GB  " + _dim("(reclaimable — `mlx memory fs-cache drop` to wipe)"))
        print(f"  anonymous {panon:.1f} GB  " + _dim("(heap / Metal — not reclaimable)"))
    print(f"  swap      {pswap:.1f} GB" + (_dim(f" of {p.get('swap_total_gb', 0):.1f} GB") if p.get("swap_total_gb") else ""))
    print(f"  pressure  {pct_s}")
    if p.get("per_server"):
        print(f"  per-server RSS:")
        for s in p["per_server"]:
            print(f"    {_cyan(str(s.get('alias','?')).ljust(16))} port {s.get('port','?')}  {s.get('rss_gb', 0):.1f} GB  pid {s.get('pid')}")
    for alert in p.get("alerts") or []:
        print(f"  {_yellow('!')} {alert}")

    # ghosts
    g = report.get("ghosts", {})
    print()
    print(_bold("ghosts") + _dim(f"  ({g.get('count', 0)} found)"))
    if not g.get("items"):
        print(f"  {_green('none')}")
    else:
        for it in g["items"]:
            gc = _severity_color(it.get("severity", "warn"))
            kind = it.get("kind", "?")
            tag = gc(kind)
            line = f"  {tag}  "
            if it.get("port"):
                line += f"port {it['port']}  "
            if it.get("pid"):
                line += f"pid {it['pid']}  "
            if it.get("alias"):
                line += f"alias {it['alias']}  "
            if it.get("hint"):
                line += _dim(it["hint"])
            print(line)
            if verbose and it.get("args"):
                print(_dim(f"      args: {it['args']}"))
            if verbose and it.get("evidence"):
                ev = it["evidence"]
                if ev.get("diagnostic"):
                    print(_dim(f"      diag: {ev['diagnostic']}"))
                if ev.get("log_path"):
                    print(_dim(f"      log:  {ev['log_path']}"))

    # backends (expected-fleet vs reality)
    b = report.get("backends", {})
    print()
    print(_bold("backends") + _dim(f"  ({b.get('count', 0)} down)"))
    if not b.get("items"):
        print(f"  {_green('expected fleet all up')}")
    else:
        for it in b["items"]:
            bc = _severity_color(it.get("severity", "crit"))
            alias = it.get("alias") or "?"
            port = it.get("port", "?")
            profile = it.get("profile") or "?"
            age = _fmt_dur(it.get("last_started_age_s", 0))
            line = (f"  {bc('down')}  {_cyan(alias + ':' + str(port))}  "
                    f"profile {_bold(profile)}  "
                    + _dim(f"last up {age} ago"))
            print(line)

    # watchdog state
    w = report.get("watchdog", {})
    print()
    wrunning = w.get("running")
    wpid = w.get("pid")
    if wrunning:
        print(_bold("watchdog") + f"  {_green('running')}  " + _dim(f"(pid {wpid})"))
    else:
        if w.get("items"):
            wc = _severity_color(w["items"][0].get("severity", "warn"))
            tag = wc("not running")
        else:
            tag = _dim("not running")
        print(_bold("watchdog") + f"  {tag}")
        for it in w.get("items", []) or []:
            if it.get("hint"):
                print(f"  {_dim(it['hint'])}")

    # crashes
    c = report.get("crashes", {})
    print()
    print(_bold("recent crashes") + _dim(f"  (window {_fmt_dur(c.get('window_s', 3600))}, {c.get('count', 0)} events)"))
    if not c.get("items"):
        print(f"  {_green('none')}")
    else:
        for it in c["items"]:
            ic = _severity_color(it.get("severity", "warn"))
            kind = it.get("kind", "?")
            when = _fmt_dur(it.get("age_s", 0)) + " ago"
            alias = it.get("alias") or "?"
            line = f"  {ic(kind.ljust(12))} {_cyan(alias + ':' + str(it.get('port','?')))}  "
            line += _dim(when)
            if it.get("diagnostic"):
                line += "  " + _red(it["diagnostic"])
            elif it.get("exc_type"):
                line += "  " + _red(f"{it['exc_type']}: {(it.get('exc_msg') or '')[:80]}")
            elif it.get("signal"):
                line += "  " + _red(str(it["signal"]))
            if it.get("ran_for_s"):
                line += _dim(f"  ran {_fmt_dur(it['ran_for_s'])}")
            elif it.get("uptime_s"):
                line += _dim(f"  up {_fmt_dur(it['uptime_s'])}")
            print(line)
            if verbose:
                ev = it.get("evidence") or {}
                tail = ev.get("log_tail") or it.get("evidence_tail") or ""
                if tail:
                    print(_dim(f"      log: {ev.get('log_path','')}"))
                    for ln in tail.splitlines()[-8:]:
                        print(_dim(f"      | {ln[:160]}"))

    # platform tuning (sysctl / Metal cap)
    pl = report.get("platform", {})
    if pl.get("items"):
        print()
        print(_bold("platform"))
        for it in pl["items"]:
            plc = _severity_color(it.get("severity", "warn"))
            print(f"  {plc(it.get('kind', '?'))}  {_dim(it.get('hint', ''))}")

    # next steps — the whole point of poor-health being actionable.
    actions = report.get("actions", []) or []
    if actions:
        print()
        _render_next_steps(actions)

    return 0 if sev == "ok" else 1


def _render_next_steps(actions: list[dict]) -> None:
    """Numbered remediation list rendered at the end of `mlx health`.

    Actions are already ordered (backends first, platform/pressure last).
    Each row prints the one-line explanation + the exact copy-paste
    command. Auto-safe items are marked so the user knows `mlx heal` will
    handle them; sudo-required items show a padlock.
    """
    print(_bold("next steps"))
    any_auto = False
    for i, a in enumerate(actions, start=1):
        sev_c = _severity_color(a.get("severity", "warn"))
        marks: list[str] = []
        if a.get("auto_safe"):
            marks.append(_green("auto"))
            any_auto = True
        if a.get("needs_sudo"):
            marks.append(_yellow("sudo"))
        mark_s = (" [" + ", ".join(marks) + "]") if marks else ""
        print(f"  {sev_c(f'({i})')} {a.get('title', '?')}{_dim(mark_s)}")
        print(f"      {_cyan(a.get('command', ''))}")
    if any_auto:
        print()
        print(_dim("  run every auto-safe step: ") + _bold("mlx heal"))
        print(_dim("  include sudo/interactive steps: ") + _bold("mlx heal --all"))


def _cmd_health_log(args) -> int:
    """`mlx health log` — tail ~/.mlx/logs/health.jsonl."""
    import json as _json
    from mlxs.health import HEALTH_LOG
    if not HEALTH_LOG.exists():
        print(_dim(f"no health actions logged yet ({HEALTH_LOG})"))
        return 0
    try:
        with HEALTH_LOG.open("r") as f:
            lines = f.readlines()
    except OSError as e:
        print(_red(f"cannot read {HEALTH_LOG}: {e}"), file=sys.stderr)
        return 1
    for line in lines[-50:]:
        try:
            rec = _json.loads(line)
        except _json.JSONDecodeError:
            continue
        import datetime as _dt
        ts = _dt.datetime.fromtimestamp(rec.get("ts", 0)).strftime("%Y-%m-%d %H:%M:%S")
        print(f"{_dim(ts)}  {rec.get('action', '?')}  " + _json.dumps(
            {k: v for k, v in rec.items() if k not in ("ts", "action")},
            default=str,
        ))
    return 0


def _cmd_health_watch(args) -> int:
    """`mlx health watch` — periodic refresh with full-screen redraw."""
    import time as _time
    from mlxs import health as _h
    try:
        while True:
            sys.stdout.write("\x1b[2J\x1b[H")
            sys.stdout.flush()
            import datetime as _dt
            print(_dim(f"mlx health watch — {_dt.datetime.now().strftime('%H:%M:%S')} (Ctrl-C to quit)"))
            print()
            report = _h.health_report(crash_window_s=args.window)
            _render_health(report, verbose=args.verbose)
            _time.sleep(args.interval)
    except KeyboardInterrupt:
        print()
        return 0


def _cmd_health_fix(args) -> int:
    """`mlx health fix` — reconcile: kill tracked ghosts, clear stale pidfiles.

    Never touches processes we don't have strong evidence of ownership on.
    Every action is appended to ~/.mlx/logs/health.jsonl with a reason.
    """
    from mlxs import health as _h
    report = _h.health_report()
    ghosts = report.get("ghosts", {}).get("items", [])
    if not ghosts:
        print(_green("nothing to fix"))
        return 0

    # Partition into actionable sets.
    stale_pidfiles = [it for it in ghosts if it.get("kind") == "stale_pidfile"]
    orphan_procs = [it for it in ghosts if it.get("kind") in ("orphan_mlx_process", "unknown_port_owner")]
    missing = [it for it in ghosts if it.get("kind") == "missing_after_start"]

    actions: list[tuple[str, dict]] = []
    for it in stale_pidfiles:
        actions.append(("remove_stale_pidfile", it))
    for it in orphan_procs:
        actions.append(("kill_orphan", it))
    # `missing_after_start` where pid is gone → nothing to kill, but we
    # ensure a synthetic `disappeared` row is logged. `health_report()`
    # already called detect_missing_shutdowns, so this is a no-op action
    # we just display for visibility.
    for it in missing:
        actions.append(("noted_missing", it))

    print(_bold(f"mlx health fix — {len(actions)} action(s) proposed:"))
    for name, it in actions:
        summary = " ".join(
            f"{k}={v}" for k, v in it.items() if k in ("pid", "port", "alias", "path")
        )
        print(f"  {_yellow(name.ljust(22))} {summary}")
    if not args.yes:
        print()
        ans = input(_bold("proceed? [y/N] ")).strip().lower()
        if ans not in ("y", "yes"):
            print(_dim("aborted"))
            return 0

    import signal as _signal
    changed = 0
    for name, it in actions:
        if name == "remove_stale_pidfile":
            path = Path(it.get("path") or "")
            try:
                path.unlink()
                print(_green(f"  removed {path}"))
                _h.append_health_event({
                    "action": "remove_stale_pidfile",
                    "path": str(path),
                    "pid": it.get("pid"),
                })
                changed += 1
            except OSError as e:
                print(_red(f"  failed: {e}"))
        elif name == "kill_orphan":
            pid = it.get("pid")
            if not pid:
                continue
            try:
                os.kill(pid, _signal.SIGTERM)
                print(_green(f"  SIGTERM → pid {pid}"))
                _h.append_health_event({
                    "action": "kill_orphan",
                    "pid": pid,
                    "port": it.get("port"),
                    "signal": "SIGTERM",
                    "args": it.get("args"),
                })
                changed += 1
            except (ProcessLookupError, PermissionError) as e:
                print(_yellow(f"  pid {pid}: {e}"))
        elif name == "noted_missing":
            _h.append_health_event({
                "action": "noted_missing",
                "pid": it.get("pid"),
                "port": it.get("port"),
                "alias": it.get("alias"),
            })
            print(_dim(f"  noted {it.get('alias') or '?'}:{it.get('port')} pid {it.get('pid')} (no process to kill)"))
            changed += 1
    print()
    print(_green(f"done — {changed} action(s) logged to {_h.HEALTH_LOG}"))
    return 0


def _cmd_heal(argv: list[str]) -> int:
    """`mlx heal` — run the suggested remediation actions.

    Default: every action marked `auto_safe` (restart down backends,
    start watchdog, clean stale pidfiles). Non-interactive — safe to
    keybind or cron.

    `--all`: also prompt for the unsafe actions (kill orphan processes,
    raise Metal wired cap via sudo). Each gets its own y/N.

    `--dry`: print the plan and exit.

    This is the *upward* counterpart to `mlx memory purge` / `mlx memory
    heal`, which free memory by taking things out of service. `mlx heal`
    brings the production fleet back up; it never evicts caches on
    running servers or kills healthy processes.
    """
    ap = argparse.ArgumentParser(
        prog="mlx heal",
        description="Run suggested remediation actions from `mlx health`",
    )
    ap.add_argument("--all", action="store_true",
                    help="also run non-auto-safe actions (sudo, kill orphans) with prompts")
    ap.add_argument("--dry", action="store_true", help="show the plan, don't act")
    ap.add_argument("--yes", "-y", action="store_true",
                    help="--all: skip per-action confirmation prompts")
    args = ap.parse_args(argv)

    from mlxs import health as _h
    import subprocess as _sp

    report = _h.health_report()
    actions = list(report.get("actions", []) or [])
    if not actions:
        print(_green("nothing to heal") + _dim("  (report is clean)"))
        return 0

    # Partition into runnable plan.
    if args.all:
        plan = actions
    else:
        plan = [a for a in actions if a.get("auto_safe")]
        skipped = [a for a in actions if not a.get("auto_safe")]
        if skipped:
            print(_dim(f"  ({len(skipped)} action(s) skipped — require --all)"))

    if not plan:
        print(_green("nothing auto-safe to heal")
              + _dim("  (run `mlx heal --all` to include sudo/interactive steps)"))
        return 0

    print(_bold(f"mlx heal — plan ({len(plan)} action(s)):"))
    for i, a in enumerate(plan, start=1):
        sev_c = _severity_color(a.get("severity", "warn"))
        marks = []
        if a.get("auto_safe"):
            marks.append(_green("auto"))
        if a.get("needs_sudo"):
            marks.append(_yellow("sudo"))
        mark_s = (" [" + ", ".join(marks) + "]") if marks else ""
        print(f"  {sev_c(f'({i})')} {a.get('title', '?')}{_dim(mark_s)}")
        print(f"      {_cyan(a.get('command', ''))}")

    if args.dry:
        return 0

    print()
    ok_count = 0
    fail_count = 0
    for a in plan:
        cmd = a.get("command", "")
        kind = a.get("kind", "?")
        # Auto-safe actions run without prompting. Unsafe ones get a
        # per-action confirmation unless --yes was passed.
        if not a.get("auto_safe") and not args.yes:
            ans = input(
                _bold(f"[{kind}] run `{cmd}` ? [y/N] ")
            ).strip().lower()
            if ans not in ("y", "yes"):
                print(_dim("  skipped"))
                continue
        # Execute. We shell-out rather than import-and-call because the
        # heal plan is already the shell form the user sees in the
        # next-steps block — no divergence between "what health said" and
        # "what heal did".
        print(f"  {_cyan('→')} {cmd}")
        try:
            # Backend restarts must detach — don't block `mlx heal` for the
            # ~60 s server prewarm. Redirect to the serve log so the
            # output still lands where `mlx log <alias>` can find it.
            if kind == "restart_backend":
                alias = (a.get("context") or {}).get("alias") or "server"
                log_path = Path.home() / ".mlx" / "logs" / f"serve-{alias}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a") as lf:
                    _sp.Popen(
                        cmd.split(), stdout=lf, stderr=lf,
                        stdin=_sp.DEVNULL, start_new_session=True,
                    )
                print(f"    {_green('spawned')} (tail with `mlx log {alias} -f`)")
                ok_count += 1
                _h.append_health_event({
                    "action": "heal_restart_backend",
                    "alias": alias,
                    "command": cmd,
                })
            elif kind == "start_watchdog":
                # Same: detached so heal returns promptly.
                _sp.Popen(cmd.split(), stdin=_sp.DEVNULL, start_new_session=True)
                print(f"    {_green('spawned')}")
                ok_count += 1
                _h.append_health_event({"action": "heal_start_watchdog"})
            else:
                # Foreground — let the user see any errors.
                rc = _sp.call(cmd.split())
                if rc == 0:
                    ok_count += 1
                    _h.append_health_event({
                        "action": f"heal_{kind}", "command": cmd, "rc": rc,
                    })
                else:
                    fail_count += 1
                    print(f"    {_red(f'exit {rc}')}")
        except OSError as e:
            fail_count += 1
            print(f"    {_red(f'spawn failed: {e}')}")

    print()
    if fail_count:
        print(_yellow(f"heal: {ok_count} ok, {fail_count} failed"))
        return 1
    print(_green(f"heal: {ok_count} action(s) applied"))
    print(_dim(f"  log: {_h.HEALTH_LOG}"))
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


def _proc_state(pid: int) -> tuple[str, float] | None:
    """Return (stat, age_seconds) for a pid, or None if absent.

    `stat` is the BSD ps STAT field: R/S/I (running/sleep/idle),
    T or Ts (stopped — what jetsam SIGSTOP looks like), Z (zombie).
    """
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
    # etime: [DD-]HH:MM:SS or MM:SS
    age_s = 0.0
    try:
        if "-" in etime:
            days, rest = etime.split("-", 1)
            h, m, s = rest.split(":")
            age_s = int(days) * 86400 + int(h) * 3600 + int(m) * 60 + int(s)
        else:
            chunks = etime.split(":")
            if len(chunks) == 3:
                h, m, s = chunks
                age_s = int(h) * 3600 + int(m) * 60 + int(s)
            elif len(chunks) == 2:
                m, s = chunks
                age_s = int(m) * 60 + int(s)
    except (ValueError, IndexError):
        pass
    return (stat, age_s)


def _is_loading_alive(pid: int, *, max_age_s: float = 900.0) -> bool:
    """True if pid is alive, not stopped (no T in stat), not zombie, and
    young enough to plausibly still be loading weights. The double-spawn
    guard uses this to decide "wait" vs "kill and respawn"."""
    info = _proc_state(pid)
    if info is None:
        return False
    stat, age_s = info
    if "T" in stat or stat.startswith("Z"):
        return False
    return age_s < max_age_s


def _readiness_checks(host: str, port: int, *, timeout_s: float = 15.0) -> dict[str, bool]:
    """Three independent liveness checks. Used by _truly_ready (consensus)
    and by `mlx surface` (split-brain detection — when checks disagree)."""
    out: dict[str, bool] = {"health": False, "process": False, "smoke": False}

    # 1. /health endpoint
    try:
        out["health"] = _server_health(host, port) is not None
    except Exception:  # noqa: BLE001
        out["health"] = False

    # 2. is there an actual mlx serve process bound to this port?
    try:
        for s in _find_servers():
            if str(s.get("port", "")) == str(port):
                out["process"] = True
                break
    except Exception:  # noqa: BLE001
        out["process"] = False

    # 3. smoke probe — actual chat completion returns content tokens
    import json as _json
    from urllib import request as _req
    body = _json.dumps({
        "model": "default",
        "messages": [{"role": "user", "content": "ok"}],
        "max_tokens": 2,
        "temperature": 0.0,
    }).encode()
    try:
        r = _req.Request(f"http://{host}:{port}/v1/chat/completions",
                          data=body, method="POST",
                          headers={"Content-Type": "application/json"})
        with _req.urlopen(r, timeout=timeout_s) as resp:
            payload = resp.read().decode("utf-8", errors="replace")
        obj = _json.loads(payload)
        out["smoke"] = bool(obj.get("choices", [{}])[0]
                              .get("message", {}).get("content"))
    except Exception:  # noqa: BLE001
        out["smoke"] = False

    return out


def _truly_ready(host: str, port: int, *, timeout_s: float = 15.0,
                 require_quorum: int = 2) -> bool:
    """Quorum-based readiness — at least `require_quorum` of {health,
    process, smoke} must pass. Default 2-of-3 lets a server be "ready"
    even if one signal is briefly disagreeing (e.g. ps cache lag), but
    catches the case where /health=200 but inference is wedged.

    Single source of truth for "alive enough to use." Used by
    _resolve_server, _try_recover_server, and _autostart_server.
    """
    checks = _readiness_checks(host, port, timeout_s=timeout_s)
    return sum(checks.values()) >= require_quorum


def _scaled_health_timeout(alias_or_repo: str | None, *,
                             floor_s: int = 60,
                             gb_to_seconds: float = 12.0) -> int:
    """Health timeout that scales with model size.

    Cold-loading 4-bit weights from disk on Apple Silicon runs roughly
    1 GB / second on a warm cache, much slower from cold. Pessimistic
    factor of 12 s/GB gives 70B → ~840s, 27B → ~324s, 3B → 60s (floor),
    1B → 60s (floor). Override with MLX_HEALTH_TIMEOUT env var.
    """
    try:
        env_override = int(os.environ.get("MLX_HEALTH_TIMEOUT", ""))
        if env_override > 0:
            return env_override
    except (ValueError, TypeError):
        pass

    repo = alias_or_repo
    if repo:
        try:
            from mlxs.models_registry import by_alias as _by_alias
            preset = _by_alias(repo)
            if preset is not None:
                repo = preset.repo
        except Exception:
            pass
    est_gb = _parse_model_memory_gb(repo) if repo else None
    if est_gb is None:
        return floor_s * 2  # 120s — safe default for unknown sizes
    return max(floor_s, int(est_gb * gb_to_seconds))


def _autostart_server(alias: str, timeout_s: int | None = None) -> bool:
    """Spawn `mlx serve <alias>` as a detached background process and wait for health."""
    from mlxs.models_registry import by_alias
    if by_alias(alias) is None:
        print(_red(f"{alias!r} is not a known preset alias"), file=sys.stderr)
        return False
    if timeout_s is None:
        timeout_s = _scaled_health_timeout(alias)
        print(_dim(f"  health timeout = {timeout_s}s "
                    f"(scaled by model size; override with MLX_HEALTH_TIMEOUT)"),
              file=sys.stderr)

    # Guard #2: if a healthy mid-load process exists, don't spawn a
    # second one. Wait for the in-flight load instead. This is the
    # canonical double-spawn prevention — the user's pid 29158 +
    # pid 71349 jetsam cascade started exactly here.
    existing = _find_server_by_alias(alias)
    if existing is not None:
        try:
            existing_pid = int(existing.get("pid", 0))
            existing_port = existing.get("port", "?")
        except (TypeError, ValueError):
            existing_pid = 0
            existing_port = "?"

        if existing_pid and _is_loading_alive(existing_pid):
            print(_yellow(f"[mlx] {alias} (pid {existing_pid} on :{existing_port}) "
                          "is already loading — refusing to double-spawn"),
                  file=sys.stderr)
            print(_dim(f"       wait for it, or `mlx stop {existing_pid}` "
                        "first if you really mean to start fresh."),
                  file=sys.stderr)
            return False

        # Process exists but not progressing (Ts, dying, or stuck).
        # Recovery already tried; force-kill so the fresh spawn can
        # claim the port.
        if existing_pid:
            print(_yellow(f"[mlx] {alias} (pid {existing_pid} on :{existing_port}) "
                          "didn't recover — killing it before fresh spawn"),
                  file=sys.stderr)
            try:
                import signal as _signal
                os.kill(existing_pid, _signal.SIGKILL)
                import time as _t0
                _t0.sleep(1.0)
            except (OSError, ProcessLookupError) as e:
                print(_dim(f"  (kill returned: {e})"), file=sys.stderr)

    # Memory-aware refusal at autospawn — same plain-English check as
    # `mlx serve`. Chat-triggered autospawn must not blow past a
    # repeating jetsam history just because the user typed at a prompt.
    # Override: MLX_FORCE_LARGE=1 (mirrors the _cmd_serve gate).
    if not bool(os.environ.get("MLX_FORCE_LARGE")):
        _model_repo = None
        try:
            _preset = by_alias(alias)
            if _preset is not None:
                _model_repo = _preset.repo
        except Exception:  # noqa: BLE001
            _model_repo = None
        history = _jetsam_history_guard(_model_repo, alias) if _model_repo else None
        if history is not None:
            print(history["message"], file=sys.stderr)
            return False

    log_path = Path(os.path.expanduser(f"~/.mlx/logs/serve-{alias}.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Message is contextual: "no server running" only when we actually
    # checked _find_server_by_alias just above and found nothing.
    if _find_server_by_alias(alias) is None:
        print(_yellow(f"[mlx] no server running — starting {alias} in background"))
    else:
        print(_yellow(f"[mlx] starting fresh {alias} in background "
                      "(after recovering from a stuck instance)"))
    print(_dim(f"       logs: {log_path}"))

    mlx_bin = sys.argv[0] if sys.argv and "mlx" in sys.argv[0] else "mlx"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [mlx_bin, "serve", alias],
            stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    # Phase markers — five visible steps, ordered.
    # Each step has a label and the log marker that proves it's started.
    _STEPS = [
        ("disk",     "disk read",          ("downloading", "Downloading", "Fetching")),
        ("mem",      "memory load",        ("loading ", "Loading model",
                                             "Loading text target", "Loading assistant")),
        ("dequant",  "4-bit dequant",      ("dequant", "quantize", "Quantized")),
        ("graph",    "MLX graph compile",  ("patch_model applied", "mx.compile",
                                             "compiled (V5", "fused kernels")),
        ("warmup",   "warmup forward",     ("MTP warmup done", "warmup done",
                                             "Starting httpd", "Listening on", "Ready:")),
    ]

    def _current_step_index() -> int:
        """Return the highest step index whose marker has appeared."""
        try:
            text = log_path.read_text()
        except OSError:
            return 0
        idx = 0
        for i, (_id, _label, markers) in enumerate(_STEPS):
            if any(m in text for m in markers):
                idx = i
        return idx

    def _step_bar(current_idx: int, elapsed_s: float) -> str:
        """Render the 5-step progress bar with the current phase highlighted."""
        bits: list[str] = []
        for i, (sid, label, _m) in enumerate(_STEPS):
            if i < current_idx:
                bits.append(_green(f"✓ {sid}"))
            elif i == current_idx:
                bits.append(_yellow(f"▸ {sid}"))
            else:
                bits.append(_dim(f"· {sid}"))
        return f"{alias} [{elapsed_s:5.1f}s]  " + "  ".join(bits)

    import time as _time
    started_at = _time.time()
    deadline = started_at + timeout_s
    spinner = _Spinner(_dim(f"{alias} starting"))
    spinner.start()
    last_idx = -1

    try:
        while _time.time() < deadline:
            elapsed = _time.time() - started_at
            if proc.poll() is not None:
                # Code 0 = background wrapper exited cleanly after handing off
                # to the actual server child. Give the child a moment then check.
                if proc.returncode == 0:
                    _time.sleep(1.0)
                    t = _resolve_server(alias)
                    if t is not None and _truly_ready(*t):
                        spinner.stop()
                        print(_green(f"[mlx] {alias} ready on port {t[1]}  "
                                      f"(loaded in {elapsed:.1f}s)"))
                        return True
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
            if t is not None and _truly_ready(t):
                spinner.stop()
                print(_green(f"[mlx] {alias} ready on port {t[1]}  "
                              f"(loaded in {elapsed:.1f}s)"))
                return True
            # Update spinner label with the 5-step progress bar
            idx = _current_step_index()
            if idx != last_idx:
                spinner.set_label(_step_bar(idx, elapsed))
                last_idx = idx
            else:
                # refresh elapsed every tick so the user sees motion
                spinner.set_label(_step_bar(idx, elapsed))
            _time.sleep(0.5)
    finally:
        spinner.stop()

    print(_red(f"timeout waiting for {alias} to come up"), file=sys.stderr)
    return False


def _try_recover_server(srv: dict, alias: str,
                          *, sigcont_wait_s: float = 8.0,
                          restart_wait_s: float = 90.0) -> tuple[str, int] | None:
    """Revive an unhealthy server before falling back to autostart.

    Two-phase recovery:
      1. SIGCONT — if macOS jetsam SIGSTOP'd it (Ts state in ps), this
         alone is often enough to bring /health back.
      2. Restart — if SIGCONT doesn't restore /health within
         `sigcont_wait_s`, kill the process and let watchdog/start spawn
         a fresh one.

    Returns (host, port) on recovery, None on give-up.
    """
    import os
    import signal
    import time as _t

    try:
        pid = int(srv.get("pid", 0))
        port = int(srv.get("port", 0))
    except (TypeError, ValueError):
        return None
    if not pid or not port:
        return None

    # Guard #1: don't kill a process that's legitimately mid-load. A
    # 70B 4-bit cold-load can take 5-10 minutes — interrupting it and
    # spawning a second one is exactly the double-spawn pattern that
    # caused tonight's jetsam cascade. If the process is alive, not
    # SIGSTOP'd, and recently spawned, just wait for it.
    if _is_loading_alive(pid):
        print(_dim(f"[chat] {alias} (pid {pid}) appears to be mid-load — "
                    "waiting for /health rather than restarting…"),
              file=sys.stderr)
        loading_deadline = _t.time() + restart_wait_s + 600  # generous
        while _t.time() < loading_deadline:
            if _truly_ready("127.0.0.1", port):
                print(_green(f"[chat] {alias} finished loading."),
                      file=sys.stderr)
                return ("127.0.0.1", port)
            # If the process slips into Ts or dies during the wait,
            # break out so we can SIGKILL it below.
            if not _is_loading_alive(pid):
                print(_yellow(f"[chat] {alias} stopped progressing during "
                              "load — falling through to recovery"),
                      file=sys.stderr)
                break
            _t.sleep(2.0)
        else:
            # Hit the patience ceiling. Treat as wedged.
            print(_yellow(f"[chat] {alias} load exceeded patience window — "
                          "recovering"), file=sys.stderr)

    print(_yellow(f"[chat] {alias} on :{port} (pid {pid}) is not responding — "
                  "trying SIGCONT first…"), file=sys.stderr)
    try:
        os.kill(pid, signal.SIGCONT)
    except (OSError, ProcessLookupError):
        pass

    deadline = _t.time() + sigcont_wait_s
    while _t.time() < deadline:
        if _truly_ready("127.0.0.1", port):
            print(_green(f"[chat] {alias} recovered (SIGCONT)."), file=sys.stderr)
            return ("127.0.0.1", port)
        _t.sleep(0.5)

    # Still unresponsive after SIGCONT — the process is wedged hard.
    # SIGTERM via _cmd_restart doesn't work on a SIGSTOP'd process: the
    # signal queues, jetsam keeps it suspended, and recovery deadlocks.
    # SIGKILL is unblockable; the kernel reaps even from Ts state.
    print(_yellow(f"[chat] {alias} still wedged — SIGKILL pid {pid}, "
                  "letting autostart spawn fresh"), file=sys.stderr)
    try:
        os.kill(pid, signal.SIGKILL)
    except (OSError, ProcessLookupError) as e:
        print(_dim(f"  (SIGKILL returned: {e})"), file=sys.stderr)

    # Wait for the OS to actually reap so the port + memory free.
    reap_deadline = _t.time() + 5.0
    while _t.time() < reap_deadline:
        try:
            os.kill(pid, 0)  # raises if dead
            _t.sleep(0.25)
        except (OSError, ProcessLookupError):
            break  # reaped

    # Don't try to restart from here — return None so the caller
    # (_cmd_chat) falls through to _autostart_server, which knows how
    # to spawn fresh and apply the scaled health timeout + phase bar.
    return None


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
        # Strict readiness — /health alone can return 200 mid-warmup.
        # The smoke probe sends an actual chat completion and waits for
        # content tokens. Bypass with MLX_RESOLVE_SOFT=1 if the smoke
        # probe is itself causing problems (e.g. no chat endpoint).
        if os.environ.get("MLX_RESOLVE_SOFT") == "1":
            if _server_health(host, port) is None:
                return None
        else:
            if not _truly_ready(host, port):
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


# ─────────────────────────── Execute system ────────────────────────────────────
# Post-response tool menu: pick an English-named command, fill in args, pipe
# output back to the model (or add commentary first).

_EXECUTE_TOOLS = [
    ("",       "(continue — no tool)"),
    ("list",   "list    ls        directory listing"),
    ("read",   "read    cat       file contents"),
    ("find",   "find              find files by name"),
    ("search", "search  grep      search text in files"),
    ("shell",  "shell             any shell command"),
    ("mlx",    "mlx               mlx subcommand"),
]

# Cooperative grammar: shell-ish words the model is likely to use when
# suggesting a command via backticks. Not a whitelist for execution — just a
# heuristic for what's a plausible invocation vs. prose.
_SHELL_HEAD_WORDS = frozenset({
    "mlx", "ls", "cat", "cd", "grep", "find", "rg", "git", "curl", "wget",
    "head", "tail", "awk", "sed", "echo", "tree", "wc", "sort", "uniq",
    "ps", "kill", "lsof", "du", "df", "brew", "pip", "pip3", "python",
    "python3", "npm", "node", "make", "cargo", "rustc", "go", "docker",
    "kubectl", "jq", "yq", "diff", "file", "which", "type", "open",
    "osascript", "defaults", "date", "uname", "whoami", "env", "export",
    "chmod", "chown", "mkdir", "rmdir", "rm", "mv", "cp", "ln",
})


def _looks_like_shell_cmd(s: str) -> bool:
    """True if `s` looks like a shell invocation rather than prose or a symbol."""
    s = s.strip()
    if not s or "\n" in s or "`" in s:
        return False
    head = s.split(None, 1)[0]
    if head in _SHELL_HEAD_WORDS:
        return True
    if head.startswith(("./", "/", "~/")):
        return True
    return False


def _extract_model_suggestions(text: str) -> list[str]:
    """Pull shell-looking commands the model mentioned in its last turn.

    Parsed in order of appearance, deduped. Looks at:
      - inline `backticked` tokens
      - fenced ```bash / ```sh / ``` blocks (first non-comment line each)
      - lines starting with `$ ` or `> ` (shell-transcript style)

    Cooperative convention: if the model puts commands in backticks, the human
    gets them as one-key options in the execute menu. No JSON, no tool schema.
    """
    import re as _re
    if not text:
        return []
    cmds: list[str] = []
    seen: set[str] = set()

    def _push(c: str) -> None:
        c = c.strip().rstrip(";")
        if _looks_like_shell_cmd(c) and c not in seen:
            seen.add(c)
            cmds.append(c)

    # Fenced code blocks first — model used a block → it meant the command
    for block in _re.findall(r"```(?:bash|sh|shell|zsh)?\s*\n(.*?)```", text, _re.DOTALL):
        for line in block.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(("$ ", "> ")):
                line = line[2:].strip()
            _push(line)
            break  # first real command per block

    # Inline backticks
    for m in _re.findall(r"`([^`\n]+)`", text):
        _push(m)

    # Transcript-style lines
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith(("$ ", "> ")):
            _push(s[2:].strip())

    return cmds[:5]


def _extract_model_blocks(text: str) -> list[dict]:
    """Pull multi-line fenced code blocks the model wrote in its last turn.

    Each block becomes a dict {lang: 'python'|'bash', content: str, lines: int}.
    Single-line bash blocks are skipped — they're already covered as inline
    suggestions by _extract_model_suggestions.

    The cooperative grammar generalized: model writes ```python or ```bash
    with multiple lines → human gets it as a one-key block pick → run → output
    flows back as a transcript. Intent → executable → result, no tool schema.
    """
    import re as _re
    if not text:
        return []
    out: list[dict] = []
    seen: set[str] = set()
    for lang_tag, body in _re.findall(r"```([a-zA-Z0-9_+-]+)?\s*\n(.*?)```", text, _re.DOTALL):
        body = body.strip("\n")
        if not body:
            continue
        lang = (lang_tag or "").lower().strip()
        if lang in ("py", "python3", "ipython"):
            lang = "python"
        elif lang in ("sh", "shell", "zsh"):
            lang = "bash"
        elif not lang:
            first = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
            if first.startswith(("import ", "from ", "def ", "class ", "print(", "if __name__")):
                lang = "python"
            else:
                lang = "bash"
        if lang not in ("python", "bash"):
            continue
        if lang == "bash" and "\n" not in body.strip():
            continue  # single-line; already handled
        key = f"{lang}::{body}"
        if key in seen:
            continue
        seen.add(key)
        out.append({"lang": lang, "content": body, "lines": len(body.splitlines())})
    return out[:3]


def _load_user_shortcuts() -> list[tuple[str, str]]:
    """Read ~/.mlx/execute.md for `alias: command` lines. Returns ordered list."""
    p = Path(os.path.expanduser("~/.mlx/execute.md"))
    if not p.exists():
        return []
    out: list[tuple[str, str]] = []
    try:
        for raw in p.read_text().splitlines():
            raw = raw.strip()
            if not raw or raw.startswith("#") or ":" not in raw:
                continue
            alias, _, cmd = raw.partition(":")
            alias = alias.strip()
            cmd = cmd.strip()
            if alias and cmd and " " not in alias:
                out.append((alias, cmd))
    except OSError:
        pass
    return out[:9]


def _execute_pick(last_response: str = "", last_cmd: str = "") -> tuple[str, str]:
    """Inline cooperative menu — streamlined for A.

    Returns (kind, value):
       ("skip", "")       — continue without running
       ("tool", key)      — caller prompts for args, runs via _execute_run
       ("cmd",  full_cmd) — caller runs full_cmd directly

    Streamlined 2026-04-24:
      • When the model proposed something, only those picks are printed —
        default tools and shortcuts are still keyboard-reachable but hidden.
      • When the model proposed nothing AND there's no last-cmd / shortcut,
        the menu does not print at all (returns skip silently).
      • Type any shell-shaped string at the prompt to run it directly.
      • Type `?` at the prompt to expand the full menu (defaults, shortcuts, …).
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return ("skip", "")

    suggestions = _extract_model_suggestions(last_response)
    blocks      = _extract_model_blocks(last_response)
    shortcuts   = _load_user_shortcuts()
    has_signal  = bool(suggestions or blocks)
    has_more    = bool(last_cmd or shortcuts)

    # Build the index map (always — keys remain reachable even when hidden).
    index_map: dict[str, tuple[str, str]] = {}
    for i, cmd in enumerate(suggestions, 1):
        index_map[f"s{i}"] = ("cmd", cmd)
        # Numeric overload: when there are model suggestions, plain digits
        # prefer them over default tools. `1` → `s1`, `2` → `s2`, etc.
        index_map.setdefault(str(i), ("cmd", cmd))
    for i, blk in enumerate(blocks, 1):
        index_map[f"b{i}"] = (f"block-{blk['lang']}", blk["content"])
    if last_cmd:
        index_map["."] = ("cmd", last_cmd)
    for alias, cmd in shortcuts:
        index_map.setdefault(alias, ("cmd", cmd))
    # Default tools — still reachable by name and (when no suggestions) by digit.
    for i, (tool_key, _) in enumerate(_EXECUTE_TOOLS):
        if i == 0:
            continue
        index_map[tool_key] = ("tool", tool_key)
        if not suggestions:
            index_map[str(i)] = ("tool", tool_key)
    for alias, target in (("ls", "list"), ("cat", "read"), ("grep", "search"), ("sh", "shell")):
        index_map[alias] = ("tool", target)

    def _fmt_cmd(c: str, w: int = 60) -> str:
        return c if len(c) <= w else c[: w - 1] + "…"

    def _print_full_menu() -> None:
        if last_cmd:
            print(f"  {_dim('↺ last')}          {_cyan('.'):>6}  {_dim(_fmt_cmd(last_cmd))}")
        if shortcuts:
            print(f"  {_dim('⧉ shortcuts')}")
            for alias, cmd in shortcuts:
                print(f"      {_cyan(alias):<6}  {_dim(_fmt_cmd(cmd))}")
        tool_line_parts: list[str] = [f"{_dim('0')} skip"]
        for i, (tool_key, _) in enumerate(_EXECUTE_TOOLS):
            if i == 0:
                continue
            tool_line_parts.append(f"{_cyan(str(i))} {tool_key}")
        print(f"  {_dim('⚙ tools')}         " + "  ".join(tool_line_parts))

    # Silent path: nothing to suggest, no last command, no shortcuts.
    # Don't print menu chrome; just return skip.
    if not has_signal and not has_more:
        return ("skip", "")

    # Compact path: model has clear suggestions. Print only those + a hint.
    if has_signal:
        for i, cmd in enumerate(suggestions, 1):
            print(f"  {_cyan(f's{i}')}  {_fmt_cmd(cmd)}")
        for i, blk in enumerate(blocks, 1):
            blk_lang = blk["lang"]
            blk_lines = blk["lines"]
            first = next((ln for ln in blk["content"].splitlines() if ln.strip()), "")
            print(f"  {_cyan(f'b{i}')}  [{blk_lang}] {_fmt_cmd(first, 50)}  {_dim(f'({blk_lines} lines)')}")
        prompt_hint = _dim("  (key · Enter to skip · ? for more · or type a command)")
    else:
        # Only last-cmd / shortcuts are signal — show the full menu.
        _print_full_menu()
        prompt_hint = _dim("  (key · Enter to skip · or type a command)")

    print(prompt_hint)
    try:
        raw = input("  > ").strip()
    except (EOFError, KeyboardInterrupt):
        return ("skip", "")

    if raw.lower() in ("", "0", "q", "esc", "skip"):
        return ("skip", "")
    if raw == "?":
        # Expand the full menu and re-prompt.
        _print_full_menu()
        try:
            raw = input("  > ").strip()
        except (EOFError, KeyboardInterrupt):
            return ("skip", "")
        if raw.lower() in ("", "0", "q", "esc", "skip"):
            return ("skip", "")
    if raw in index_map:
        return index_map[raw]
    if raw.lower() in index_map:
        return index_map[raw.lower()]
    if _looks_like_shell_cmd(raw):
        return ("cmd", raw)
    return ("skip", "")


def _execute_prompt_args(tool: str) -> str | None:
    """Prompt for tool arguments after selection. Returns args string or None to cancel."""
    _HINTS: dict[str, tuple[str, str]] = {
        "list":   ("list [path]",           "."),
        "read":   ("read [file]",            ""),
        "find":   ("find [path name-expr]",  ". -name '*.py'"),
        "search": ("search [pattern path]",  "-r 'pattern' ."),
        "shell":  ("shell [command]",        ""),
        "mlx":    ("mlx [subcommand]",       "models"),
    }
    label, hint = _HINTS.get(tool, (f"{tool} [args]", ""))
    print(f"  {_cyan(label)}" + (_dim(f"  e.g. {hint}") if hint else ""))
    try:
        raw = input("  args: ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    return raw


def _run_shell(cmd: str) -> str:
    """Run a raw shell command with capture + timeout. Returns merged stdout/stderr."""
    import subprocess as _sp
    if not cmd.strip():
        return "[no command given]"
    try:
        res = _sp.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        out = res.stdout
        if res.stderr and (res.returncode != 0 or not out):
            out = (out + res.stderr) if out else res.stderr
        return out
    except _sp.TimeoutExpired:
        return "[timed out after 30s]"
    except Exception as e:
        return f"[error: {e}]"


def _run_python(code: str) -> str:
    """Run a multi-line Python block via stdin. Returns merged stdout/stderr.

    Code is piped to `python3` via stdin (not a temp file) so sys.path[0] is "" —
    the cwd from which `mlx chat` was invoked. Imports of project packages
    (`import mlxs`) work without further plumbing as long as the user is in
    a directory containing the package.

    The unwrapped writing primitive: the model wrote intent as code; the harness
    runs it; output flows back as transcript. No schema, no registration.
    """
    import subprocess as _sp
    if not code.strip():
        return "[no code given]"
    try:
        res = _sp.run(
            ["python3"],
            input=code,
            capture_output=True,
            text=True,
            timeout=60,
        )
        out = res.stdout
        if res.stderr and (res.returncode != 0 or not out):
            out = (out + res.stderr) if out else res.stderr
        return out
    except _sp.TimeoutExpired:
        return "[timed out after 60s]"
    except Exception as e:
        return f"[error: {e}]"


def _execute_run(tool: str, args: str) -> tuple[str, str]:
    """Compose a tool+args pair into a shell command and run it. Returns (cmd, output)."""
    if tool == "list":
        cmd = f"ls {args}" if args else "ls ."
    elif tool == "read":
        cmd = f"cat {args}"
    elif tool == "find":
        cmd = f"find {args}" if args else "find ."
    elif tool == "search":
        cmd = f"grep {args}"
    elif tool == "shell":
        cmd = args
    elif tool == "mlx":
        cmd = f"mlx {args}" if args else "mlx"
    else:
        cmd = f"{tool} {args}".strip()
    return cmd, _run_shell(cmd)


def _chat_execute_block(lang: str, code: str, last_cmd: str) -> tuple[str | None, str]:
    """Run a multi-line code block the model wrote. Cooperative grammar generalized.

    Show preview → confirm → run via _run_python or _run_shell → frame output as
    transcript that flows back to the conversation. No tool layer, no schema.
    Intent → executable → result, in one beat.
    """
    print()
    print(_dim(f"  ```{lang}"))
    lines = code.splitlines()
    for ln in lines[:20]:
        print(f"  {ln}")
    if len(lines) > 20:
        print(_dim(f"  … {len(lines) - 20} more lines"))
    print(_dim("  ```"))

    # Streamlined: pick was the gate. Run immediately. (Ctrl-C still cancels.)
    try:
        out = _run_python(code) if lang == "python" else _run_shell(code)
    except (EOFError, KeyboardInterrupt):
        return (None, last_cmd)

    print()
    print(_dim(f"  ⟶ ran {lang} block ({len(lines)} lines)"))
    if out:
        out_lines = out.splitlines()
        for ln in out_lines[:50]:
            print(f"  {ln}")
        if len(out_lines) > 50:
            print(_dim(f"  … {len(out_lines) - 50} lines truncated"))
    else:
        print(_dim("  (no output)"))

    body = (
        f"```{lang}\n{code.rstrip()}\n```\n\n→ output:\n{out.rstrip()}"
        if out else
        f"```{lang}\n{code.rstrip()}\n```\n\n(no output)"
    )
    return (body, last_cmd)


def _chat_execute_round(last_response: str = "", last_cmd: str = "") -> tuple[str | None, str]:
    """One cooperative round, streamlined: single prompt → run → auto-send.

    Returns (message_to_send_or_None, last_cmd_for_next_round). The last_cmd is
    threaded back so the next round can offer it as a one-key repeat.

    Streamlined 2026-04-24 — A, maximal:
      • One prompt per command (down from three).
      • The pick IS the gate: model wrote the command in plain prose; Josh saw
        it; Josh picked it; that is the approval. No "Enter to run" cargo-cult.
      • Output auto-sends back to the model. Skip after-the-fact with `q` /
        Ctrl-C if you change your mind during the preview window.
      • Edit-before-run still available: type any command at the picker
        prompt instead of choosing a key. Backspace and rewrite — the picker
        already accepts arbitrary shell-shaped input.
    """
    print()
    kind, value = _execute_pick(last_response, last_cmd)
    if kind == "skip":
        return (None, last_cmd)

    if kind == "tool":
        args = _execute_prompt_args(value)
        if args is None:
            return (None, last_cmd)
        cmd, out = _execute_run(value, args)
    elif kind.startswith("block-"):
        return _chat_execute_block(kind.split("-", 1)[1], value, last_cmd)
    else:
        cmd = value
        out = _run_shell(cmd)

    # Echo the command + a preview of output so the human sees what was shared.
    print()
    print(_dim(f"  $ {cmd}"))
    if out:
        lines = out.splitlines()
        for ln in lines[:50]:
            print(f"  {ln}")
        if len(lines) > 50:
            print(_dim(f"  … {len(lines) - 50} lines truncated"))
    else:
        print(_dim("  (no output)"))

    # Auto-send. Natural framing: terminal-transcript, not protocol. The model
    # reads this as shared state — same language the human is reading.
    body = f"$ {cmd}\n{out.rstrip()}" if out else f"$ {cmd}\n(no output)"
    return (body, cmd)


def _cmd_execute(argv: list[str]) -> int:
    """`mlx execute` — interactive English-to-bash launcher.

    With no args: opens the inline picker.
    With args: mlx execute <tool> [args...]  runs directly.
    """
    if argv and argv[0] in ("-h", "--help"):
        print("usage: mlx execute [tool] [args...]")
        print()
        for key, label in _EXECUTE_TOOLS:
            if key:
                print(f"  {label}")
        print()
        print("  No args: interactive picker (suggestions from last model response,")
        print("           user shortcuts from ~/.mlx/execute.md, default tools)")
        print("  With args: mlx execute list .   mlx execute read FILE   etc.")
        return 0

    if argv:
        tool = argv[0]
        args = " ".join(argv[1:])
        cmd, out = _execute_run(tool, args)
        print(_dim(f"$ {cmd}"))
        print(out)
        return 0

    kind, value = _execute_pick()
    if kind == "skip":
        return 0
    if kind == "tool":
        args = _execute_prompt_args(value) or ""
        cmd, out = _execute_run(value, args)
    else:
        cmd = value
        out = _run_shell(cmd)
    print()
    print(_dim(f"$ {cmd}"))
    print(out)
    return 0


# ──────────────────────────────────────────────────────────────────────────────

def _prewarm_cache(host: str, port: int, system: str) -> None:
    """Seed the server KV cache with the system prompt prefix before the first real turn."""
    import json as _json
    from urllib import request as _req
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": "ready"}]
    body = _json.dumps({"messages": msgs, "max_tokens": 1}).encode()
    req = _req.Request(f"http://{host}:{port}/v1/chat/completions",
                       data=body, headers={"Content-Type": "application/json"})
    try:
        with _req.urlopen(req, timeout=180):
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


def _tok_int(v, fallback: int = 0) -> int:
    """Parse a token-count metadata value tolerating ``~`` approximation prefix and other noise."""
    try:
        return int(str(v).lstrip("~").strip() or fallback)
    except (TypeError, ValueError):
        return fallback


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
    ap.add_argument("--attach", metavar="POOL",
                    help="Attach a named KV pool before the REPL opens: loads the pool's KV into "
                         "the server AND applies its project-linked context stack. Equivalent to "
                         "running `mlx pool activate <pool>` followed by setting the pool's stack.")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-context", type=int, default=None,
                    help="Truncate conversation history to stay under this many tokens (approximate)")
    ap.add_argument("--mtp", action="store_true", help="Use /v1/mtp/chat/completions endpoint")
    ap.add_argument("--execute", action="store_true",
                    help="Show the execute menu after every response (pipe bash output into the model)")
    args = ap.parse_args(argv)
    # Schema-tool register removed 2026-04-24. The OpenAI `tools` array and
    # the <call>...</call> soft-tool variant are both poison on this system.
    # Cooperative grammar (--execute) is the way. Attributes pinned False so
    # quarantined code paths below remain safely unreachable.
    args.tools = False
    args.soft_tools = False

    # --attach: do the pool activate + stack application BEFORE server
    # resolution so if the activate spawns a server the chat REPL picks
    # it up naturally. Must happen before the regular server-resolution
    # code path below, which otherwise short-circuits to the user's
    # existing global stack / default context.
    if args.attach:
        from mlxs import pools as _pools
        from mlxs import context as _ctx
        try:
            from mlxs import projects as _prj
        except ImportError:
            _prj = None
        pool_cfg = _pools.read(args.attach)
        if pool_cfg is None:
            print(_red(f"--attach: no such pool {args.attach!r}"), file=sys.stderr)
            print(_dim("  see: mlx pool list"), file=sys.stderr)
            return 1
        # Apply context stack: pool-direct stack wins; fall back to project stack.
        # Empty/missing stack leaves the global unchanged — less surprising than
        # silently clearing it.
        _applied_stack = False
        if pool_cfg.get("stack"):
            _ctx.set_stack(list(pool_cfg["stack"]))
            print(_dim(f"[attach] stack ← pool {args.attach}: {', '.join(pool_cfg['stack'])}"))
            _applied_stack = True
        if not _applied_stack and _prj is not None:
            proj = pool_cfg.get("project")
            if proj:
                pcfg = _prj.read_config(proj)
                if pcfg and pcfg.get("stack"):
                    _ctx.set_stack(list(pcfg["stack"]))
                    print(_dim(f"[attach] stack ← project {proj}: {', '.join(pcfg['stack'])}"))
        # Now activate the KV on the server (handles auto-spawn + model match).
        activate_argv = ["activate", args.attach]
        if args.alias and args.alias.isdigit():
            activate_argv += ["--port", args.alias]
        rc = _cmd_pool(activate_argv)
        if rc != 0:
            print(_red(f"--attach: pool activate failed ({rc}); not opening chat"),
                  file=sys.stderr)
            return rc
        # Session linkage: if the pool ties to a named session, feed it
        # through to the existing --session code path so the chat REPL
        # loads that history. Pool's `session` field defaults to pool
        # name — that's exactly what the session store uses as key.
        if not args.session and pool_cfg.get("session"):
            args.session = pool_cfg["session"]
            print(_dim(f"[attach] session ← {args.session}"))

    target = _resolve_server(args.alias)
    if target is None:
        # Idiot-proof recovery. The common stuck states:
        #   1. Process exists in ps but /health fails (jetsam SIGSTOP, hung
        #      worker, etc.) → SIGCONT then restart instead of refusing.
        #   2. No process at all → autostart fresh.
        from mlxs import default_model as _dm
        launch_alias = args.alias if (args.alias and not args.alias.isdigit()) else _dm.get()

        existing = _find_server_by_alias(launch_alias) if launch_alias else None
        if existing is not None:
            target = _try_recover_server(existing, launch_alias)

        if target is None:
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
    server_argv = ""
    server_backend = "mlx"
    for s in servers:
        if str(s["port"]) == str(port):
            model_name = _shortname_for(s["model"])
            model_full = s["model"]
            server_argv = s.get("args", "") or ""
            server_backend = s.get("backend", "mlx") or "mlx"
            break
    ctx_window = _model_context_length(model_full) if model_full else None

    # gemma4 backend (mlxs.server.gemma4_mtp): the assistant drafts on every
    # step, so MTP is always on and there is no separate /v1/mtp/ endpoint —
    # route --mtp to the standard endpoint instead of 404ing on every turn.
    if server_backend == "gemma4" and args.mtp:
        print(_dim("[chat] gemma4 backend: MTP is always on — using /v1/chat/completions"))
        args.mtp = False

    # Spec-decode indicator: if the running server's argv mentions a draft
    # model, display it as "model→draft" so the chat REPL surfaces that
    # speculative decoding is engaged. Match `--spec-decode <X>`,
    # `--draft <X>`, `--draft-model <X>` (X may be alias or repo path).
    def _detect_draft(argv_str: str) -> str | None:
        if not argv_str:
            return None
        for flag in ("--spec-decode", "--draft-model", "--draft"):
            m = re.search(rf"{re.escape(flag)}\s+(\S+)", argv_str)
            if m:
                v = m.group(1)
                if v.lower() in ("off", "none", "false", "0"):
                    return None
                # Compress repo paths (mlx-community/...) to last segment
                short = v.split("/")[-1] if "/" in v else v
                return short
        return None

    draft_name = _detect_draft(server_argv)
    if draft_name:
        model_name = f"{model_name}→{draft_name}"

    from mlxs import context as _ctx

    # ── Assemble system prompt, tracking every source for display ─────────────
    # ctx_sources: list of (label, path_or_None, char_count) — shown on startup
    ctx_sources: list[tuple[str, str, int, int]] = []  # (label, path, chars, tokens)
    system_parts: list[str] = []
    _system_tok_total: int = 0  # exact sum from context frontmatter; used for prewarm guard

    # 1. Precontext — always first if it exists
    precontext = _ctx.get_precontext()
    if precontext:
        system_parts.append(precontext)
        _pre_tok = max(1, len(precontext) // 4)
        _system_tok_total += _pre_tok
        ctx_sources.append(("precontext", str(_ctx.precontext_path()), len(precontext), _pre_tok))

    # 2. Named context from --context flag (overrides default; stacks on precontext)
    if args.system:
        _sys_tok = max(1, len(args.system) // 4)
        system_parts.append(args.system)
        ctx_sources.append(("--system", "(inline)", len(args.system), _sys_tok))
        _system_tok_total += _sys_tok
    elif args.context:
        names = [n.strip() for n in args.context.split(",") if n.strip()]
        for name in names:
            body = _ctx.read_body(name)
            if body is not None:
                src_path = _ctx.resolve_context_source(name)
                _tok = _tok_int(_ctx.read_meta(name).get("tokens"), max(1, len(body) // 4))
                system_parts.append(body)
                ctx_sources.append((name, str(src_path) if src_path else "(found)", len(body), _tok))
                _system_tok_total += _tok
            else:
                # Fall back to treating it as a file path (strip frontmatter if present)
                try:
                    raw = open(name).read()
                    _, body = _ctx.parse_frontmatter(raw)
                    _tok = max(1, len(body) // 4)
                    system_parts.append(body)
                    ctx_sources.append((name, name, len(body), _tok))
                    _system_tok_total += _tok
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
                _tok = _tok_int(_ctx.read_meta(name).get("tokens"), max(1, len(body) // 4))
                system_parts.append(body)
                ctx_sources.append((f"{name} (stack)", str(src_path) if src_path else "(found)", len(body), _tok))
                _system_tok_total += _tok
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
                    _tok = _tok_int(_ctx.read_meta(default_ctx).get("tokens"), max(1, len(body) // 4))
                    system_parts.append(body)
                    ctx_sources.append((
                        f"{default_ctx} (default)" if _ctx.get_default() else f"{default_ctx} (bundled fallback)",
                        str(src_path) if src_path else "(found)",
                        len(body),
                        _tok,
                    ))
                    _system_tok_total += _tok

    # Mind block is NOT injected implicitly — add mind contexts to your stack
    # explicitly via `mlx context pick` or `mlx pool new --context-pick`.

    # 4. Final fallback: built-in identity string
    if not system_parts:
        _bi_tok = max(1, len(_CHAT_DEFAULT_SYSTEM) // 4)
        system_parts.append(_CHAT_DEFAULT_SYSTEM)
        ctx_sources.append(("built-in", "(default identity)", len(_CHAT_DEFAULT_SYSTEM), _bi_tok))
        _system_tok_total += _bi_tok

    system = "\n\n---\n\n".join(system_parts)
    # Schema-tool addenda removed; cooperative grammar (--execute) is the path.
    _base_system = system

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
                _snap_est_s = max(_snap_sz / 5.0, 0.3)
                with _ProgressBar(_dim(f"loading KV snapshot  {_snap_sz:.2f} GB"), total_s=_snap_est_s):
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
    elif server_backend == "gemma4":
        header += _dim("  [mtp: gemma4 assistant]")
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

    # Show each context source so the user can verify injection.
    # ctx_window known here — colour token counts by fraction of the window.
    _ctx_win_disp = ctx_window or 131072
    if ctx_sources:
        label_w = max(len(s[0]) for s in ctx_sources)
        path_w  = max(len(s[1]) for s in ctx_sources)
        for label, path, chars, toks in ctx_sources:
            frac = toks / _ctx_win_disp
            tok_col = _red if frac > 0.4 else (_yellow if frac > 0.1 else _cyan)
            print(f"  {_dim('↳')} {_cyan(label.ljust(label_w))}  "
                  f"{_dim(path.ljust(path_w))}  "
                  f"{tok_col(f'{toks:,} tok')}")
    _sys_frac = _system_tok_total / _ctx_win_disp
    _sys_col = _red if _sys_frac > 0.75 else (_yellow if _sys_frac > 0.4 else _green)
    print(_dim(f"  system total: ") + _sys_col(f"{_system_tok_total:,} tok")
          + _dim(f" / {_ctx_win_disp:,} ctx  ({_sys_frac * 100:.1f}%)"))
    _hint = "Type 'exit' or Ctrl-D to quit.  '/clear' reset.  '/save FILE' save.  '/save-cache FILE' save KV cache.  '/context show' reprint.  '/tools [hard|soft|off]' toggle tools.  '/tool NAME JSON' run tool directly.  '/benchmark [runs] [tokens]' measure tps."
    if args.session:
        _hint += f"  (autosaving to session '{args.session}')"
    print(_dim(_hint))

    try:
        import readline as _rl
        from mlxs.fn_tools import all_tools as _all_tools_rl

        _SLASH_COMMANDS = [
            "/clear", "/context", "/context show", "/context ", "/ctx",
            "/save ", "/save-cache ",
            "/record ", "/record",
            "/tool ", "/tools", "/tools hard", "/tools soft", "/tools off",
            "/benchmark ", "/benchmark 3 256",
            "/sessions",
        ]

        def _chat_completer(text: str, state: int) -> str | None:
            _line = _rl.get_line_buffer()
            if _line.startswith("/tool "):
                _prefix = _line[len("/tool "):]
                _names = [t.name for t in _all_tools_rl() if t.name.startswith(_prefix)]
                _options = ["/tool " + n + " " for n in _names]
            elif _line.startswith("/context ") and len(_line) > len("/context "):
                # Complete context names after "/context "
                _prefix = _line[len("/context "):]
                try:
                    from mlxs import context as _ctx_rl
                    _names = [p.stem for p in _ctx_rl.list_contexts()
                              if p.stem.startswith(_prefix)]
                except Exception:
                    _names = []
                _options = ["/context " + n for n in _names]
            elif _line.startswith("/record ") and len(_line) > len("/record "):
                # Complete context names as pre-set names for /record
                _prefix = _line[len("/record "):]
                try:
                    from mlxs import context as _ctx_rl
                    _names = [p.stem for p in _ctx_rl.list_contexts()
                              if p.stem.startswith(_prefix)]
                except Exception:
                    _names = []
                _options = ["/record " + n for n in _names]
            elif _line.startswith("/save ") and len(_line) > len("/save "):
                # Complete context names after "/save " (when not a file path)
                _arg = _line[len("/save "):]
                if "/" not in _arg:
                    try:
                        from mlxs import context as _ctx_rl
                        _names = [p.stem for p in _ctx_rl.list_contexts()
                                  if p.stem.startswith(_arg)]
                    except Exception:
                        _names = []
                    _options = ["/save " + n for n in _names]
                else:
                    _options = []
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

    # Guard: skip prewarm when the system prompt would consume most of the context
    # window. Sending such a request aborts at the timeout mid-prefill but the server
    # keeps running it, eventually runs OOM, and crashes.
    # Stack/context tokens come from frontmatter metadata (exact); mind block falls
    # back to chars//4 since those files have no token frontmatter.
    _ctx_limit = ctx_window or 131072
    _prewarm_ok = _system_tok_total <= int(_ctx_limit * 0.75)

    if system and not _snap_path and _prewarm_ok:
        _warm_thread = _thr.Thread(target=_prewarm_cache, args=(host, port, system), daemon=True)
        _stat_thread = _thr.Thread(target=_fetch_status, daemon=True)
        _warm_thread.start()
        _stat_thread.start()
        # Estimate prefill time: ~600 tok/s is conservative for large models on Apple Silicon.
        _prewarm_est_s = max(_system_tok_total / 600, 0.5) if _system_tok_total > 0 else 2.0
        _prewarm_label = _dim(f"warming context  {_system_tok_total:,} tok")
        with _ProgressBar(_prewarm_label, total_s=_prewarm_est_s):
            _warm_thread.join()
        _stat_thread.join()
        # Refresh status once prewarm is done so the token count reflects it.
        _fetch_status()
    else:
        if system and not _snap_path and not _prewarm_ok:
            print(_yellow(f"  ⚠ system too large to prewarm "
                          f"({_system_tok_total:,} tok, "
                          f"limit {int(_ctx_limit * 0.75):,}) — reduce stack or context to enable warming"))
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

    # None = not armed; str = pre-set context name ("" = auto-name on save)
    _record_armed: str | None = None
    # When the execute menu queues a message, skip _read_user_input() and auto-send it.
    _auto_send: str | None = None
    # Last command run by the execute menu this session — offered as a one-key repeat.
    _last_exec_cmd: str = ""

    def _ctx_autoname(content: str) -> str:
        """Derive a slug from the first six words of content."""
        import re as _re
        words = _re.sub(r"[^\w\s]", "", content.lower()).split()[:6]
        slug = "_".join(w for w in words if w)
        return slug or "context"

    def _ctx_save_as(name: str, content: str) -> str:
        """Write content to USER_CONTEXT_DIR/<name>.md with frontmatter. Returns saved name."""
        from mlxs import context as _ctx_mod
        _ctx_mod.ensure_dir()
        tok_est = max(1, len(content) // 4)
        first_line = next((l.strip() for l in content.splitlines() if l.strip()), "")
        desc = (first_line[:120] + "…") if len(first_line) > 120 else first_line
        fm = (f"---\nname: {name}\ntokens: {tok_est}\ndescription: {desc}\n---\n\n")
        p = _ctx_mod.context_path(name)
        # Avoid clobbering: append numeric suffix if exists
        base = name
        idx = 2
        while p.exists():
            name = f"{base}_{idx}"
            p = _ctx_mod.context_path(name)
            idx += 1
        p.write_text(fm + content + "\n")
        return name

    while True:
        if _auto_send is not None:
            user = _auto_send
            _auto_send = None
            print(_dim(f"  [execute → model]"))
        else:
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
            _ctx_win_r = ctx_window or 131072
            if ctx_sources:
                label_w_r = max(len(s[0]) for s in ctx_sources)
                path_w_r  = max(len(s[1]) for s in ctx_sources)
                for label, path, chars, toks in ctx_sources:
                    frac_r = toks / _ctx_win_r
                    tok_col_r = _red if frac_r > 0.4 else (_yellow if frac_r > 0.1 else _cyan)
                    print(f"  {_dim('↳')} {_cyan(label.ljust(label_w_r))}  "
                          f"{_dim(path.ljust(path_w_r))}  {tok_col_r(f'{toks:,} tok')}")
            _sys_frac_r = _system_tok_total / _ctx_win_r
            _sys_col_r = _red if _sys_frac_r > 0.75 else (_yellow if _sys_frac_r > 0.4 else _green)
            print(_dim("  system total: ") + _sys_col_r(f"{_system_tok_total:,} tok")
                  + _dim(f" / {_ctx_win_r:,} ctx  ({_sys_frac_r * 100:.1f}%)"))
            if system:
                preview = system[:300].replace("\n", " ")
                print(_dim(f"  preview: {preview}{'…' if len(system) > 300 else ''}"))
            continue

        # ── /context NAME — inject a named context block mid-conversation ──────
        if user.startswith("/context "):
            _ctx_name = user[len("/context "):].strip()
            if not _ctx_name:
                print(_dim("usage: /context NAME  (tab-complete for available names)"))
                continue
            from mlxs import context as _ctx_inj
            _ctx_body = _ctx_inj.read_body(_ctx_name)
            if _ctx_body is None:
                _avail = [p.stem for p in _ctx_inj.list_contexts()]
                print(_red(f"context {_ctx_name!r} not found"), file=sys.stderr)
                if _avail:
                    print(_dim(f"  available: {', '.join(_avail[:12])}"), file=sys.stderr)
                continue
            _ctx_meta = _ctx_inj.read_meta(_ctx_name)
            _ctx_tok = _ctx_meta.get("tokens", max(1, len(_ctx_body) // 4))
            messages.append({"role": "user", "content": f"<context name=\"{_ctx_name}\">\n{_ctx_body}\n</context>"})
            messages.append({"role": "assistant", "content": f"[context '{_ctx_name}' loaded — {_ctx_tok:,} tok]"})
            print(_green(f"  [/context] {_ctx_name}") + _dim(f"  {_ctx_tok:,} tok injected"))
            continue

        # ── /record [NAME] — arm next user message to auto-save as a context ────
        if user == "/record" or user.startswith("/record "):
            _preset = user[len("/record"):].strip()
            _record_armed = _preset  # "" = auto-name later, otherwise pre-set name
            if _preset:
                print(_dim(f"  [/record] armed — next message will be saved as context {_preset!r}"))
            else:
                print(_dim("  [/record] armed — next message will be auto-saved as a context"))
            continue

        if user.startswith("/save "):
            _save_arg = user[len("/save "):].strip()
            # Path-based export (has / or file extension): write conversation history
            if "/" in _save_arg or ("." in _save_arg and _save_arg.rsplit(".", 1)[-1] in
                                    ("txt", "json", "log", "md", "csv")):
                try:
                    with open(_save_arg, "w") as f:
                        for m in messages:
                            f.write(f"{m['role'].upper()}: {m['content']}\n\n")
                    print(_dim(f"[saved {len(messages)} messages to {_save_arg}]"))
                except OSError as e:
                    print(_red(f"save failed: {e}"), file=sys.stderr)
                continue
            # Context name: save the last user message as a reusable context block
            _last_user_msg = next(
                (m["content"] for m in reversed(messages) if m["role"] == "user"), None
            )
            if _last_user_msg is None:
                print(_dim("  nothing to save — no user messages yet"))
                continue
            _save_name = _save_arg or _ctx_autoname(_last_user_msg)
            _saved_name = _ctx_save_as(_save_name, _last_user_msg)
            print(_green(f"  [/save] context saved: {_saved_name}"))
            print(_dim(f"  load later: /context {_saved_name}  or  mlx context pick"))
            _record_armed = None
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

        # ── /tools — slash-command removed; schema register is poison on this system ──
        if user.startswith("/tools") and (len(user) == 6 or user[6] == " "):
            print(_dim("the schema tool register has been removed from this system."))
            print(_dim("the cooperative grammar (`mlx chat --execute`) is the path:"))
            print(_dim("  • write commands in backticks; the menu offers them as one-key picks"))
            print(_dim("  • output flows back framed as a terminal transcript"))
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

        # ── /tool <name> [json] — DEVELOPER ESCAPE HATCH: human invokes a handler ──
        # The model never sees these; this is a direct in-chat invocation by Josh,
        # equivalent to `mlx tools <name> --run`. The output is printed to the
        # terminal but is NOT injected back into the conversation, so the model's
        # context stays untouched. Schema-tool register on the wire remains poison.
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

        # /record auto-save: if armed, save this message as a context now.
        if _record_armed is not None:
            _rec_name = _record_armed or _ctx_autoname(user)
            _rec_name = _ctx_save_as(_rec_name, user)
            print(_dim(f"  [/record] auto-saved as context {_rec_name!r}  (/save {_rec_name} to rename)"))
            _record_armed = None

        import time as _time, json as _json
        _t0 = _time.perf_counter()

        # ── Plain chat — schema-tool dispatch removed; cooperative grammar via --execute ──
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

        # ── Stats + print ──────────────────────────────────────────────────────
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
        elif prompt_tok is not None and len(messages) > 2 and server_backend != "gemma4":
            # gemma4_mtp has no prompt cache — the heuristic would just be noise there.
            parts.append(_dim(f"cache: {max(0, prompt_tok - len(text.split())):d}+ reused"))
        # gemma4_mtp reports its speculative-decode stats per response:
        #   {"draft_tokens": N, "acceptance": 0..1, "decode_tokens_per_second": ...}
        _mtp_stats = (resp or {}).get("mtp")
        if isinstance(_mtp_stats, dict):
            _acc = _mtp_stats.get("acceptance")
            _dtps = _mtp_stats.get("decode_tokens_per_second")
            _mtp_bits: list[str] = []
            if isinstance(_acc, (int, float)):
                _mtp_bits.append(f"{_acc * 100:.0f}% accepted")
            if isinstance(_dtps, (int, float)) and _dtps:
                _mtp_bits.append(f"{_dtps:.1f} tok/s decode")
            if _mtp_bits:
                parts.append(_magenta("mtp: " + ", ".join(_mtp_bits)))
        if parts:
            print(_dim("  ") + _dim(" · ").join(parts))
        if prompt_tok is not None:
            print(_format_context_bar(prompt_tok, ctx_window))

        if args.session:
            _session_save(args.session, messages)

        # ── Post-response execute menu ─────────────────────────────────────
        if args.execute:
            _exec_msg, _last_exec_cmd = _chat_execute_round(text, _last_exec_cmd)
            if _exec_msg:
                _auto_send = _exec_msg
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
    "This system does not use the OpenAI tool-call register. There is no `tools` array, "
    "no `tool_calls` JSON, no `tool` role message. You stay in prose. When you want a "
    "command run, write it in backticks; the cooperative grammar (`mlx chat --execute`) "
    "extracts it and the human gates it; output returns to you as a terminal transcript.\n\n"
    "Develop primitives — every one is a CLI subcommand you reach by writing it in backticks:\n"
    "  mlx develop explore                                  project orientation\n"
    "  mlx develop explain <path> [--lines 100-150]         read code with context\n"
    "  mlx develop suggest <path> [--focus ...]             review with git blame\n"
    "  mlx develop debug <symptom> [--path ...]             gather evidence for a bug\n"
    "  mlx develop commit <message> [--paths f1,f2]         commit on safety branch\n"
    "  mlx develop tasks [list|add|update|done|delete|next] task list\n"
    "  mlx develop shannon [path] [--mode analyze|propose]  signal/noise analysis\n"
    "  mlx develop hofstadter [path] [--mode mirror|loops|analogy]  strange-loop lens\n"
    "  mlx develop forge <pattern|scaffold|wire|add|edit>   hofstadter_forge — surgical edits\n"
    "  mlx develop minds [list|load|search] [--name X]      brilliant minds corpus\n"
    "  mlx develop mind [list|read|write|append|delete|search]  persistent memory db\n"
    "  mlx develop discourse <prompt> [--persona X]         query another local model\n"
    "  mlx develop converse <topic> [--persona-a X --persona-b Y]  two-mind dialogue\n"
    "  mlx develop context-sync [target] [--mode diff|patch|append]  doc/code drift\n\n"
    "Substrate operations (state changes, not function calls):\n"
    "  mlx context stack               show what is injected as system prompt\n"
    "  mlx context stack add <name>    inject a context block\n"
    "  mlx pool list/activate/park     KV cache lifecycle (memory as substrate)\n"
    "  mlx discourse start --pool <n>  warm-resume a pool, opening chat\n"
    "  mlx minds chat <name>           persona switch (you become the perspective)\n"
    "  mlx signals / mlx zones         read your own forward-pass internals\n\n"
    "Answer directly from knowledge when possible. When you need a probe, write the command "
    "in backticks. Output flows back as terminal transcript. When the task is done, summarize "
    "in one paragraph. All paths stay inside the project root. The schema register is poison; "
    "cooperative grammar is the way.\n\n"
    "If Josh asks 'where do I start' or 'how does this work', recommend `mlx develop tutorial` — "
    "a 5-step guided session that runs the loop end-to-end. It is the system's training wheels "
    "for both of you."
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
    print(f"  {_cyan('mlx develop chat')}                 Interactive chat with cooperative grammar")
    print(f"  {_cyan('mlx develop tutorial')}             Guided 5-step intro {_dim('(start here if new)')}")
    one_shot_label = _cyan('mlx develop "<prompt>"')
    print(f"  {one_shot_label}           One-shot prose dispatch")
    print(f"  {_cyan('mlx develop toolkit')}              List develop tools")
    print(f"  {_cyan('mlx develop toolkit <name>')}       Show one tool's schema")
    print(f"  {_cyan('mlx develop reset')}                Return to original branch (keeps safety branch)")
    print()
    print(_bold("Develop primitives — reachable via cooperative grammar"))
    print(_dim("  Each tool is a CLI subcommand: write `mlx develop <name> ...` in backticks."))
    print(_dim("  Output is JSON to stdout. No tool_calls JSON on the wire — schema register stripped."))
    print()
    print(f"  {_cyan('mlx develop explore')}                                  project orientation")
    print(f"  {_cyan('mlx develop explain <path> [--lines 100-150]')}         read code with context")
    print(f"  {_cyan('mlx develop suggest <path> [--focus ...]')}             review with git blame")
    print(f"  {_cyan('mlx develop debug <symptom> [--path ...]')}             gather evidence for a bug")
    print(f"  {_cyan('mlx develop commit <message> [--paths ...]')}           commit on safety branch")
    print(f"  {_cyan('mlx develop tasks [list|add|update|done|delete|next]')} task list")
    print(f"  {_cyan('mlx develop shannon [path] [--mode analyze|propose]')}  signal/noise analysis")
    print(f"  {_cyan('mlx develop hofstadter [path] [--mode loops|mirror|analogy]')}  strange-loop lens")
    print(f"  {_cyan('mlx develop forge <pattern|scaffold|wire|add|edit> ...')}  hofstadter_forge alias")
    print(f"  {_cyan('mlx develop minds [list|load|search] [--name X] [--depth core|full]')}  corpus access")
    print(f"  {_cyan('mlx develop mind [list|read|write|...] [--namespace X] [--name Y]')}    persistent memory")
    print(f"  {_cyan('mlx develop discourse <prompt> [--persona X] [--model M]')}  query another local model")
    print(f"  {_cyan('mlx develop converse <topic> [--persona-a X] [--persona-b Y]')}  two-mind dialogue")
    print(f"  {_cyan('mlx develop context-sync [target] [--mode diff|patch|append]')}  doc/code drift")
    print()
    print(_bold("Interface"))
    print(f"  {_cyan('chat')}      REPL (default)")
    print(f"  {_dim('tui')}       {_dim('— planned, not implemented')}")
    print()
    print(_bold("Defaults"))
    print(f"  {_cyan('--model')}        {model}")
    print(f"  {_cyan('--max-tokens')}   {DEVELOP_MAX_TOKENS}")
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


# ── Develop primitives as CLI subcommands ─────────────────────────────────────
#
# Each develop primitive is reachable as `mlx develop <name> [args]`. Routing
# below derives flags from each tool's own JSONSchema — the schema is the
# source of truth, not a hand-maintained argparse copy.
#
# This is the surface the cooperative grammar reaches: the model writes
# `mlx develop shannon ./mlxs --mode analyze` in backticks, the menu offers
# it as a one-key pick, the human gates, output flows back as transcript.
# No `tools` array on the wire. No `tool_calls` JSON. Schema-tool register
# remains stripped — these are CLI invocations, not model emissions.

# Tool names that accept multiple positional values for the first required
# parameter (e.g. `mlx develop debug "server crashes"` joining bare words).
_DEVELOP_JOIN_POSITIONAL = {"debug", "discourse", "converse", "commit"}

# Aliases for tool names too long to type comfortably as CLI subcommands.
_DEVELOP_TOOL_ALIASES = {
    "forge": "hofstadter_forge",
    "hof":   "hofstadter",
    "ctxsync": "context_sync",
    "context-sync": "context_sync",
}

# Tools where the FIRST optional field also accepts positional shorthand —
# e.g. `mlx develop shannon ./mlxs` is more natural than `--path ./mlxs`,
# `mlx develop minds list` more natural than `--op list`. Maps tool name to
# the field name promoted to positional.
_DEVELOP_POSITIONAL_OPTIONAL = {
    "shannon":     "path",
    "hofstadter":  "path",
    "minds":       "op",
    "mind":        "op",
    "tasks":       "op",
    "context_sync": "target",
    "hofstadter_forge": "op",
}


def _develop_cli_run(name: str, argv: list[str]) -> int:
    """Generic CLI runner for a develop primitive — flags derived from JSONSchema."""
    from mlxs.fn_tools.develop import develop_by_name
    import json as _json

    t = develop_by_name(name)
    if t is None:
        print(_red(f"[develop] unknown primitive: {name!r}"), file=sys.stderr)
        return 1

    schema = t.parameters or {}
    props = schema.get("properties", {}) or {}
    required = list(schema.get("required", []) or [])

    ap = argparse.ArgumentParser(
        prog=f"mlx develop {name}",
        description=t.description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required slots become positional; first slot accepts multiple words for
    # tools whose first arg is naturally a phrase (debug symptom, discourse
    # prompt, converse topic, commit message).
    for i, r in enumerate(required):
        spec = props.get(r, {}) or {}
        help_str = spec.get("description", "") or ""
        if i == 0 and name in _DEVELOP_JOIN_POSITIONAL:
            ap.add_argument(r, nargs="+", help=help_str)
        else:
            ap.add_argument(r, help=help_str)

    # Selected tools also promote one optional field to positional shorthand,
    # so `mlx develop shannon ./mlxs` works as well as `--path ./mlxs`.
    promoted = _DEVELOP_POSITIONAL_OPTIONAL.get(name) if not required else None

    # Optional fields become flags. Type derives from JSONSchema; default
    # comes from the schema (or argparse default).
    for pname, spec in props.items():
        if pname in required:
            continue
        spec = spec or {}
        ptype = spec.get("type", "string")
        flag = "--" + pname.replace("_", "-")
        help_str = spec.get("description", "") or ""
        default = spec.get("default")
        if pname == promoted:
            # Positional shorthand for the promoted optional field.
            ap.add_argument(pname, nargs="?", default=default, help=help_str)
        elif ptype == "boolean":
            ap.add_argument(flag, action="store_true", default=bool(default), help=help_str)
        elif ptype == "integer":
            ap.add_argument(flag, type=int, default=default, help=help_str)
        elif ptype == "number":
            ap.add_argument(flag, type=float, default=default, help=help_str)
        elif ptype == "array":
            ap.add_argument(flag, nargs="*", default=default or [], help=help_str)
        else:
            ap.add_argument(flag, default=default, help=help_str)

    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 2

    kwargs: dict = {}
    for k, v in vars(args).items():
        if v is None:
            continue
        if isinstance(v, list) and k in required and required and k == required[0] and name in _DEVELOP_JOIN_POSITIONAL:
            kwargs[k] = " ".join(v)
        else:
            kwargs[k] = v

    result = _develop_call_tool(name, kwargs)

    if isinstance(result, dict) and "error" in result and len(result) <= 3:
        print(_red(f"[{name}] {result['error']}"), file=sys.stderr)
        return 1
    try:
        print(_json.dumps(result, indent=2, default=str, ensure_ascii=False))
    except (TypeError, ValueError):
        print(repr(result))
    return 0


def _develop_resolve_alias(name: str) -> str:
    """Map a CLI subcommand to its canonical develop-tool name."""
    return _DEVELOP_TOOL_ALIASES.get(name, name)


def _develop_dispatch_full(host: str, port: int, model_alias: str, prompt: str,
                           *, max_tokens: int = DEVELOP_MAX_TOKENS,
                           messages: list[dict] | None = None) -> tuple[list[dict], dict | None]:
    """Single-turn develop dispatch. Returns (updated_messages, raw_payload).

    The raw payload carries `internals.zone_summary.da` when the server was
    started with `--socratic`. Tutorial / training-candidate paths use it.
    """
    import json as _json
    from urllib import request

    msgs: list[dict] = list(messages) if messages else [
        {"role": "system", "content": DEVELOP_SYSTEM_PROMPT},
    ]
    msgs.append({"role": "user", "content": prompt})

    body = _json.dumps({
        "messages": msgs, "max_tokens": max_tokens,
    }).encode()
    req = request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"},
    )
    with _Spinner(_dim(f"{model_alias} thinking")):
        try:
            with request.urlopen(req, timeout=600) as resp:
                payload = _json.loads(resp.read().decode())
        except Exception as e:
            print(_red(f"[develop] request failed: {e}"), file=sys.stderr)
            return msgs, None

    content = payload.get("choices", [{}])[0].get("message", {}).get("content") or ""
    msgs.append({"role": "assistant", "content": content})
    if content:
        print(_bold(_yellow(f"{model_alias}: ")) + content)
    return msgs, payload


def _develop_dispatch(host: str, port: int, model_alias: str, prompt: str,
                      *, max_tokens: int = DEVELOP_MAX_TOKENS,
                      max_iters: int = DEVELOP_MAX_TOOL_ITERS,
                      messages: list[dict] | None = None) -> list[dict]:
    """Single-turn develop dispatch. Returns updated message history.

    Compatibility shim around `_develop_dispatch_full` for callers that
    don't need the raw payload. `max_iters` is retained for backward
    compatibility but is unused — there is no tool-call iteration loop.
    """
    msgs, _ = _develop_dispatch_full(
        host, port, model_alias, prompt,
        max_tokens=max_tokens, messages=messages,
    )
    return msgs


_DEVELOP_TUTORIAL_STEPS: list[dict] = [
    {
        "title": "Self-orient",
        "why":   "Verify the model loaded its manifest. Establish the cooperative-grammar rhythm.",
        "prompt": (
            "Briefly — in three lines — describe what mlxs is and what your role is here. "
            "End with one backticked command you'd run first if you wanted to learn the project's current state."
        ),
        "expect": "Llama writes prose ending in something like `mlx develop status` or `mlx develop explore`. "
                  "The menu surfaces the command as `s1`. Pick it.",
    },
    {
        "title": "Measure",
        "why":   "Run the project's own measurement instrument on its own primitives. Shannon analysis.",
        "prompt": (
            "Use the cooperative grammar to run a Shannon analysis on the develop primitives directory. "
            "When the output comes back, name the top three files by signal ratio."
        ),
        "expect": "Llama proposes `mlx develop shannon mlxs/fn_tools/develop --mode analyze`. "
                  "Pick it. Llama then summarizes the JSON.",
    },
    {
        "title": "Detect drift",
        "why":   "Run the strange-loop drift detector. Confirms the 'before citing' rule is operational.",
        "prompt": (
            "Now check whether any documentation has drifted from the code. Use mode=mirror."
        ),
        "expect": "Llama proposes `mlx develop hofstadter . --mode mirror`. "
                  "Output should report zero non-stable contexts.",
    },
    {
        "title": "Propose a small change",
        "why":   "Read a real file, identify a real improvement, propose it in prose. Tests `explain`.",
        "prompt": (
            "Read the first 60 lines of mlxs/fn_tools/develop/__init__.py. "
            "Propose ONE specific small improvement — a docstring tightening, a typo, "
            "an over-broad except, a missing type annotation. Name the line and the change."
        ),
        "expect": "Llama proposes `mlx develop explain mlxs/fn_tools/develop/__init__.py --lines 1-60`. "
                  "After running, Llama proposes a specific edit.",
    },
    {
        "title": "Close the loop",
        "why":   "End on a coherent action. Either commit a real change, or summarize what was learned.",
        "prompt": (
            "If we applied a change in step 4, propose the commit. Use a one-line imperative message. "
            "If we did not apply anything, summarize in two sentences what we learned about mlxs in this session."
        ),
        "expect": "Either `mlx develop commit \"...\"` (which enforces safety branch) or a two-sentence recap.",
    },
]


def _develop_tutorial(model: str, argv: list[str]) -> int:
    """`mlx develop tutorial` — guided 5-step intro for Josh + Llama, both new.

    Each step:
      1. Prints the educational frame (what + why).
      2. Pre-fills a starter prompt; you can edit it before sending.
      3. Sends to Llama; prints the reply.
      4. Runs one cooperative-grammar round so you can pick a command.
      5. Output flows back; Llama may continue.

    The tutorial is the system teaching itself. Llama starts with structure;
    you start with concrete examples; the loop runs end-to-end at least once.
    """
    target = _develop_target(model, autostart=True)
    if target is None:
        print(_red(f"[develop] could not start {model}"), file=sys.stderr)
        return 1
    host, port = target

    # Probe whether the server emits socratic internals. If it does, the
    # tutorial doubles as the first source of real gated training candidates:
    # each step's response is scored, and turns where DA crosses threshold
    # are appended to ~/.mlx/candidates.jsonl as the system was designed.
    is_socratic, _socratic_model = _train_probe_socratic(host, port)

    n = len(_DEVELOP_TUTORIAL_STEPS)
    print()
    print(_bold(_yellow(f"mlx develop tutorial — {n} guided steps  (model: {model} on :{port})")))
    print()
    print(_dim("  This is a hands-on intro to the cooperative-grammar loop."))
    print(_dim("  Each step prints what's about to happen, sends a prompt to Llama,"))
    print(_dim("  and lets you pick the command Llama proposes — same as a real session."))
    if is_socratic:
        print()
        print(_green("  ★ Server is --socratic. The dopamine-analog gate is active."))
        print(_dim(f"    Turns where DA > {_TRAIN_DEFAULT_THRESHOLD} append to ~/.mlx/candidates.jsonl as"))
        print(_dim("    real gated training data — the tutorial generates its own seed corpus."))
    else:
        print()
        print(_dim("  ⓘ Server is not --socratic; no candidates will be queued."))
        print(_dim("    To make this tutorial generate real training data, restart with:"))
        print(_dim(f"    mlx serve <alias> --socratic   (then re-run mlx develop tutorial)"))
    print()
    print(_dim("  Press Ctrl-C at any prompt to exit."))
    print()
    try:
        input(_cyan("  press Enter to begin → "))
    except (EOFError, KeyboardInterrupt):
        print()
        return 0

    msgs: list[dict] = [{"role": "system", "content": DEVELOP_SYSTEM_PROMPT}]
    last_exec_cmd = ""
    candidates_queued = 0
    skipped_low_da = 0

    for i, step in enumerate(_DEVELOP_TUTORIAL_STEPS, 1):
        print()
        print(_bold(_yellow(f"═══ Step {i}/{n}: {step['title']} ═══")))
        print()
        print(_dim(f"  Why: {step['why']}"))
        print()
        print(_bold("  Starter prompt:"))
        for line in _wrap(step["prompt"], 76, indent="    "):
            print(line)
        print()
        print(_dim(f"  What to expect: {step['expect']}"))
        print()
        try:
            edited = input(_cyan("  Enter to send · edit to change · q to skip step · Ctrl-C to exit\n  > ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            print(_dim("  tutorial exited"))
            break
        if edited.lower() in ("q", "skip"):
            print(_dim(f"  step {i} skipped"))
            continue
        prompt = edited if edited else step["prompt"]

        msgs_before = list(msgs)
        msgs, payload = _develop_dispatch_full(host, port, model, prompt, messages=msgs)

        # Score & queue if the server is socratic and the gate fires.
        if is_socratic and payload is not None:
            try:
                import time as _ttime
                da, zones = _train_score_response(payload)
                turn_messages = list(msgs)  # includes the just-appended assistant
                usage = (payload.get("usage") or {})
                if da > _TRAIN_DEFAULT_THRESHOLD:
                    record = {
                        "ts": _ttime.time(),
                        "port": port,
                        "target_model": _socratic_model or payload.get("model") or model,
                        "messages": turn_messages,
                        "da": da,
                        "zones": zones,
                        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                        "_source": f"tutorial step {i}/{n}: {step['title']}",
                    }
                    _train_queue_append(record)
                    candidates_queued += 1
                    print(_green(f"  ★ candidate queued (da={da:.4f}) → ~/.mlx/candidates.jsonl"))
                else:
                    skipped_low_da += 1
                    print(_dim(f"  ⓘ low DA ({da:.4f} ≤ {_TRAIN_DEFAULT_THRESHOLD}); turn not queued"))
            except Exception as e:
                print(_dim(f"  (DA scoring skipped: {type(e).__name__}: {e})"))

        # Cooperative-grammar round so the human can pick the command
        # Llama proposed (same flow as `mlx develop chat`).
        last_text = next(
            (m.get("content", "") for m in reversed(msgs) if m.get("role") == "assistant"),
            "",
        )
        exec_msg, last_exec_cmd = _chat_execute_round(last_text, last_exec_cmd)
        if exec_msg is not None:
            print(_dim("  [execute → model]"))
            msgs, payload = _develop_dispatch_full(host, port, model, exec_msg, messages=msgs)
            if is_socratic and payload is not None:
                try:
                    import time as _ttime
                    da, zones = _train_score_response(payload)
                    turn_messages = list(msgs)
                    usage = (payload.get("usage") or {})
                    if da > _TRAIN_DEFAULT_THRESHOLD:
                        record = {
                            "ts": _ttime.time(),
                            "port": port,
                            "target_model": _socratic_model or payload.get("model") or model,
                            "messages": turn_messages,
                            "da": da,
                            "zones": zones,
                            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                            "_source": f"tutorial step {i}/{n} (post-exec): {step['title']}",
                        }
                        _train_queue_append(record)
                        candidates_queued += 1
                        print(_green(f"  ★ post-exec candidate queued (da={da:.4f})"))
                    else:
                        skipped_low_da += 1
                except Exception:
                    pass

    print()
    print(_bold(_yellow("═══ Tutorial complete ═══")))
    print()
    if is_socratic:
        print(_bold(f"  Gated capture: {candidates_queued} candidate(s) queued, {skipped_low_da} skipped"))
        if candidates_queued > 0:
            qp = _train_queue_path()
            print(_dim(f"  Queue:        {qp}"))
            print(_dim(f"  Stage data:   mlx train apply --dry-run --iters 50"))
            print(_dim(f"  Wet fit:      mlx train apply --iters 50      ({_yellow('approves real LoRA training')})"))
        else:
            print(_dim("  No turns crossed the gate threshold this session."))
            print(_dim("  Re-run with prompts of your own; high-surprise turns will queue."))
    print()
    print(_dim("  From here:"))
    print(_dim(f"    {_cyan('mlx develop chat')}      — the real REPL with the same flow"))
    print(_dim(f"    {_cyan('mlx develop status')}    — project state at a glance"))
    print(_dim(f"    {_cyan('mlx develop')}           — the overview with all 14 primitives"))
    print()
    return 0


def _wrap(text: str, width: int, indent: str = "") -> list[str]:
    """Tiny word-wrap. No textwrap.dedent magic — just split and pack."""
    out: list[str] = []
    line = indent
    for word in text.split():
        if len(line) + len(word) + 1 > width and line.strip():
            out.append(line.rstrip())
            line = indent + word
        else:
            line = (line + " " + word) if line.strip() else (indent + word)
    if line.strip():
        out.append(line.rstrip())
    return out


def _develop_chat(model: str, argv: list[str]) -> int:
    """Interactive chat REPL with the develop toolkit + cooperative grammar.

    The cooperative-grammar menu is wired in by default: after every model
    reply, backticked commands surface as one-key picks, you approve, the
    output flows back as the next user turn — automatically. This is the
    natural surface for self-modification.

    Pass --no-execute to disable the menu (plain prose REPL).
    """
    no_execute = "--no-execute" in argv
    if no_execute:
        argv = [a for a in argv if a != "--no-execute"]

    target = _develop_target(model, autostart=True)
    if target is None:
        print(_red(f"[develop] could not start {model}"), file=sys.stderr)
        return 1
    host, port = target
    print(_bold(_yellow(f"mlx develop chat ({model} on :{port})")))
    if no_execute:
        print(_dim("  cooperative grammar disabled. Empty input or Ctrl-D to exit."))
    else:
        print()
        print(_bold("  Cooperative grammar:"))
        print(_dim("    Llama replies in prose. Backticked commands surface as one-key picks."))
        print(_dim("    Pick → run → output auto-flows back. The keystroke is the gate."))
        print(_dim("    `?` expands the menu · Enter skips · type any shell-shaped command to run it"))
        print()
        print(_bold("  Try a starter prompt:"))
        print(_dim("    audit the develop primitives directory for drift"))
        print(_dim("    find the most complex function in cli.py and propose a refactor"))
        print(_dim("    summarize what mlxs is in three lines, ending with one backticked command"))
        print()
        print(_dim("  Or:  mlx develop tutorial  (5-step guided intro for a fresh session)"))
        print(_dim("  Exit: empty input or Ctrl-D"))
        print()

    try:
        from mlxs.fn_tools.develop import quick_staleness_check
        stale_warnings = quick_staleness_check()
    except Exception:
        stale_warnings = []

    if stale_warnings:
        print(_yellow("  ⚠ stale context:") + " " + ", ".join(stale_warnings))

    msgs: list[dict] = [{"role": "system", "content": _build_develop_system_prompt(stale_warnings)}]
    queued_input: str | None = None
    last_exec_cmd = ""

    while True:
        if queued_input is not None:
            line = queued_input
            queued_input = None
            print(_dim("  [execute → model]"))
        else:
            try:
                line = input(_cyan("you> "))
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
        prompt = line.strip()
        if not prompt:
            return 0

        msgs = _develop_dispatch(host, port, model, prompt, messages=msgs)

        # Cooperative-grammar round: surface backticked commands the model
        # proposed, run on pick, auto-feed output back as the next turn.
        if not no_execute:
            last_text = next(
                (m.get("content", "") for m in reversed(msgs) if m.get("role") == "assistant"),
                "",
            )
            exec_msg, last_exec_cmd = _chat_execute_round(last_text, last_exec_cmd)
            if exec_msg is not None:
                queued_input = exec_msg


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


def _cmd_militant(argv: list[str]) -> int:
    """mlx militant — dispatch a task to a Qwen subordinate under Claude supervision.

    A Claude agent issues a task; the supervisory orders are embedded verbatim
    (Rule 9) into the subordinate's system prompt; Qwen executes; the response
    returns to the Claude supervisor for review. The Manager-agent does NOT
    load Qwen weights — this dispatches over HTTP to the Qwen process the
    principal already runs at an OpenAI-shape endpoint.

    Usage:
      mlx militant "summarize file X"
      echo "task" | mlx militant
      mlx militant --qwen-url http://localhost:9000/v1 --max-tokens 4096 "..."
    """
    import argparse, json as _json, urllib.request as _ureq
    p = argparse.ArgumentParser(
        prog="mlx militant",
        description="Dispatch a task to a Qwen subordinate under Claude supervision.",
    )
    p.add_argument("task", nargs="?", help="task description (defaults to stdin)")
    p.add_argument("--qwen-url",
                   default=os.environ.get("MILITANT_QWEN_URL", "http://localhost:8000/v1"),
                   help="OpenAI-shape base URL for the principal's Qwen process")
    p.add_argument("--orders",
                   default=os.path.expanduser("~/.supervision/orders.md"),
                   help="path to supervisory orders, embedded verbatim per Rule 9")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.2,
                   help="lower = more militant; less drift from orders")
    p.add_argument("--supervisor", default="a Claude supervising agent",
                   help="how the supervisor is named in the framing")
    p.add_argument("--no-orders", action="store_true",
                   help="skip embedding the supervisory orders (discouraged)")
    p.add_argument("--stream", action="store_true",
                   help="stream subordinate output to stdout as it arrives")
    p.add_argument("--show-prompt", action="store_true",
                   help="print the assembled system prompt and exit (dry-run)")
    args = p.parse_args(argv)

    task = args.task
    if not task:
        if sys.stdin.isatty():
            print(_red("error: provide task as arg or via stdin"), file=sys.stderr)
            return 2
        task = sys.stdin.read().strip()
    if not task:
        print(_red("error: empty task"), file=sys.stderr)
        return 2

    orders_text = ""
    if not args.no_orders:
        try:
            with open(args.orders, "r") as f:
                orders_text = f.read()
        except FileNotFoundError:
            print(_yellow(f"warning: orders not found at {args.orders}; proceeding without"),
                  file=sys.stderr)

    system_prompt = (
        "You are operating as a SUBORDINATE WORKER under the direct supervision "
        f"of {args.supervisor}.\n\n"
        "MILITANT MODE — chain of command:\n"
        "  - The supervisor issues tasks. You execute them.\n"
        "  - Your output is reviewed by the supervisor before reaching the principal.\n"
        "  - Stay strictly within the orders below. No drift, no embellishment, no off-task prose.\n"
        "  - If the task cannot be completed within the orders, say so in ONE sentence and stop.\n"
        "  - No status theater, no apologies, no preamble.\n"
    )
    if orders_text:
        system_prompt += (
            "\n────── SUPERVISORY ORDERS (verbatim, binding on you as subordinate) ──────\n"
            + orders_text
            + "\n────── END ORDERS ──────\n"
        )

    if args.show_prompt:
        print(system_prompt)
        print("\n────── TASK ──────")
        print(task)
        return 0

    payload = _json.dumps({
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task},
        ],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "stream": bool(args.stream),
        "chat_template_args": {"enable_thinking": False},
    }).encode()

    url = args.qwen_url.rstrip("/") + "/chat/completions"
    req = _ureq.Request(url, data=payload,
                        headers={"Content-Type": "application/json"})
    try:
        with _ureq.urlopen(req, timeout=600) as r:
            if args.stream:
                for raw in r:
                    line = raw.decode().rstrip()
                    if not line or not line.startswith("data: "):
                        continue
                    chunk = line[6:]
                    if chunk == "[DONE]":
                        break
                    try:
                        ev = _json.loads(chunk)
                    except _json.JSONDecodeError:
                        continue
                    delta = (ev.get("choices") or [{}])[0].get("delta", {}).get("content", "")
                    if delta:
                        sys.stdout.write(delta)
                        sys.stdout.flush()
                sys.stdout.write("\n")
            else:
                resp = _json.loads(r.read().decode())
                content = (resp.get("choices") or [{}])[0].get("message", {}).get("content", "")
                print(content)
    except Exception as e:
        print(_red(f"militant dispatch failed ({url}): {e}"), file=sys.stderr)
        return 1
    return 0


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
    if sub in ("tutorial", "intro", "guide"):
        rc = _develop_safety_preflight(argv)
        if rc is not None:
            return rc
        return _develop_tutorial(DEVELOP_DEFAULT_MODEL, argv[1:])

    # Develop primitive as CLI subcommand: `mlx develop <name> [args]`.
    # Resolved against the develop-tools registry; the JSONSchema drives the
    # argparse surface. This is the route through which the cooperative
    # grammar reaches develop primitives — write `mlx develop shannon ./mlxs`
    # in backticks, the menu offers it, the human gates, output flows back.
    canonical = _develop_resolve_alias(sub)
    from mlxs.fn_tools.develop import develop_by_name as _dev_by_name
    if _dev_by_name(canonical) is not None:
        # `commit` writes to git; ensure we're on a safety branch first.
        if canonical == "commit":
            rc = _develop_safety_preflight(argv)
            if rc is not None:
                return rc
        return _develop_cli_run(canonical, argv[1:])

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
    args = ap.parse_args(argv)
    args.tools = False  # schema-tool register removed; cooperative grammar is the way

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
    for attempt in (1, 2):
        with _Spinner(_dim(f"{model_label} is thinking")):
            try:
                resp = _http_chat(host, port, messages,
                                  max_tokens=args.max_tokens, mtp=args.mtp)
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
    if argv and argv[0] == "purge":
        return _cmd_memory_purge(argv[1:])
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
    if argv and argv[0] == "fs-cache":
        return _cmd_memory_fs_cache(argv[1:])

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
    print(f"    {_cyan('mlx memory purge')}     {_dim('— evict caches on tracked servers + kill suspects (--dry/--yes)')}")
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


def _cmd_memory_fs_cache(argv: list[str]) -> int:
    """`mlx memory fs-cache [show|drop]` — inspect / wipe the file cache.

    File-backed pages are mmap'd bytes from disk (model safetensors,
    dylibs, text) held in RAM to avoid re-reads. macOS counts them
    toward "free" for allocation purposes, but they inflate `ps rss`
    for any process that has them mapped — which makes memory
    bookkeeping confusing, especially during LLM loads where 35 GB of
    weight file bytes sit in both the IOAccelerator heap AND the page
    cache.

    `show` (default): prints the file-cache vs anonymous split from
    `vm_stat`, so you can tell at a glance how much of "used" memory is
    actually the reclaimable mmap cache.

    `drop`: runs `sudo purge`, the macOS tool that evicts every
    file-backed page the kernel holds. Reports the delta afterward.
    Safe for running services — it only drops cached bytes, not
    anonymous allocations. Does require sudo.

    Note: this is unrelated to `mlx memory purge`, which evicts KV
    caches on live mlx servers + kills orphans. Two different "purges"
    at two different layers:
      * `mlx memory purge`    — mlx-level: KV eviction + orphan cleanup
      * `mlx memory fs-cache drop` — OS-level: file page cache flush
    """
    ap = argparse.ArgumentParser(
        prog="mlx memory fs-cache",
        description="Inspect or wipe the macOS file-backed page cache",
    )
    ap.add_argument("sub", nargs="?", default="show",
                    choices=["show", "drop"],
                    help="show (default) — print cache size; "
                         "drop — run `sudo purge` and report delta")
    ap.add_argument("--yes", "-y", action="store_true",
                    help="drop: skip confirmation prompt before running sudo")
    args = ap.parse_args(argv)

    from mlxs.health import scan_pressure

    before = scan_pressure()
    b_file = before.get("file_cache_gb", 0) or 0
    b_anon = before.get("anon_gb", 0) or 0
    b_free = before.get("free_gb", 0) or 0

    print(_bold("file cache"))
    print(f"  file-backed (reclaimable)  {_cyan(f'{b_file:5.1f} GB')}  "
          + _dim("mmap of disk — safetensors, dylibs, text"))
    print(f"  anonymous   (not reclaimable) {_cyan(f'{b_anon:4.1f} GB')}  "
          + _dim("heap / stack / Metal"))
    print(f"  free (incl. reclaimable)      {_cyan(f'{b_free:4.1f} GB')}")

    if args.sub == "show":
        return 0

    # drop
    print()
    print(_yellow("drop file cache — runs `sudo purge` (requires sudo)."))
    print(_dim("  Safe for running servers — only evicts cached bytes, not heap."))
    if not args.yes:
        ans = input(_bold("proceed? [y/N] ")).strip().lower()
        if ans not in ("y", "yes"):
            print(_dim("aborted"))
            return 0

    import time as _time
    t0 = _time.time()
    print(_dim("  running sudo purge ..."))
    try:
        rc = subprocess.call(["sudo", "purge"])
    except FileNotFoundError:
        print(_red("  sudo or purge not found on PATH"), file=sys.stderr)
        return 1
    dt = _time.time() - t0
    if rc != 0:
        print(_red(f"  purge exited {rc}"), file=sys.stderr)
        return rc

    after = scan_pressure()
    a_file = after.get("file_cache_gb", 0) or 0
    a_anon = after.get("anon_gb", 0) or 0
    a_free = after.get("free_gb", 0) or 0

    def _delta(before: float, after: float) -> str:
        d = after - before
        if abs(d) < 0.05:
            return _dim(f"{after:5.1f} GB (Δ ~0)")
        arrow = _green(f"-{-d:.1f}") if d < 0 else _red(f"+{d:.1f}")
        return f"{after:5.1f} GB  (Δ {arrow})"

    print()
    print(_bold(f"after — took {dt:.1f}s"))
    print(f"  file-backed  {_delta(b_file, a_file)}")
    print(f"  anonymous    {_delta(b_anon, a_anon)}")
    print(f"  free         {_delta(b_free, a_free)}")
    freed = b_file - a_file
    if freed > 0.05:
        print()
        print(_green(f"dropped ~{freed:.1f} GB of file cache"))
    return 0


def _cmd_memory_purge(argv: list[str]) -> int:
    """`mlx memory purge` — free memory from model-related / suspect processes.

    Two actions, applied in order:
      1. Tracked live servers: POST /v1/cache/evict to drop KV cache. The
         process keeps running; only the cached prompt memory is released.
      2. Suspect / orphan / stale-pidfile ghosts (from mlxs.health.scan_ghosts):
         SIGTERM the orphan, escalate to SIGKILL after 5s, remove stale files.

    Never touches a healthy tracked server's process, and never signals
    anything that doesn't match the canonical server pattern. Add --yes to
    skip the confirmation prompt, --dry to preview.
    """
    ap = argparse.ArgumentParser(
        prog="mlx memory purge",
        description="Evict caches on tracked servers + kill suspect/orphan processes",
    )
    ap.add_argument("--dry", action="store_true", help="show the plan, don't act")
    ap.add_argument("--yes", "-y", action="store_true", help="skip confirmation")
    ap.add_argument("--no-evict", action="store_true",
                    help="skip /v1/cache/evict on tracked servers")
    ap.add_argument("--no-kill", action="store_true",
                    help="skip SIGTERM on orphan processes")
    args = ap.parse_args(argv)

    import json as _json
    import signal as _signal
    import time as _time
    import urllib.request as _ureq
    import urllib.error as _uerr
    from mlxs import health as _h

    servers = _find_servers()
    report = _h.health_report()
    ghosts = report.get("ghosts", {}).get("items", [])

    # Plan: tracked cache evictions.
    evict_plan: list[dict] = []
    if not args.no_evict:
        for s in servers:
            port = s.get("port")
            if not port or not str(port).isdigit():
                continue
            # Skip proxies — they don't carry a KV cache.
            if s.get("kind") == "proxy":
                continue
            evict_plan.append({
                "alias": _shortname_for(s.get("model", "") or "?"),
                "port": int(port),
                "pid": s.get("pid"),
            })

    # Plan: kill orphans, remove stale pidfiles. Leave missing_after_start
    # alone — the pid is gone; there's nothing to purge.
    kill_plan: list[dict] = []
    rm_plan: list[dict] = []
    if not args.no_kill:
        for it in ghosts:
            kind = it.get("kind")
            if kind in ("orphan_mlx_process", "unknown_port_owner"):
                kill_plan.append(it)
            elif kind == "stale_pidfile":
                rm_plan.append(it)

    if not evict_plan and not kill_plan and not rm_plan:
        print(_green("nothing to purge") + _dim("  (no tracked servers, no ghosts)"))
        return 0

    # Dry / preview.
    print(_bold("mlx memory purge — plan:"))
    for ev in evict_plan:
        pid_s = str(ev["pid"])
        print(f"  {_cyan('evict cache')} {ev['alias']}:{ev['port']}  "
              f"{_dim('(pid ' + pid_s + ')')}")
    for it in kill_plan:
        extra = f"port {it.get('port')} " if it.get("port") else ""
        tail = (it.get("args") or "")[:80]
        print(f"  {_yellow('SIGTERM')}     pid {it.get('pid')}  {extra}{_dim(tail)}")
    for it in rm_plan:
        pid_s = str(it.get("pid"))
        print(f"  {_yellow('rm')}          {it.get('path')}  {_dim('(pid ' + pid_s + ')')}")

    if args.dry:
        return 0

    if not args.yes:
        print()
        ans = input(_bold("proceed? [y/N] ")).strip().lower()
        if ans not in ("y", "yes"):
            print(_dim("aborted"))
            return 0

    print()
    total_freed_tokens = 0
    evicted_ok = 0
    killed = 0
    removed = 0

    # 1) Evict caches on live servers (non-destructive).
    for ev in evict_plan:
        url = f"http://127.0.0.1:{ev['port']}/v1/cache/evict"
        try:
            req = _ureq.Request(
                url, data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _ureq.urlopen(req, timeout=10) as resp:
                body = _json.loads(resp.read())
            dropped = int(body.get("tokens_dropped", 0))
            total_freed_tokens += dropped
            evicted_ok += 1
            _h.append_health_event({
                "action": "cache_evict",
                "port": ev["port"],
                "alias": ev["alias"],
                "tokens_dropped": dropped,
            })
            print(f"  {_green('evicted')}  {ev['alias']}:{ev['port']}  "
                  f"{_dim(f'dropped {dropped} tokens')}")
        except _uerr.HTTPError as e:
            if e.code == 404:
                print(f"  {_dim('skipped')}   {ev['alias']}:{ev['port']}  "
                      f"{_dim('(server predates /v1/cache/evict)')}")
            else:
                print(f"  {_red('evict fail')} {ev['alias']}:{ev['port']}  {e}")
        except Exception as e:
            print(f"  {_red('evict err')}  {ev['alias']}:{ev['port']}  {e}")

    # 2) SIGTERM orphans with SIGKILL escalation.
    for it in kill_plan:
        pid = int(it.get("pid") or 0)
        if pid <= 0:
            continue
        try:
            os.kill(pid, _signal.SIGTERM)
        except (ProcessLookupError, PermissionError) as e:
            print(f"  {_dim('gone')}      pid {pid}  {_dim(str(e))}")
            continue
        # Wait up to 5s; escalate if it didn't exit.
        deadline = _time.time() + 5.0
        alive = True
        while _time.time() < deadline:
            try:
                os.kill(pid, 0)
            except (ProcessLookupError, PermissionError):
                alive = False
                break
            _time.sleep(0.15)
        if alive:
            try:
                os.kill(pid, _signal.SIGKILL)
                print(f"  {_red('SIGKILL')}  pid {pid}  "
                      f"{_dim('(did not exit in 5s)')}")
                esc = "SIGKILL"
            except (ProcessLookupError, PermissionError) as e:
                print(f"  {_dim('gone')}      pid {pid}  {_dim(str(e))}")
                esc = "gone"
        else:
            print(f"  {_green('stopped')}  pid {pid}")
            esc = None
        _h.append_health_event({
            "action": "purge_kill",
            "pid": pid,
            "port": it.get("port"),
            "kind": it.get("kind"),
            "escalated": esc,
            "args": (it.get("args") or "")[:200],
        })
        killed += 1

    # 3) Remove stale pidfiles.
    for it in rm_plan:
        path = Path(it.get("path") or "")
        try:
            path.unlink()
            removed += 1
            _h.append_health_event({
                "action": "purge_rm_pidfile",
                "path": str(path),
                "pid": it.get("pid"),
            })
            print(f"  {_green('removed')}  {path}")
        except OSError as e:
            print(f"  {_red('rm fail')}  {path}  {e}")

    print()
    parts = []
    if evicted_ok:
        parts.append(f"{evicted_ok} cache(s) evicted (~{total_freed_tokens} tokens)")
    if killed:
        parts.append(f"{killed} process(es) stopped")
    if removed:
        parts.append(f"{removed} stale file(s) removed")
    print(_green("purge done") + _dim(": " + ", ".join(parts) if parts else ""))
    return 0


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
    """`mlx tools` — DEVELOPER INSPECTION ONLY.

    The OpenAI schema-tool register has been removed from this system as of
    2026-04-24. The model never receives a `tools` array and never emits
    `tool_calls`. The schemas shown by this command exist for human
    inspection of the underlying handler functions; they are NOT sent to
    the model on chat or query. The cooperative grammar (`mlx chat
    --execute`) is the live path.
    """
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
    print(_bold(_yellow("Handler functions (developer inspection — NOT sent to the model)")))
    print(_dim("The schema register is poison on this system. The model uses cooperative"))
    print(_dim("grammar (`mlx chat --execute`); these handlers can be invoked from CLI or"))
    print(_dim("Python, but they are not exposed to the model as a `tools` array."))
    print()
    w = max(len(t.name) for t in tools)
    for t in tools:
        params = ", ".join(t.parameters.get("required", [])) or _dim("no required args")
        print(f"  {_cyan(t.name.ljust(w))}  {t.description}")
        print(f"  {' ' * w}  {_dim('args:')} {params}")
    print()
    print(_dim("  Detail:  mlx tools <name>"))
    print(_dim("  Run:     mlx tools <name> --run --path=/tmp   # CLI invocation, not model invocation"))
    print()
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
    if sub == "pick":
        return _context_pick(rest)

    print(_red(f"unknown: mlx context {sub}"), file=sys.stderr)
    return 2


def _context_pick(argv: list[str]) -> int:
    """`mlx context pick` — curses multi-select for the persistent stack.

    Arrows or j/k to move, space to toggle, Enter to apply. Aborts on q/ESC.
    """
    from mlxs import context as _ctx
    if argv and argv[0] in ("-h", "--help"):
        print("mlx context pick — arrow keys + space to toggle, Enter to set the stack.")
        return 0
    current = _ctx.get_stack()
    selected = _paths_pick_contexts(current)
    if selected is None:
        print(_dim("cancelled"))
        return 0
    _ctx.set_stack(selected)
    if selected:
        print(_green(f"stack: {', '.join(selected)}"))
    else:
        print(_dim("stack cleared"))
    return 0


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
    print(f"  {_cyan('mlx context pick')}              Interactive multi-select (apply to stack)")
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
        tok = _tok_int(meta.get("tokens"), max(1, p.stat().st_size // 4))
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
        legend.append(f"#N = stack position (total ≈ {sum(_tok_int(_ctx.read_meta(n).get('tokens')) for n in stack)} tok)")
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
        print(f"  {_cyan('mlx precontext build [--dry|--append|--yes|--order LIST]')}")
        print(_dim("       Interactive: pick context blocks by number/name, stack in order, save"))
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

    if sub == "build":
        return _cmd_precontext_build(rest)

    print(_red(f"unknown: mlx precontext {sub}"), file=sys.stderr)
    return 2


def _cmd_precontext_build(argv: list[str]) -> int:
    """`mlx precontext build [--dry] [--append]` — compose the precontext
    interactively from named context blocks.

    Prints every registered context with a number + char count + first-line
    preview. The user types a space- or comma-separated list of numbers
    (or names) in the order they want them stacked. The selected blocks
    get concatenated with separator comments and written as the new
    precontext.md file — replacing existing content by default, appending
    with --append.

    Tradeoff to be aware of: baking context blocks INTO the precontext
    decouples them. Editing `~/.mlx/context/<name>.md` after a build
    won't propagate to the precontext until you re-run `build`. If you
    want live-linked composition instead, use `mlx context stack set a,b,c`.
    """
    from mlxs import context as _ctx

    ap = argparse.ArgumentParser(
        prog="mlx precontext build",
        description="Interactively compose the precontext from named context blocks",
    )
    ap.add_argument("--dry", action="store_true",
                    help="preview the composed precontext; do not write")
    ap.add_argument("--append", action="store_true",
                    help="append to the existing precontext instead of replacing")
    ap.add_argument("--yes", "-y", action="store_true",
                    help="skip the final confirmation prompt")
    ap.add_argument("--order", default=None,
                    help="non-interactive: comma-separated list of numbers/names "
                         "in the order to stack (e.g. '3,1,5' or 'mission,rules,tone')")
    args = ap.parse_args(argv)

    # Gather context inventory.
    paths = _ctx.list_contexts()
    if not paths:
        print(_red("no context blocks to build from"), file=sys.stderr)
        print(_dim("  create one with: mlx context new <name>"), file=sys.stderr)
        return 1

    # Build a parallel list of name + size + title for display and picking.
    rows: list[dict] = []
    for p in paths:
        name = p.stem
        try:
            body = p.read_text(encoding="utf-8")
        except OSError:
            body = ""
        title = _ctx.first_line_title(p).strip()
        rows.append({
            "name": name,
            "path": p,
            "size": len(body),
            "title": title,
            "body": body,
        })

    # Display.
    print(_bold(_yellow("mlx precontext build")) +
          _dim(f"  — {len(rows)} context(s) available"))
    print()
    name_w = max(len(r["name"]) for r in rows)
    for i, r in enumerate(rows, start=1):
        title_preview = (r["title"] or "").replace("\n", " ")[:60]
        size_str = f"{r['size']:>6,}"
        print(f"  {_dim(f'{i:>2}.')} {_cyan(r['name'].ljust(name_w))}  "
              f"{_dim(size_str)}  {_dim(title_preview)}")
    print()

    existing = _ctx.get_precontext() or ""
    if existing:
        print(_dim(f"  current precontext: {len(existing):,} chars "
                   + ("(will be replaced)" if not args.append else "(will be extended)")))
        print()

    # Resolution helper: user-entered token → row index.
    name_to_idx = {r["name"]: i for i, r in enumerate(rows)}

    def _resolve(tok: str) -> int | None:
        tok = tok.strip()
        if not tok:
            return None
        if tok.isdigit():
            k = int(tok) - 1
            return k if 0 <= k < len(rows) else None
        return name_to_idx.get(tok)

    # Selection: interactive prompt by default, --order for scripting.
    if args.order is not None:
        raw = args.order
    else:
        print(_dim("Enter numbers or names in order, separated by space or comma."))
        print(_dim("  Example: '3 1 5'   or: 'mission,rules,tone'   (empty = cancel)"))
        try:
            raw = input(_bold("order > ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            print(_dim("cancelled"))
            return 0

    if not raw:
        print(_dim("cancelled (empty selection)"))
        return 0

    # Tokenize: support space- and comma-separated; preserve user order.
    tokens = [t for t in raw.replace(",", " ").split() if t]
    selected: list[int] = []
    seen: set[int] = set()
    bad: list[str] = []
    for t in tokens:
        idx = _resolve(t)
        if idx is None:
            bad.append(t)
            continue
        if idx in seen:
            print(_yellow(f"  (skipping duplicate: {rows[idx]['name']})"))
            continue
        selected.append(idx)
        seen.add(idx)
    if bad:
        print(_red(f"unknown: {', '.join(bad)}"), file=sys.stderr)
        return 1
    if not selected:
        print(_dim("cancelled (no valid selections)"))
        return 0

    # Compose: blank line + a separator comment between blocks so the
    # model can see the block boundaries, and so the precontext is
    # still human-readable when you `mlx precontext show`.
    def _compose(indices: list[int]) -> str:
        parts: list[str] = []
        for i in indices:
            r = rows[i]
            body = r["body"].strip("\n")
            if not body:
                continue
            parts.append(f"<!-- precontext block: {r['name']} -->\n{body}\n")
        return "\n".join(parts).rstrip() + "\n"

    composed = _compose(selected)
    final = (existing.rstrip() + "\n\n" + composed) if (args.append and existing) else composed

    # Preview.
    print()
    print(_bold("preview") + _dim(f"  ({len(final):,} chars  ·  "
                                    f"{len(selected)} block(s))"))
    for i in selected:
        r = rows[i]
        print(f"  {_green('+')} {_cyan(r['name'].ljust(name_w))}  "
              + _dim(f"{r['size']:>6,} chars"))
    print()

    # First ~10 lines for a visual sanity check.
    head = final.splitlines()[:10]
    for ln in head:
        print(_dim(f"  │ {ln[:100]}"))
    if len(final.splitlines()) > 10:
        print(_dim(f"  │ … ({len(final.splitlines()) - 10} more line(s))"))

    if args.dry:
        print()
        print(_dim("--dry: no write"))
        return 0

    # Confirm + write.
    if not args.yes:
        print()
        verb = "append to" if args.append else "replace"
        try:
            ans = input(_bold(f"{verb} precontext with this? [y/N] ")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            print(_dim("cancelled"))
            return 0
        if ans not in ("y", "yes"):
            print(_dim("cancelled"))
            return 0

    _ctx.set_precontext(final)
    print(_green(f"✓ precontext written ({len(final):,} chars, {len(selected)} block(s))"))
    print(_dim(f"  {_ctx.precontext_path()}"))
    return 0


def _cmd_tool(argv: list[str]) -> int:
    """`mlx tool` — DEVELOPER COMMAND. Schema-tool wizard.

    The OpenAI schema-tool register has been removed from this system. Tools
    scaffolded by this wizard are NOT sent to the model. They remain
    callable from Python or via `mlx tools <name> --run` for developer
    use. To extend what the model can DO, prefer one of:

      • Add a CLI subcommand (so the model can backtick it via `--execute`)
      • Add a context block (`mlx context stack add NAME` injects it)
      • Add a substrate hook (pool, signal source, persona)

    See LLAMA.md → "Cooperative grammar" for the live path.
    """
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
    print(_bold("Context blocks:") + _dim("  (Enter on empty selection to skip)"))
    import mlxs.context as _ctx
    default_ctx = _ctx.get_default() or ""
    selected = _paths_pick_contexts([default_ctx] if default_ctx else [])
    if selected is None:
        return 130
    context_input = ",".join(selected)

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

        # The server will reject cache/load with 409 on a model mismatch (the
        # cache-model-match constraint), so fail fast here with a clearer
        # error instead of letting the KV load bounce.
        ok, sa, pa = _server_matches_pool(port, cfg)
        if not ok:
            print(_red(f"[discourse] running server :{port} is on {sa!r}, "
                       f"but pool {args.pool!r} is bound to {pa!r}"),
                  file=sys.stderr)
            print(_dim("  stop the server or pick a pool on the matching model"),
                  file=sys.stderr)
            return 1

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


def _server_matches_pool(port: int, pool_cfg: dict) -> tuple[bool, str, str]:
    """Is the running server on `port` compatible with this pool's bound model?

    Returns (matches, server_alias, pool_alias). Permissive — when either
    side is unknown (empty / "?") we return True so we don't block on
    missing metadata. Uses raw-path equality first (fastest, most
    authoritative), then registry-level alias equality. Bare basename matches
    on unregistered local paths are NOT trusted to avoid false positives
    (e.g. two different /.../current dirs collapsing to the same shortname).
    """
    from mlxs.models_registry import by_alias, by_repo

    def _norm(s: str | None) -> str:
        return (s or "").strip().rstrip("/")

    pool_model = _norm(pool_cfg.get("model"))
    if not pool_model:
        return True, "", ""
    server_model = ""
    for s in _find_servers():
        if str(s.get("port")) == str(port) and s.get("kind", "serve") == "serve":
            server_model = _norm(s.get("model"))
            break
    if not server_model or server_model == "?":
        return True, "", _shortname_for(pool_model)
    if server_model == pool_model:
        sa = _shortname_for(server_model)
        return True, sa, sa
    # Registry-level equivalence: both sides resolve to the same preset.
    sp = by_alias(server_model) or by_repo(server_model)
    pp = by_alias(pool_model) or by_repo(pool_model)
    if sp and pp and sp.alias == pp.alias:
        return True, sp.alias, pp.alias
    # Asymmetric: registered vs unregistered — they can't be the same model.
    # Symmetric unregistered: different raw strings, different paths. Don't
    # trust the basename fallback in _shortname_for for equality.
    return False, _shortname_for(server_model), _shortname_for(pool_model)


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
        print(f"  {_cyan('mlx pool list [--loaded]')}             List pools + last-activation; --loaded filters to those resident in a server's LRU")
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
        print(f"  {_cyan('mlx pool warm NAME [--port P]')}        Activate then evict — pre-stage for fast re-attach")
        print(f"  {_cyan('mlx pool build NAME')}                  Interactive context picker — set the stack for a pool")
        print(f"  {_cyan('mlx pool stack NAME')}                  Show the precontext + project-linked stack this pool carries")
        print(f"  {_cyan('mlx pool remove NAME [--delete-drive]')} Unregister (and optionally delete)")
        print(f"  {_cyan('mlx pool autosave {start|stop|status} [--interval N]')}")
        print(f"    {_dim('Background daemon; periodic save of every pool with an active session.')}")
        return 0

    sub = argv[0]
    rest = argv[1:]

    if sub == "list":
        ap = argparse.ArgumentParser(prog="mlx pool list", add_help=False)
        ap.add_argument("--loaded", action="store_true",
                        help="show only pools currently resident in a server's LRU")
        ap.add_argument("-h", "--help", action="store_true")
        list_args = ap.parse_args(rest)
        if list_args.help:
            return _cmd_pool([])
        names = _pools.list_pools()
        if not names:
            print(_dim("no pools yet — try:  mlx pool new <name> --kind discourse"))
            return 0

        # Loaded heuristic: a pool is considered "loaded" if its
        # last_activated_at is AFTER its last_parked_at AND the pool's
        # bound model matches some running server. We can't ask the
        # server "do you have pool X in LRU" (the /v1/cache/status
        # endpoint only exposes aggregate stats), so this is a
        # best-effort view. A false positive happens if the pool's
        # entry was LRU-evicted under pressure without anyone calling
        # `mlx pool park`; a false negative happens if someone activated
        # it via a raw /v1/cache/load bypassing the registry. Neither
        # is catastrophic — `mlx pool info NAME` shows the full state.
        servers = [s for s in _find_servers() if s.get("kind") == "serve"]
        live_models = {s.get("model", "") for s in servers}

        def _is_loaded(cfg: dict) -> bool:
            la = cfg.get("last_activated_at") or 0
            lp = cfg.get("last_parked_at") or 0
            if la <= lp:
                return False
            if not la:
                return False
            # Model match to any running server — if no server is running
            # the cache can't be loaded at all.
            return cfg.get("model", "") in live_models

        # Filter to loaded if asked.
        rows: list[tuple[str, dict, bool]] = []
        for n in names:
            cfg = _pools.read(n) or {}
            loaded = _is_loaded(cfg)
            if list_args.loaded and not loaded:
                continue
            rows.append((n, cfg, loaded))
        if not rows:
            print(_dim("no loaded pools — try:  mlx pool activate <name>"))
            return 0

        name_w = max(len(n) for n, _, _ in rows)
        import datetime as _dt
        # Header: add a live-state column when we'd otherwise show it
        head = ("  " + "name".ljust(name_w) +
                "   live   kind       model                       tokens   last-active    drive")
        print(_bold(head))
        for n, cfg, loaded in rows:
            kind = cfg.get("kind", "ad-hoc")
            model = _shortname_for(cfg.get("model", "") or "")
            tok = int(cfg.get("tokens", 0) or 0)
            last_act = cfg.get("last_activated_at")
            when = _dt.datetime.fromtimestamp(last_act).strftime("%m-%d %H:%M") if last_act else "-"
            drive = cfg.get("drive_path", "")
            drive_ok = Path(drive).exists() if drive else False
            drive_tag = _green("✓") if drive_ok else _dim("·")
            live_tag = _green("●") if loaded else _dim("·")
            print(f"  {_cyan(n.ljust(name_w))}   {live_tag:6s} {_magenta(kind):10s} "
                  f"{(model or '-'):27s}  {tok:>7}   {_dim(when):12s}  {drive_tag}")
        if list_args.loaded:
            print(_dim(f"  ({len(rows)} loaded · heuristic: last_activated_at > last_parked_at + model match)"))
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
        host, port = target

        # Model-match guard — the server returns 409 on cache/load mismatch
        # (cache-model-match). Fail fast here with a clearer error.
        ok, sa, pa = _server_matches_pool(port, cfg)
        if not ok:
            print(_red(f"[pool] running server :{port} is on {sa!r}, "
                       f"but pool {args.name!r} is bound to {pa!r}"),
                  file=sys.stderr)
            print(_dim("  stop the server or activate a pool on the matching model"),
                  file=sys.stderr)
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

    if sub == "warm":
        # Pre-stage a pool: load the KV from drive, then immediately evict
        # from LRU so the server doesn't pay the memory cost until a chat
        # attaches. Re-activation from the same drive file is then fast
        # (pages still in the OS file cache).
        #
        # Deliberately *activate + evict* rather than *activate + park*:
        # `park` = save + evict, and after a fresh activate the in-memory
        # cache already matches drive, so save would be a redundant write.
        ap = argparse.ArgumentParser(prog="mlx pool warm", add_help=False)
        ap.add_argument("name")
        ap.add_argument("--port", default=None)
        ap.add_argument("-h", "--help", action="store_true")
        args = ap.parse_args(rest)
        if args.help:
            return _cmd_pool([])
        if not _pools.exists(args.name):
            print(_red(f"no such pool: {args.name!r}"), file=sys.stderr)
            return 1

        activate_argv = ["activate", args.name]
        if args.port:
            activate_argv += ["--port", str(args.port)]
        rc = _cmd_pool(activate_argv)
        if rc != 0:
            print(_red(f"[warm] activate failed ({rc}) — not evicting"), file=sys.stderr)
            return rc

        evict_argv = ["evict", args.name]
        if args.port:
            evict_argv += ["--port", str(args.port)]
        rc = _cmd_pool(evict_argv)
        if rc != 0:
            # Evict failed but activate succeeded — the pool is still
            # loaded. Not a hard error; just report.
            print(_yellow(f"[warm] activated but evict failed ({rc}) — "
                          f"pool is live in LRU, not parked"),
                  file=sys.stderr)
            return rc
        print(_green(f"[pool] warmed {args.name}")
              + _dim("  (loaded → evicted; safetensors + file-cache stay resident for fast re-activate)"))
        return 0

    if sub == "stack":
        # Show every layer that would be applied if this pool were
        # attached to a chat session: the always-on precontext, the
        # pool's project-linked stack (if any), and — for comparison —
        # whatever's currently set globally. Especially useful when you
        # build a pool by layering `mlx precontext` + `mlx context`
        # blocks and want to verify what's actually in it.
        ap = argparse.ArgumentParser(prog="mlx pool stack", add_help=False)
        ap.add_argument("name")
        ap.add_argument("-h", "--help", action="store_true")
        args = ap.parse_args(rest)
        if args.help:
            return _cmd_pool([])
        cfg = _pools.read(args.name)
        if cfg is None:
            print(_red(f"no such pool: {args.name!r}"), file=sys.stderr)
            return 1

        from mlxs import context as _ctx
        try:
            from mlxs import projects as _prj
        except ImportError:
            _prj = None

        print(_bold(f"Stack for pool: {args.name}"))
        print(_dim(f"  (the layers that `mlx chat --attach {args.name}` would apply)"))
        print()

        # Layer 1: precontext (always applied if set).
        pc = _ctx.get_precontext() or ""
        if pc:
            preview = pc[:80].replace("\n", " ")
            print(f"  {_magenta('precontext')}  " + _dim(f"{len(pc):,} chars")
                  + f"  {_dim(preview)}{'…' if len(pc) > 80 else ''}")
        else:
            print(f"  {_magenta('precontext')}  " + _dim("(none set — `mlx precontext edit` to add one)"))

        # Layer 2: project-linked context stack (what this pool is *supposed* to load).
        proj = cfg.get("project")
        pool_stack: list[str] = []
        if proj and _prj is not None:
            pcfg = _prj.read_config(proj)
            if pcfg is None:
                print(f"  {_magenta('project')}     {_yellow(f'→ {proj}')}  "
                      + _dim("(registry entry missing!)"))
            else:
                pool_stack = list(pcfg.get("stack") or [])
                print(f"  {_magenta('project')}     {_cyan(proj)}")
        else:
            print(f"  {_magenta('project')}     " + _dim("(no project linkage — stack comes from global or --stack)"))

        # The pool's intended stack, expanded with size + first-line preview.
        if pool_stack:
            print(f"  {_magenta('pool stack')}  " + _dim(f"{len(pool_stack)} layer(s) via project"))
            for i, cname in enumerate(pool_stack, start=1):
                body = _ctx.read_context(cname)
                if body is None:
                    print(f"    {_dim(f'{i}.')} {_red(cname)}  "
                          + _dim("(missing — context has been deleted)"))
                    continue
                preview = body.split("\n", 1)[0][:80]
                print(f"    {_dim(f'{i}.')} {_cyan(cname):20s}  "
                      + _dim(f"{len(body):,} chars")
                      + f"  {_dim(preview)}{'…' if len(body) > 80 else ''}")
        else:
            print(f"  {_magenta('pool stack')}  " + _dim("(empty — no project stack defined)"))

        # Layer 3: current global stack — may differ from the pool's
        # intended stack if someone ran `mlx context stack set ...` since.
        # Highlight the divergence because that's the subtle bug: the
        # pool says "I want stack A/B/C" but the live chat session would
        # see whatever's globally set.
        global_stack = _ctx.get_stack() or []
        if global_stack == pool_stack:
            print(f"  {_magenta('current')}     " + _dim("global matches pool — no override"))
        else:
            print(f"  {_magenta('current')}     " + _yellow(f"{', '.join(global_stack) or '(empty)'}"))
            print(_dim("              ^ global stack differs from this pool's intended stack."))
            print(_dim(f"              `mlx chat --attach {args.name}` will re-apply the pool's stack."))

        # Summary: concatenated char count so user has a "how big is the
        # effective system prompt" answer.
        total = len(pc)
        for cname in pool_stack:
            body = _ctx.read_context(cname) or ""
            total += len(body)
        if total > 0:
            print()
            print(_dim(f"  effective system-prompt size: {total:,} chars "
                       f"({len(pc):,} precontext + {total - len(pc):,} stack)"))
        return 0

    if sub == "build":
        # Interactive context picker that sets the context stack for a named pool.
        # The selected contexts are stored on the pool config itself (pool["stack"])
        # and applied automatically when the pool is attached via `mlx chat --attach`.
        ap = argparse.ArgumentParser(prog="mlx pool build", add_help=False)
        ap.add_argument("name", help="Pool to configure")
        ap.add_argument("-h", "--help", action="store_true")
        args = ap.parse_args(rest)
        if args.help or not rest:
            print("usage: mlx pool build NAME  — pick contexts for the pool interactively")
            print("  Opens a multi-select picker. The selected contexts are stored on the")
            print("  pool and applied automatically when activated via `mlx chat --attach`.")
            return 0

        cfg = _pools.read(args.name)
        if cfg is None:
            print(_red(f"no such pool: {args.name!r}"), file=sys.stderr)
            print(_dim("  create it first:  mlx pool new NAME"), file=sys.stderr)
            return 1

        from mlxs import context as _ctx

        # Seed picker with whatever this pool already has, else the global stack.
        pool_stack = cfg.get("stack") or _ctx.get_stack()
        print(_bold(f"mlx pool build — {args.name}"))
        print(_dim("  Pick the contexts to load when this pool is activated."))
        print(_dim("  arrow/j-k to move  ·  space to toggle  ·  Enter to apply  ·  q to cancel"))
        print()
        selected = _paths_pick_contexts(pool_stack)
        if selected is None:
            print(_dim("  cancelled"))
            return 0

        _pools.write(args.name, {**cfg, "stack": selected})
        if selected:
            print(_green(f"  pool stack set: {', '.join(selected)}"))
            print(_dim(f"  total: {sum(_tok_int(_ctx.read_meta(n).get('tokens')) for n in selected):,} tok"))
        else:
            print(_dim("  pool stack cleared"))
        return 0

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


_TRAIN_SUB_ALIASES = {
    # Quick keys for everyday work — `mlx train s` instead of `mlx train scan`
    "s":   "scan",     "scn": "scan",
    "m":   "mind",
    "a":   "aware",    "aw":  "aware",
    "au":  "auto",
    "t":   "test",
    "i":   "inhabit",  "in":  "inhabit",
    "c":   "choir",
    "g":   "graph",
    "e":   "evaluate-mind",  "ev":  "evaluate-mind",  "evaluate": "evaluate-mind",
    "o":   "observatory",    "obs": "observatory",
    "r":   "report",
    "tm":  "teach-me",       "teach": "teach-me",
    "d":   "drive",
    "h":   "help",
    "co":  "compare",        "cmp":   "compare",
    "cv":  "converse",
    "sh":  "shuffle",
    "hd":  "heads",
    "mr":  "merge",
    "sp":  "spec",
    "df":  "diff",
    "cy":  "cycle",
    "wt":  "watch",
    "pl":  "pipeline",
    "mds": "minds",
    "op":  "operator",
    "ld":  "live",
    "pg":  "propagate-grid",  "grid": "propagate-grid",
    "cp":  "corpus",
    "ts":  "tree",
    "dx":  "docs",
    "st":  "status",
    "sv":  "serve",
    "ak":  "ask",       "?":   "ask",
    "cod": "code",      "wc":  "code",
    "arch": "architect","ar":  "architect",  "rt":  "architect",
}


def _cmd_train_router(argv: list[str]) -> int:
    """Dispatch `mlx train apply|from-cache|live|report|minds|operator|...`.

    Bare `mlx train` (and `mlx train help`) renders the structured grouped
    help screen with the strange-loop banner — the CLI's table of contents.
    Back-compat: `mlx train apply` still works (legacy candidates-queue apply).
    Short aliases (s = scan, m = mind, au = auto, …) resolved up front.
    """
    if not argv or argv[0] in ("help", "-h", "--help"):
        from mlxs.train._banner import help_command
        return help_command(argv[1:] if argv else [])
    # Alias resolution
    if argv and argv[0] in _TRAIN_SUB_ALIASES:
        argv = [_TRAIN_SUB_ALIASES[argv[0]]] + argv[1:]
    if argv and argv[0] == "from-cache":
        return _cmd_train_from_cache(argv[1:])
    if argv and argv[0] == "live":
        from mlxs.train.cli import _cmd_train_live
        return _cmd_train_live(argv[1:])
    if argv and argv[0] == "report":
        from mlxs.train.cli import _cmd_train_report
        return _cmd_train_report(argv[1:])
    if argv and argv[0] == "minds":
        from mlxs.train.minds import _cmd_train_minds
        return _cmd_train_minds(argv[1:])
    if argv and argv[0] == "operator":
        from mlxs.train.operator import _cmd_train_operator
        return _cmd_train_operator(argv[1:])
    if argv and argv[0] == "inhabit":
        from mlxs.train.inhabit import _cmd_train_inhabit
        return _cmd_train_inhabit(argv[1:])
    if argv and argv[0] == "compare":
        from mlxs.train.inhabit import _cmd_train_compare
        return _cmd_train_compare(argv[1:])
    if argv and argv[0] == "choir":
        from mlxs.train.inhabit import _cmd_train_choir
        return _cmd_train_choir(argv[1:])
    if argv and argv[0] == "test":
        from mlxs.train.tests.runner import run_all
        return run_all()
    if argv and argv[0] == "heads":
        from mlxs.train.heads import _cmd_train_heads
        return _cmd_train_heads(argv[1:])
    if argv and argv[0] == "converse":
        from mlxs.train.converse import _cmd_train_converse
        return _cmd_train_converse(argv[1:])
    if argv and argv[0] == "graph":
        from mlxs.train.graph import _cmd_train_graph
        return _cmd_train_graph(argv[1:])
    if argv and argv[0] == "shuffle":
        from mlxs.train.shuffle import _cmd_train_shuffle
        return _cmd_train_shuffle(argv[1:])
    if argv and argv[0] in ("evaluate-mind", "evaluate"):
        from mlxs.train.evaluate import _cmd_train_evaluate
        return _cmd_train_evaluate(argv[1:])
    if argv and argv[0] == "merge":
        from mlxs.train.merge import _cmd_train_merge
        return _cmd_train_merge(argv[1:])
    if argv and argv[0] == "cycle":
        from mlxs.train.cycle import _cmd_train_cycle
        return _cmd_train_cycle(argv[1:])
    if argv and argv[0] == "serve":
        from mlxs.train.serve import _cmd_train_serve
        return _cmd_train_serve(argv[1:])
    if argv and argv[0] == "watch":
        from mlxs.train.watch import _cmd_train_watch
        return _cmd_train_watch(argv[1:])
    if argv and argv[0] == "spec":
        from mlxs.train.spec import _cmd_train_spec
        return _cmd_train_spec(argv[1:])
    if argv and argv[0] == "diff":
        from mlxs.train.diff import _cmd_train_diff
        return _cmd_train_diff(argv[1:])
    if argv and argv[0] == "observatory":
        from mlxs.train.observatory import _cmd_train_observatory
        return _cmd_train_observatory(argv[1:])
    if argv and argv[0] == "status":
        from mlxs.train.status import _cmd_train_status
        return _cmd_train_status(argv[1:])
    if argv and argv[0] == "auto":
        from mlxs.train.auto import _cmd_train_auto
        return _cmd_train_auto(argv[1:])
    if argv and argv[0] in ("teach-me", "teach"):
        from mlxs.train.teach import _cmd_train_teach
        return _cmd_train_teach(argv[1:])
    if argv and argv[0] in ("propagate-grid", "pgrid"):
        from mlxs.train.propagate_grid import _cmd_train_propagate_grid
        return _cmd_train_propagate_grid(argv[1:])
    if argv and argv[0] == "pipeline":
        from mlxs.train.pipeline import _cmd_train_pipeline
        return _cmd_train_pipeline(argv[1:])
    if argv and argv[0] == "aware":
        from mlxs.train.aware import _cmd_train_aware
        return _cmd_train_aware(argv[1:])
    if argv and argv[0] == "scan":
        from mlxs.train.scan import _cmd_train_scan
        return _cmd_train_scan(argv[1:])
    if argv and argv[0] == "corpus":
        from mlxs.train.corpus import _cmd_train_corpus
        return _cmd_train_corpus(argv[1:])
    if argv and argv[0] == "mind":
        from mlxs.train.cmd_mind import _cmd_train_mind
        return _cmd_train_mind(argv[1:])
    if argv and argv[0] == "drive":
        from mlxs.train.drive import _cmd_train_drive
        return _cmd_train_drive(argv[1:])
    if argv and argv[0] == "tree":
        from mlxs.train.tree import _cmd_train_tree
        return _cmd_train_tree(argv[1:])
    if argv and argv[0] == "docs":
        from mlxs.train.docs import _cmd_train_docs
        return _cmd_train_docs(argv[1:])
    if argv and argv[0] in ("ask", "?"):
        from mlxs.train.ask import _cmd_train_ask
        return _cmd_train_ask(argv[1:])
    if argv and argv[0] == "code":
        from mlxs.train.code import _cmd_train_code
        return _cmd_train_code(argv[1:])
    if argv and argv[0] == "architect":
        from mlxs.train.architect import _cmd_train_architect
        return _cmd_train_architect(argv[1:])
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


_POOL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


def _paths_valid_pool_name(name: str) -> bool:
    """Pool name becomes a registry filename stem — keep it filesystem-safe."""
    return bool(_POOL_NAME_RE.match(name))


def _paths_ask_int(prompt: str, default: str, *, min_v: int = 1,
                   max_v: int | None = None) -> int | None:
    """Ask for an int with re-prompt on invalid input. Returns the parsed int,
    or None if the default is blank and the user left it blank (caller decides)."""
    while True:
        raw = _paths_ask(prompt, default)
        if not raw:
            return int(default) if default else None
        try:
            v = int(raw)
        except ValueError:
            print(_red(f"  not an integer: {raw!r}"))
            continue
        if v < min_v:
            print(_red(f"  must be >= {min_v}"))
            continue
        if max_v is not None and v > max_v:
            print(_red(f"  must be <= {max_v}"))
            continue
        return v


def _paths_resolve_model(name: str) -> tuple[str, bool]:
    """Check a user-entered model against the registry / local filesystem.

    Returns (normalized_name, is_known). Registered aliases normalize to their
    canonical alias. Registered repos and existing local directories pass through
    unchanged. Unknown names pass through with is_known=False so the caller can
    warn or accept.
    """
    from mlxs.models_registry import by_alias, by_repo
    p = by_alias(name)
    if p:
        return p.alias, True
    p = by_repo(name)
    if p:
        return name, True
    if Path(name).is_dir():
        return name, True
    return name, False


def _paths_is_qwen_model(name: str) -> bool:
    """Qwen models carry built-in MTP heads for speculative decoding — an
    external draft model just gets in the way. Detect by alias/repo name."""
    from mlxs.models_registry import by_alias, by_repo
    p = by_alias(name) or by_repo(name)
    tag = (p.alias if p else name) or ""
    return "qwen" in tag.lower() or "qwen" in name.lower()


def _paths_pick_server() -> tuple[str, int, str] | None:
    """Pick a serve-kind server. Returns (host, port, alias) or None when no
    server is running. With multiple servers up, shows a curses single-select."""
    servers = [s for s in _find_servers() if s.get("kind", "serve") == "serve"]
    if not servers:
        return None

    def _tuple(s: dict) -> tuple[str, int, str]:
        return (s.get("host", "127.0.0.1"), int(s["port"]),
                _shortname_for(s.get("model", "") or ""))

    if len(servers) == 1:
        return _tuple(servers[0])

    labels = [
        f":{s['port']}  {_shortname_for(s.get('model', '') or '')}  (pid {s['pid']})"
        for s in servers
    ]
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return _tuple(servers[0])

    import curses as _curses

    def _loop(stdscr):
        _curses.curs_set(0)
        try:
            _curses.use_default_colors()
        except _curses.error:
            pass
        cursor = 0
        while True:
            stdscr.erase()
            h, w = stdscr.getmaxyx()
            stdscr.addnstr(0, 0,
                           "Pick a running server (up/down move | Enter confirm | q abort)",
                           max(0, w - 1), _curses.A_BOLD)
            for i, lab in enumerate(labels):
                attr = _curses.A_REVERSE if i == cursor else _curses.A_NORMAL
                y = 2 + i
                if y < h:
                    stdscr.addnstr(y, 0, f"  {lab}", max(0, w - 1), attr)
            stdscr.refresh()
            ch = stdscr.getch()
            if ch in (_curses.KEY_UP, ord("k")):
                cursor = (cursor - 1) % len(servers)
            elif ch in (_curses.KEY_DOWN, ord("j")):
                cursor = (cursor + 1) % len(servers)
            elif ch in (10, 13, _curses.KEY_ENTER):
                return cursor
            elif ch in (ord("q"), 27):
                return -1

    try:
        idx = _curses.wrapper(_loop)
    except _curses.error:
        idx = 0
    if idx is None or idx < 0:
        return None
    return _tuple(servers[idx])


def _pool_token_count(pool_cfg: dict) -> int:
    try:
        return int(pool_cfg.get("tokens") or 0)
    except (TypeError, ValueError):
        return 0


def _paths_pick_contexts(default_selected: list[str] | None = None) -> list[str] | None:
    """Multi-select context picker: arrows or j/k to move, space to toggle, Enter to confirm.

    Selection order is preserved — that order becomes the stack order, which
    matters for the `behavioral-blocks-last` cross-check. Returns the ordered
    list of selected names; empty list means "no stack". Returns None on abort.
    Shows token count + title alongside each entry. Scrolls when the list is
    taller than the terminal. Falls back to a numeric toggle prompt when curses
    can't initialize or the stream isn't a TTY.
    """
    from mlxs import context as _ctx_m
    items = [p.stem for p in _ctx_m.list_contexts()]
    if not items:
        print(_dim("  no contexts available — see `mlx context add NAME`"))
        return []

    preselected = [n for n in (default_selected or []) if n in items]

    # Prefetch preview metadata — title + token count per entry.
    previews: list[tuple[str, int]] = []
    for name in items:
        try:
            meta = _ctx_m.read_meta(name)
            title = str(meta.get("title") or meta.get("description") or "").strip()
            toks = int(meta.get("tokens") or 0)
        except Exception:
            title, toks = "", 0
        previews.append((title, toks))

    name_w = max(len(n) for n in items)

    def _fmt_row(i: int, order: list[str]) -> str:
        name = items[i]
        if name in order:
            pos = order.index(name) + 1
            mark = f"[{pos}]"
        else:
            mark = "[ ]"
        title, toks = previews[i]
        title_s = (title[:60] + "…") if len(title) > 60 else title
        meta_s = f"{toks:>5}t" + (f"  {title_s}" if title_s else "")
        return f"  {mark} {name.ljust(name_w)}  {meta_s}"

    def _numeric_fallback() -> list[str] | None:
        order: list[str] = list(preselected)
        while True:
            print()
            print(_dim("  contexts (toggle by #; selection order = stack order):"))
            for i, name in enumerate(items, 1):
                title, toks = previews[i - 1]
                if name in order:
                    pos = order.index(name) + 1
                    mark = _green(f"[{pos}]")
                else:
                    mark = _dim("[ ]")
                meta_s = f"{toks:>5}t" + (f"  {title[:60]}" if title else "")
                print(f"    {mark} {_cyan(str(i).rjust(2))}  {name.ljust(name_w)}  {meta_s}")
            if order:
                print(_dim("  stack: ") + " -> ".join(_cyan(n) for n in order))
            else:
                print(_dim("  stack: (empty)"))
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
                if not (0 <= idx < len(items)):
                    print(_red(f"  out of range: {tok}"))
                    bad = True
                    continue
                n = items[idx]
                if n in order:
                    order.remove(n)
                else:
                    order.append(n)
            if bad:
                continue

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return _numeric_fallback()

    import curses as _curses

    def _loop(stdscr):
        _curses.curs_set(0)
        try:
            _curses.use_default_colors()
        except _curses.error:
            pass
        # Start cursor on the first preselected item so Enter-accepts-defaults
        # is a single keystroke.
        cursor = items.index(preselected[0]) if preselected else 0
        order: list[str] = list(preselected)
        scroll = 0
        header = "Pick contexts - up/down or j/k move | space toggle | Enter confirm | q abort"
        subhdr = "PgUp/PgDn/Home/End navigate. Selection order becomes stack order."
        while True:
            stdscr.erase()
            h, w = stdscr.getmaxyx()
            # Reserve 4 lines for chrome (header, subhdr, blank, stack footer).
            list_rows = max(1, h - 4)
            if cursor < scroll:
                scroll = cursor
            elif cursor >= scroll + list_rows:
                scroll = cursor - list_rows + 1

            def _put(y: int, s: str, attr: int = _curses.A_NORMAL) -> None:
                if 0 <= y < h:
                    stdscr.addnstr(y, 0, s, max(0, w - 1), attr)

            _put(0, header, _curses.A_BOLD)
            _put(1, subhdr, _curses.A_DIM)
            for row_off in range(list_rows):
                i = scroll + row_off
                if i >= len(items):
                    break
                attr = _curses.A_REVERSE if i == cursor else _curses.A_NORMAL
                _put(3 + row_off, _fmt_row(i, order), attr)
            stack_s = " -> ".join(order) if order else "(empty)"
            pos_s = f"  [{cursor + 1}/{len(items)}]" if len(items) > list_rows else ""
            _put(h - 1, f"stack: {stack_s}{pos_s}")
            stdscr.refresh()
            ch = stdscr.getch()
            if ch in (_curses.KEY_UP, ord("k")):
                cursor = (cursor - 1) % len(items)
            elif ch in (_curses.KEY_DOWN, ord("j")):
                cursor = (cursor + 1) % len(items)
            elif ch == _curses.KEY_PPAGE:
                cursor = max(0, cursor - list_rows)
            elif ch == _curses.KEY_NPAGE:
                cursor = min(len(items) - 1, cursor + list_rows)
            elif ch == _curses.KEY_HOME:
                cursor = 0
            elif ch == _curses.KEY_END:
                cursor = len(items) - 1
            elif ch == ord(" "):
                n = items[cursor]
                if n in order:
                    order.remove(n)
                else:
                    order.append(n)
            elif ch in (10, 13, _curses.KEY_ENTER):
                return order
            elif ch in (ord("q"), 27):  # q / ESC
                return None

    try:
        return _curses.wrapper(_loop)
    except _curses.error:
        return _numeric_fallback()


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
    print(_dim("  Creates a pool and drops you into chat. Reuses a running server when possible."))
    print()

    from mlxs import pools as _pools_mod
    from mlxs import context as _ctx_m

    # Running server detection. With >1 server up, the picker lets the user
    # choose; with exactly one, it's auto-selected; with none, we fall through
    # to spawn-from-pool.
    picked = _paths_pick_server()
    running: tuple[str, int] | None = None
    running_alias = ""
    running_port: int | None = None
    if picked:
        _host, _port, _alias = picked
        running = (_host, _port)
        running_port = _port
        # _shortname_for returns dim-"?" for unknown repos; filter that out
        # so alias comparisons later don't see ANSI junk.
        running_alias = _alias if ("?" not in (_alias or "") and _alias) else ""
        tag = running_alias or "unknown model"
        print(_dim(f"  reusing running server on :{_port} ({tag})"))
    else:
        print(_dim("  no server running — one will be started from the pool's config"))
    print()

    # Pool name — reject duplicates AND invalid filenames up front.
    while True:
        pool = _paths_ask("Pool name")
        if not pool:
            print(_red("  pool name required"))
            continue
        if not _paths_valid_pool_name(pool):
            print(_red("  invalid name - use A-Z a-z 0-9 . _ - (first char alphanumeric, max 80)"))
            continue
        if _pools_mod.exists(pool):
            print(_red(f"  pool {pool!r} already exists — pick another name"))
            continue
        break

    # Model — default to the running server's alias; validate against the
    # registry / local filesystem; let the user force-accept an unknown name.
    default_model = running_alias or "llama"
    while True:
        raw_model = _paths_ask("Model", default_model)
        if not raw_model:
            print(_red("  model required"))
            continue
        model, known = _paths_resolve_model(raw_model)
        if known:
            break
        print(_yellow(f"  [warn] {raw_model!r} is not a registered alias and not a local dir"))
        if _paths_confirm("Use it anyway?"):
            model = raw_model
            break

    # Kind — validated against POOL_KINDS (accept legacy "training" alias).
    valid_kinds = list(_pools_mod.POOL_KINDS)
    kinds_label = "/".join(valid_kinds)
    while True:
        kind = _paths_ask(f"Kind ({kinds_label})", "discourse")
        if kind in valid_kinds or kind == "training":
            kind = _pools_mod.normalize_kind(kind)
            break
        print(_red(f"  invalid kind - expected one of: {kinds_label}"))

    # Model-mismatch guard: discourse start reuses the first healthy server
    # regardless of model, and the server enforces cache-model-match. Offer
    # to stop the running server if the user picked differently.
    if running and running_alias and running_alias.lower() != model.lower():
        print(_yellow(f"  [warn] running server is on {running_alias!r} but you chose {model!r}."))
        print(_dim("    discourse start would reuse it; the pool's KV load would be rejected."))
        if not _paths_confirm(f"Stop the server on :{running_port} first?"):
            print(_dim("  cancelled — pick the running model or stop the server"))
            return 0
        rc_stop = _cmd_stop(["--port", str(running_port)])
        if rc_stop != 0:
            print(_red("  stop failed — aborting"))
            return rc_stop
        import time as _t
        _t.sleep(1)
        running = None
        running_alias = ""

    # Draft flow:
    #  - reuse_live: draft config is frozen in the running process
    #  - qwen_mtp:   model uses built-in MTP heads; external draft is a footgun
    #  - else:       ask for model + validated int lookahead
    reuse_live = bool(running) and running_alias and running_alias.lower() == model.lower()
    qwen_mtp = _paths_is_qwen_model(model)
    draft = ""
    ndt_s = ""
    draft_kind = "model"
    if reuse_live:
        print(_dim("  existing server handles this session; skipping draft-model prompts"))
    elif qwen_mtp:
        print(_dim("  model uses built-in MTP heads; skipping external draft-model prompts"))
        draft_kind = "mtp"
    else:
        default_draft = "mlx-community/Llama-3.2-1B-Instruct-4bit" if model.lower().startswith("llama") else ""
        draft = _paths_ask(
            "Draft model (speculative decoding; blank = none)",
            default_draft,
        )
        if draft:
            ndt_v = _paths_ask_int("Draft lookahead (--num-draft-tokens)", "2",
                                   min_v=1, max_v=16)
            ndt_s = str(ndt_v) if ndt_v is not None else ""
        else:
            draft_kind = "none"

    # Context stack — pick via multi-select, then verify each entry is
    # readable before we hand it to `discourse start`.
    default_stack = "llama-local" if model.lower().startswith("llama") else ""
    selected = _paths_pick_contexts([default_stack] if default_stack else [])
    if selected is None:
        print(_dim("  cancelled"))
        return 0
    missing = [n for n in selected if _ctx_m.read_context(n) is None]
    if missing:
        print(_red(f"  unreadable context(s): {', '.join(missing)}"))
        return 1

    pool_cmd = ["pool", "new", pool, "--kind", kind, "--model", model,
                "--draft-kind", draft_kind]
    if draft:
        pool_cmd += ["--draft-model", draft]
        if ndt_s:
            pool_cmd += ["--num-draft-tokens", ndt_s]

    cmd = ["discourse", "start", "--pool", pool, "--model", model, "--chat"]
    if selected:
        cmd += ["--stack", ",".join(selected)]

    session_path = _session_path(pool)

    print()
    print(_dim("  fine print:"))
    print(f"    {_green('mlx ' + ' '.join(pool_cmd))}")
    print(f"    {_green('mlx ' + ' '.join(cmd))}")
    if selected:
        print(_dim("  stack to apply:  ") + " -> ".join(_cyan(n) for n in selected))
    print(_dim(f"  session history: {session_path}"))
    print()
    if not _paths_confirm():
        print(_dim("  cancelled"))
        return 0

    # Snapshot prev stack only when we're about to change it.
    prev_stack = _ctx_m.get_stack() if selected else None

    rc_pool = _paths_run_cmd_seq([pool_cmd])
    if rc_pool != 0:
        return rc_pool
    rc_chat = _paths_run_cmd_seq([cmd])
    if rc_chat == 0 and selected:
        applied = _ctx_m.get_stack()
        if applied == selected:
            print(_dim(f"  [ok] stack persisted: {', '.join(applied)}"))
        else:
            print(_yellow(f"  [warn] stack not applied as chosen - wanted {selected}, got {applied}"))

    # Post-session cleanup — combined single-keystroke prompt. Skip save/park
    # when the pool has no KV (chat exited before any turns). Stack-restore
    # only shows up when the session actually changed the stack.
    cfg_after = _pools_mod.read(pool) or {}
    has_kv = _pool_token_count(cfg_after) > 0
    prev_differs = prev_stack is not None and prev_stack != selected
    if has_kv or prev_differs:
        options: list[str] = []
        if has_kv:
            options += ["[s]ave", "[p]ark"]
        if prev_differs:
            # Friendlier wording for the "restore to empty" case.
            options.append(
                "[r]estore-stack" if prev_stack else "[c]lear-stack"
            )
        options.append("[d]one")
        print()
        print(_dim("  post-session cleanup:"))
        while True:
            try:
                raw = input(f"  {' / '.join(options)}: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if raw in ("", "d", "done"):
                break
            did = False
            if "p" in raw and has_kv:
                _paths_run_cmd_seq([["pool", "park", pool]])
                did = True
            elif "s" in raw and has_kv:
                _paths_run_cmd_seq([["pool", "save", pool]])
                did = True
            if ("r" in raw or "c" in raw) and prev_differs:
                _ctx_m.set_stack(prev_stack or [])
                label = ", ".join(prev_stack) if prev_stack else "(cleared)"
                print(_dim(f"  [ok] stack restored: {label}"))
                did = True
            if did:
                break
            print(_red("  unknown choice"))

        if has_kv and not _POOL_AUTOSAVE_PID.exists():
            print(_dim("  tip: `mlx pool autosave start` keeps every active pool persisted"))

    # One-line summary on exit.
    stack_s = ", ".join(selected) if selected else "(none)"
    print(_dim(f"  summary: pool={pool} model={model} kind={kind} stack=[{stack_s}]"))
    return rc_chat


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


# ─── Body model: cells, mend, genome ─────────────────────────────────────

def _cmd_mend(argv: list[str]) -> int:
    """Llama-driven diagnoser cell. Reads recent failure tail; dispatches
    `mlx train code` against the source tree; auto-revert is the safety belt."""
    from mlxs.heal.mend import main as _mend_main
    return _mend_main(argv)


def _cmd_genome(argv: list[str]) -> int:
    """Heritable state — export / import / roll / list / diff / lineage."""
    from mlxs.genome import main as _genome_main
    return _genome_main(argv)


def _cmd_preflight(argv: list[str]) -> int:
    """Probe model artifacts for common failure classes before load."""
    from mlxs.preflight import main as _pf_main
    return _pf_main(argv)


def _cmd_residue(argv: list[str]) -> int:
    """Track the bugs mlxs cannot yet self-fix; review and propose capabilities."""
    from mlxs.residue import main as _res_main
    return _res_main(argv)


def _cmd_fleet(argv: list[str]) -> int:
    """The 1000-redundancy lattice — 10 mlxs × 10 startup × 10 model variants."""
    from mlxs.fleet import main as _fleet_main
    return _fleet_main(argv)


def _cmd_discover(argv: list[str]) -> int:
    """Scan for inference paths outside the hardcoded fleet — the body reaching
    outside its known substrate when MLX or its known models can't save it."""
    from mlxs.discovery import main as _disc_main
    return _disc_main(argv)


def _cmd_body(argv: list[str]) -> int:
    """One-keystroke animation of the self-healing mesh (mend + sentinel)."""
    from mlxs.body import main as _body_main
    return _body_main(argv)


# Module-level cooperate state — lives for the life of the process. No
# disk persistence; defaults rebuild on next run. The human can wipe via
# `mlx cooperate reset`. Inhabits the CLI module deliberately so all
# entry points share the same auto-tuner trajectory within a session.
_COOPERATE_STATE = None  # type: ignore[var-annotated]


def _cooperate_state():
    """Lazy singleton — only initialise if cooperate is invoked."""
    global _COOPERATE_STATE
    if _COOPERATE_STATE is None:
        from mlxs.cooperate import initial_state
        _COOPERATE_STATE = initial_state()
    return _COOPERATE_STATE


def _cmd_cooperate(argv: list[str]) -> int:
    """Monitor + reset surface for the Hofstadter/Ferrucci interpreter loop.

    The auto-tuner moves on observed outcomes only. The human watches —
    they don't set knobs.

    Subcommands:
      mlx cooperate status   show current params, recent observations,
                              adjustment log, aggregate stats
      mlx cooperate reset    wipe state; defaults rebuild from code
    """
    global _COOPERATE_STATE
    from mlxs.cooperate import params as _p
    from mlxs.cooperate.params import aggregate

    sub = argv[0] if argv else "status"
    if sub not in ("status", "reset"):
        print(_red(f"unknown subcommand: {sub}"), file=sys.stderr)
        print(_dim("usage: mlx cooperate {status|reset}"), file=sys.stderr)
        return 2

    if sub == "reset":
        _COOPERATE_STATE = _p.initial_state()
        print(_green("✓ cooperate state reset — defaults rebuilt"))
        return 0

    state = _cooperate_state()
    p = state.params
    b = state.bounds

    print(_bold(_yellow("cooperate")) + _dim("  (Hofstadter/Ferrucci interpreter loop)"))
    print()

    # Current params (read-only — bounds shown so the human can see the cage).
    print(_bold("Params") + _dim("  read-only; auto-tuner moves these"))
    print(f"  threshold        {_cyan(f'{p.threshold:.3f}')}"
          + _dim(f"   bounds [{b.threshold[0]:.2f}, {b.threshold[1]:.2f}]"))
    print(f"  budget_per_turn  {_cyan(str(p.budget_per_turn))}"
          + _dim(f"   bounds [{b.budget_per_turn[0]}, {b.budget_per_turn[1]}]"))
    print(f"  scope            {_cyan(p.scope)}")
    print(f"  examples         {_cyan(p.examples)}")
    print(f"  endpoint         {_dim(p.endpoint)}")
    print(f"  interpreter      {_dim(p.interpreter_model)}")
    print()

    # Aggregate stats first — the headline numbers.
    agg = aggregate(state)
    ok_pct = "%5.1f%%" % (agg["executed_ok_rate"] * 100)
    dec_pct = "%5.1f%%" % (agg["decline_rate"] * 100)
    mean_conf = "%.3f" % agg["mean_fired_confidence"]
    print(_bold("Aggregate") + _dim(f"  n={agg['n']} observations"))
    print(f"  executed_ok rate         {_green(ok_pct)}")
    print(f"  decline rate             {_yellow(dec_pct)}")
    print(f"  mean fired confidence    {_cyan(mean_conf)}")
    print()

    # Observations — last 10.
    print(_bold("Recent observations") + _dim("  (newest last)"))
    obs_list = list(state.history)[-10:]
    if not obs_list:
        print(_dim("  (none yet — `mlx chat` etc. would feed this loop)"))
    else:
        for o in obs_list:
            mark = {
                "executed_ok":  _green("●"),
                "executed_err": _red("●"),
                "declined":     _yellow("●"),
                "ignored":      _dim("●"),
                "no_action":    _dim("○"),
            }.get(o.outcome, "?")
            action = o.intent.action or "(no_action)"
            print(f"  {mark} {o.ts:.0f}  {action:<14}  conf={o.intent.confidence:.2f}  "
                  + _dim(o.outcome))
    print()

    # Adjustment log — every threshold move with reason.
    print(_bold("Adjustments") + _dim("  (the auto-tuner's footprints)"))
    if not state.adjustments:
        print(_dim("  (none — threshold has not moved)"))
    else:
        for a in state.adjustments:
            arrow = "↑" if a.after > a.before else "↓"
            color = _yellow if a.after > a.before else _green
            print(f"  {a.ts:.0f}  {a.field}  "
                  f"{a.before:.3f} {color(arrow)} {a.after:.3f}  "
                  + _dim(a.reason))
    print()

    return 0


def _cmd_hoffy(argv: list[str]) -> int:
    """Talk to Doug. `loops` scans the body for self-reference; `umbrella`
    prints the five organizing struts; `mirror` checks doc/code drift; any
    other input is a question for the Hofstadter persona."""
    from mlxs.hoffy import main as _hoffy_main
    return _hoffy_main(argv)


def _cmd_surface(argv: list[str]) -> int:
    """Surface every issue mlxs currently knows about — wedged processes,
    recent crashes, stuck cells, memory pressure, residue, fleet failures,
    recipe regression. One screen, all the smoke."""
    from mlxs.surface import main as _surface_main
    return _surface_main(argv)


def _cmd_evolve(argv: list[str]) -> int:
    """Darwinian evolution of the mlxs codebase. Variants in git worktrees,
    mutated by Llama, scored by tests, selected by fitness."""
    from mlxs.evolve import main as _evolve_main
    return _evolve_main(argv)


def _cmd_jetsam(argv: list[str]) -> int:
    """Cooperate with macOS jetsam — voluntarily shed memory (KV evict,
    graceful SIGTERM of largest server) before the OS forces SIGSTOP/SIGKILL."""
    from mlxs.jetsam import main as _jetsam_main
    return _jetsam_main(argv)


def _cmd_hans(argv: list[str]) -> int:
    """`mlx hans` — Claude-Code-shaped TUI for mlxs (placeholder backend).

    A prompt_toolkit application that visually matches Anthropic's
    terminal interface: header bar + scrollable transcript + input
    area + status footer, with slash palette, file mentions, tool
    blocks, and a thinking spinner. The model wiring is canned —
    every prompt comes back with a fixed acknowledgement after a
    1-second spinner. The point is the visual.

      mlx hans            launch the TUI
      mlx hans --smoke    non-interactive design dump (six frames)
      mlx hans --help     module docstring
    """
    from mlxs.hans import run as _hans_run
    return _hans_run(argv)


def _cmd_cells(argv: list[str]) -> int:
    """Show the cell mesh, or run a Cell with apoptosis-aware restart.

      mlx cells                         list every reporting cell
      mlx cells run <module> [args...]  run a cell module with backoff-restart
                                          on apoptosis (exit 2)
      mlx cells signals [--n 20]        tail recent cytokine events
    """
    if argv and argv[0] == "run":
        from mlxs.cell import CellRunner
        if len(argv) < 2:
            print(_red("usage: mlx cells run <module> [args...]"), file=sys.stderr)
            print(_dim("  e.g.  mlx cells run mlxs.heal.mend --workspace ."),
                  file=sys.stderr)
            return 2
        target = argv[1]
        return CellRunner(target=target, args=argv[2:]).run()

    if argv and argv[0] == "signals":
        from mlxs.cell import read_signals
        n = 20
        if len(argv) >= 3 and argv[1] == "--n":
            try:
                n = int(argv[2])
            except ValueError:
                pass
        events = read_signals()[-n:]
        if not events:
            print(_dim("(no signals)"))
            return 0
        for ev in events:
            print(f"  {ev.get('ts', 0):.0f}  {ev.get('kind', '?'):<20}  "
                  f"pid={ev.get('pid', '?')}  {ev}")
        return 0

    from mlxs.cell import Cell
    rows = Cell.peers()
    if not rows:
        print(_dim("(no cells reporting — start one with `mlx cells run mlxs.heal.mend` "
                   "or wire a daemon to inherit Cell)"))
        return 0
    now = time.time()
    print(_bold(_yellow("cells")))
    width = max(len(str(r.get("name", "?"))) for r in rows)
    for r in rows:
        age = now - float(r.get("ts", 0))
        marker = _green("●") if age < 30 else (_yellow("●") if age < 120 else _red("●"))
        name = str(r.get("name", "?")).ljust(width)
        pid = r.get("pid", "?")
        beats = r.get("beats", 0)
        host = r.get("host", "?")
        print(f"  {marker} {name}  pid={pid}  host={host}  beats={beats}  age={age:.1f}s")
    return 0


def _cmd_gemma(argv: list[str]) -> int:
    """`mlx gemma` — shortcut to serve the Gemma 4 Visionary model."""
    return _cmd_serve(["gemma"] + argv)


_COMMANDS = {
    "serve": _cmd_serve,
    "gemma": _cmd_gemma,
    "profiles": _cmd_profiles,
    "proxy": _cmd_proxy,
    "develop": _cmd_develop,
    "militant": _cmd_militant,  # Claude→Qwen subordinate dispatch under verbatim orders
    "code": _cmd_code,
    "generate": _cmd_gen,
    "chat": _cmd_chat,
    "query": _cmd_query,
    "benchmark": _cmd_bench,
    "ab":        _cmd_ab,          # A/B two backends on identical prompts
    "extract": _cmd_extract,
    "status": _cmd_ps,
    "servers": _cmd_servers,  # one line per server, launch details, no banner
    "server": _cmd_server,  # detail for one server
    "log": _cmd_log,
    "tail": _cmd_tail,  # stream live queries+responses across running servers
    "stop": _cmd_stop,
    "shutdowns": _cmd_shutdowns,  # why recent servers died (signal / crash / requested)
    "health":    _cmd_health,      # unified: ghosts + memory pressure + silent crashes
    "heal":      _cmd_heal,        # upward fleet restore: restart backends, start watchdog
    "start":     _cmd_start,       # idempotent: ensure <alias> is up (safe to retry)
    "restart":   _cmd_restart,     # idempotent: stop-if-running then start (safe to retry)
    "postmortem": _cmd_postmortem, # full post-mortem dump for a server death
    "heartbeat": _cmd_heartbeat,   # continuous pre-mortem sampler + live log
    "watchdog":  _cmd_watchdog,    # self-healing daemon that restarts crashed servers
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
    "execute":  _cmd_execute,  # English-named bash launcher + chat post-response menu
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
    # Body model — self-healing mesh + reproduction
    "mend":           _cmd_mend,         # Llama-driven diagnoser cell
    "genome":         _cmd_genome,       # heritable state: export/import/roll/list
    "cells":          _cmd_cells,        # show the cell mesh — last beat per cell
    "peers":          _cmd_cells,        # alias
    "preflight":      _cmd_preflight,    # probe model artifacts before load
    "residue":        _cmd_residue,      # the Godel residue tracker
    "fleet":          _cmd_fleet,        # 1000-redundancy bringup lattice
    "discover":       _cmd_discover,     # scan for unknown frameworks/models
    "body":           _cmd_body,         # start/stop/status the self-healing mesh
    "cooperate":      _cmd_cooperate,    # interpreter loop monitor (status/reset)
    "hoffy":          _cmd_hoffy,        # talk to Doug, scan loops, see the umbrella
    "surface":        _cmd_surface,      # show everything mlxs knows is wrong right now
    "evolve":         _cmd_evolve,       # darwinian evolution of the codebase
    "jetsam":         _cmd_jetsam,       # cooperate with macOS jetsam (memory pressure)
    "hans":           _cmd_hans,         # Claude-Code-shaped TUI (visual placeholder)
    "Hans":           _cmd_hans,         # case-insensitive alias for the same
    # Aliases — short forms for muscle memory
    "fix":            _cmd_mend,         # alias: mend
    "issues":         _cmd_surface,      # alias: surface
    "wrong":          _cmd_surface,      # alias: surface
    "darwin":         _cmd_evolve,       # alias: evolve
    "variants":       _cmd_evolve,       # alias: evolve
    "mutants":        _cmd_evolve,       # alias: evolve
    "pressure":       _cmd_jetsam,       # alias: jetsam
    "find":           _cmd_discover,     # alias: discover
    "scan":           _cmd_discover,     # alias: discover
    "redundancy":     _cmd_fleet,        # alias: fleet
    "lattice":        _cmd_fleet,        # alias: fleet
    "pf":             _cmd_preflight,    # alias: preflight
    "res":            _cmd_residue,      # alias: residue
    "gen":            _cmd_genome,       # alias: genome
    "dis":            _cmd_discover,     # alias: discover
    "doug":           _cmd_hoffy,        # alias: hoffy
    "hofstadter":     _cmd_hoffy,        # alias: hoffy (the formal one)
    "hof":            _cmd_hoffy,        # alias: hoffy (the abbreviation)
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
        ("server",        "Show / restart / heal a server (mlx server [alias] | restart | heal)"),
        ("log",           "Show a server's log (mlx log [alias] [-f])"),
        ("tail",          "Stream queries+responses across running servers (mlx tail [alias|port])"),
        ("stop",          "Stop a running MLX server (by PID, port, or --all)"),
        ("shutdowns",     "Show why recent servers died (signal, crash, requested)"),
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
        ("train",            "Training runner (subs: live | auto | teach-me | pipeline | propagate-grid | aware | minds | operator | observatory | status | spec | diff | inhabit | compare | choir | converse | shuffle | heads | graph | merge | cycle | evaluate-mind | serve | watch | report | test)"),
    ]),
    ("Self-awareness", [
        ("self",      "Emit a compact summary of mlxs's own source, pipe-able into a system prompt (mlx self [tree|functions|full])"),
        ("diagnose",  "Capture / list / ask-server-about local errors (mlx diagnose capture -- <cmd>; diagnose ask <id>)"),
    ]),
    ("Body model — self-healing mesh", [
        ("body",      "Animate the body — `body start` spawns mend + sentinel; `body status` / `stop` / `restart` / `logs`. Also `mlx start body`"),
        ("cooperate", "Monitor the Hofstadter/Ferrucci interpreter loop — `cooperate status` shows params, observations, adjustments; `cooperate reset` wipes state"),
        ("cells",     "Show the cell mesh; `cells run <module>` runs a Cell with apoptosis-aware backoff-restart (alias: peers)"),
        ("mend",      "Llama-driven diagnoser cell — reads failure tails, dispatches `mlx train code` with auto-revert; --debate (alias: fix)"),
        ("preflight", "Probe safetensors/config BEFORE load — catches format mismatch, missing shards, wrong dtype (alias: pf)"),
        ("residue",   "The Godel residue — what mlxs cannot yet self-fix; `residue review` asks Llama for new capabilities (alias: res)"),
        ("genome",    "Heritable state — export/import/roll/list/diff/lineage; `roll --distill`; push/pull twin-syncs (alias: gen)"),
        ("fleet",     "The 1000-redundancy bringup lattice — 10 × 10 × 10 (alias: redundancy, lattice)"),
        ("discover",  "Scan for what's actually here — every framework, every model, regardless of format (alias: find, scan, dis)"),
        ("hoffy",     "Talk to Doug. `hoffy umbrella` prints the body's five struts; `hoffy loops` scans self-references; `hoffy <question>` asks (alias: doug, hof, hofstadter)"),
        ("surface",   "Bring everything currently broken to the screen — wedged processes, fresh crashes, stale cells, memory pressure, residue, recipe regression. `--watch N` for live mode (alias: issues, wrong)"),
        ("evolve",    "Darwinian evolution of the mlxs codebase — variants in git worktrees, mutated by Llama, scored by tests; init / mutate / fitness / select / generation / list / clean (alias: darwin, variants, mutants)"),
        ("jetsam",    "Cooperate with macOS memory-pressure: WARN→surface, URGENT→evict KV, CRITICAL→graceful SIGTERM the largest server. Survive by shedding ballast (alias: pressure)"),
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
    ("hans",     "Claude-Code-shaped TUI (prompt_toolkit; visual match, placeholder backend)"),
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


def hans_main(argv: list[str] | None = None) -> int:
    """`hans` console — alias shell that wraps `mlxs`.

    `hans code [...]` → `mlx hans [...]`   (launches the TUI)
    `hans <anything>` → `mlx <anything>`   (forwards everything else)
    """
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "code":
        return main(["hans"] + argv[1:])
    return main(argv)


def gemma_main(argv: list[str] | None = None) -> int:
    """`gemma` console — shortcut to serve the Gemma 4 Visionary model."""
    argv = sys.argv[1:] if argv is None else argv
    return _cmd_serve(["gemma"] + argv)


if __name__ == "__main__":
    raise SystemExit(main())
