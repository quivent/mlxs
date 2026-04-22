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
    ("--max-input model",        "Max input tokens (not a CLI flag — set by model context length)"),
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


def _cmd_serve(argv: list[str]) -> int:
    # Only print help on explicit -h/--help — bare `mlx serve` starts the default model.
    if argv and argv[0] in ("-h", "--help"):
        _print_serve_help()
        return 0

    # --help-full defers to mlx-lm's own argparse help
    if argv and argv[0] == "--help-full":
        argv = ["--help"]

    # Default: background. Pass --fg / --foreground to run inline.
    foreground = bool(os.environ.get("_MLX_SERVE_FG"))
    if "--foreground" in argv or "--fg" in argv:
        foreground = True
        argv = [a for a in argv if a not in ("--foreground", "--fg")]

    from mlx_mtp.models_registry import by_alias, resolve

    # Alias as first positional: `mlx serve qwen ...` → `--model <repo> ...`
    if argv and not argv[0].startswith("-"):
        preset = by_alias(argv[0])
        if preset is not None:
            argv = ["--model", preset.repo] + argv[1:]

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
        "--spec-decode":  "--draft-model",
        "--draft":        "--draft-model",
        "--cache":        "--prompt-cache-limit",
        "--max-output":   "--max-tokens",
    }
    argv = [_FRIENDLY.get(a, a) for a in argv]

    # Warn on --max-input (no direct equivalent; context length is model-bound)
    if "--max-input" in argv:
        i = argv.index("--max-input")
        val = argv[i + 1] if i + 1 < len(argv) else "?"
        print(f"warning: --max-input is not a server flag (model-bound). Ignoring --max-input {val}.",
              file=sys.stderr)
        del argv[i:i + 2]

    # Resolve aliases passed to any --<flag> <alias> position (draft/model repos)
    for flag in ("--model", "--draft-model"):
        if flag in argv:
            i = argv.index(flag)
            if i + 1 < len(argv):
                argv[i + 1] = resolve(argv[i + 1])

    # Enable tool calling by default unless user overrides --chat-template-args
    if "--chat-template-args" not in argv:
        argv = argv + ["--chat-template-args", '{"enable_tools": true}']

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

    # Background mode: respawn self with _MLX_SERVE_FG=1, detached
    if not foreground:
        from mlx_mtp.models_registry import by_repo
        alias = None
        if "--model" in argv:
            i = argv.index("--model")
            if i + 1 < len(argv):
                p = by_repo(argv[i + 1])
                alias = p.alias if p else argv[i + 1].split("/")[-1]
        alias = alias or "server"
        log_path = Path(os.path.expanduser(f"~/.mlx/logs/serve-{alias}.log"))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "_MLX_SERVE_FG": "1"}
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "mlx_mtp", "serve", "--fg"] + argv,
                stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True, env=env,
            )
        # Wait for health
        port_hint = None
        if "--port" in argv:
            i = argv.index("--port")
            if i + 1 < len(argv):
                port_hint = argv[i + 1]
        print(_yellow(f"[mlx] starting {alias} in background (pid {proc.pid})"))
        print(_dim(f"       log:  {log_path}"))
        print(_dim(f"       stop: mlx stop {proc.pid}  |  status: mlx servers"))
        return 0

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


_SERVER_PATTERN = re.compile(
    r"(mlx_mtp\.server|mlx_mtp\.cli\b.*\bserve\b|\bmlx\s+serve\b|mlx_lm\.server|mlx_lm\s+server\b|serve_mtp\.py|mlx-qwen-mtp/server\.py)"
)


def _find_servers() -> list[dict]:
    """Return a list of running MLX server processes."""
    out = subprocess.run(
        ["ps", "-eo", "pid,args"], capture_output=True, text=True, check=True
    ).stdout.splitlines()[1:]

    servers = []
    for line in out:
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        pid_s, args = parts
        if not _SERVER_PATTERN.search(args):
            continue
        if "grep" in args:
            continue
        port_match = re.search(r"--port[= ](\d+)", args)
        model_match = re.search(r"--model[= ](\S+)", args)
        servers.append({
            "pid": int(pid_s),
            "port": port_match.group(1) if port_match else "?",
            "model": model_match.group(1) if model_match else "?",
            "args": args,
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
    # Fuzzy match: alias whose repo's basename appears in the local path
    m_lower = m.lower()
    for preset in all_presets():
        repo_base = preset.repo.split("/")[-1].lower()
        if repo_base in m_lower:
            return preset.alias
    # Last-resort: decode HF cache naming `models--org--name`
    if "--" in base:
        decoded = base.replace("models--", "").replace("--", "/", 1).replace("--", "/")
        p = by_repo(decoded)
        if p:
            return p.alias
    return base


def _render_servers(servers: list[dict], verbose: bool = False) -> None:
    rows = [(_shortname_for(s["model"]), str(s["port"]), str(s["pid"]), s) for s in servers]
    name_w = max(len(r[0]) for r in rows)
    port_w = max(len(r[1]) for r in rows)
    for name, port, pid, s in rows:
        print(f"  {_cyan(name.ljust(name_w))}  {_green(port.rjust(port_w))}  {_dim(pid)}")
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


def _server_uptime(pid: int) -> str:
    try:
        out = subprocess.check_output(["ps", "-o", "etime=", "-p", str(pid)], text=True).strip()
        return out
    except Exception:
        return "?"


def _server_health(host: str, port: int) -> dict | None:
    import json as _json
    from urllib import request
    # Probe localhost even if server binds 0.0.0.0
    for h in (host, "127.0.0.1", "localhost"):
        try:
            with request.urlopen(f"http://{h}:{port}/v1/models", timeout=2) as r:
                return _json.loads(r.read().decode())
        except Exception:
            continue
    return None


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


def _resolve_server(alias_or_port: str | None) -> tuple[str, int] | None:
    """Find a running mlx serve matching the alias. Returns (host, port) or None."""
    servers = _find_servers()
    if not servers:
        return None
    if alias_or_port and alias_or_port.isdigit():
        for s in servers:
            if s["port"] == alias_or_port:
                return ("127.0.0.1", int(alias_or_port))
        return None
    if alias_or_port:
        for s in servers:
            if _shortname_for(s["model"]) == alias_or_port:
                try:
                    return ("127.0.0.1", int(s["port"]))
                except ValueError:
                    continue
        return None
    # No hint — pick the first server
    try:
        return ("127.0.0.1", int(servers[0]["port"]))
    except ValueError:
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


def _cmd_chat(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mlx chat", description="Interactive chat against a running server")
    ap.add_argument("alias", nargs="?", help="Server alias or port (default: first running server)")
    ap.add_argument("--context", help="Path to a file prepended as system message")
    ap.add_argument("--system", help="System message (overrides --context)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--mtp", action="store_true", help="Use /v1/mtp/chat/completions endpoint")
    ap.add_argument("--no-tools", action="store_true", help="Do not send the tools list to the model")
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
    for s in servers:
        if str(s["port"]) == str(port):
            model_name = _shortname_for(s["model"])
            break

    messages: list[dict] = []
    system = args.system
    if not system and args.context:
        try:
            system = open(args.context).read()
        except OSError as e:
            print(_red(f"Could not read --context {args.context}: {e}"), file=sys.stderr)
            return 1
    if system:
        messages.append({"role": "system", "content": system})

    header = _bold(_cyan(model_name))
    if args.context:
        header += _dim(f"  [context: {args.context}]")
    if args.mtp:
        header += _dim("  [mtp]")
    # Upfront health probe
    if _server_health(host, port) is None:
        header += "  " + _red("[health: down]")
    print(header)
    print(_dim("Type 'exit' or Ctrl-D to quit.  '/clear' to reset history.  '/save FILE' to save transcript."))
    print()

    try:
        import readline  # noqa: F401 — enables line editing / history
    except ImportError:
        pass

    while True:
        try:
            user = input(_bold(_green("you: ")))
        except (EOFError, KeyboardInterrupt):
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
        tools_payload = None if args.no_tools else _tool_specs()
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

        print(_bold(_yellow(f"{model_name}: ")) + text)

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
        print()
        messages.append({"role": "assistant", "content": text})
    return 0


def _cmd_query(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="mlx query", description="One-shot query against a running server")
    ap.add_argument("alias", nargs="?", help="Server alias or port (default: first running server)")
    ap.add_argument("prompt", nargs="*", help="Prompt (words joined with spaces). If omitted, read stdin.")
    ap.add_argument("--system", help="System message")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--mtp", action="store_true", help="Use /v1/mtp/chat/completions endpoint")
    ap.add_argument("--json", action="store_true", help="Emit raw JSON response")
    ap.add_argument("--no-tools", action="store_true", help="Do not send the tools list to the model")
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
    tools_payload = None if args.no_tools else _tool_specs()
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
        f"  {_cyan('■ MLX RSS')}  {_bold(f'{_gb(mlx_rss):5.1f}')} "
        f" {_yellow('■ Other')}  {_bold(f'{_gb(other_used):5.1f}')} "
        f" {_magenta('■ Wired')}  {_bold(f'{_gb(wired):5.1f}')} "
        f" {_blue('■ Comp')}  {_bold(f'{_gb(compressed):5.1f}')} "
        f" {_dim('■ Free')}  {_bold(f'{_gb(free):5.1f}')} GB"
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


_COMMANDS = {
    "serve": _cmd_serve,
    "generate": _cmd_gen,
    "chat": _cmd_chat,
    "query": _cmd_query,
    "benchmark": _cmd_bench,
    "extract": _cmd_extract,
    "status": _cmd_ps,
    "servers": _cmd_ps,  # alias for status (list all)
    "server": _cmd_server,  # detail for one server
    "stop": _cmd_stop,
    "memory": _cmd_memory,
    "optimizations": _cmd_opts,
    "models": _cmd_models,
    "tools": _cmd_tools,
    "tool": _cmd_tool,  # singular form: add/edit/inspect/remove/run/schema
    "model": _cmd_model,  # manage persistent default
}


_SUBCOMMAND_GROUPS = [
    ("Run", [
        ("serve",         "Run MTP-enhanced OpenAI-compatible server (or --repl)"),
        ("generate",      "One-shot generation with MTP speculative decoding"),
    ]),
    ("Manage", [
        ("status",        "List running MLX servers (alias: servers)"),
        ("server",        "Show detail for one server: uptime, config, health (mlx server <alias>)"),
        ("stop",          "Stop a running MLX server (by PID, port, or --all)"),
        ("models",        "List locally cached models (HuggingFace cache)"),
        ("model",         "Manage the persistent default model (get/set/clear)"),
        ("memory",        "Show memory usage: MLX servers vs other vs free"),
    ]),
    ("Develop", [
        ("benchmark",     "Benchmark harnesses (v5 / v7 / profile / adaptive)"),
        ("extract",       "Extract MTP head weights from a Qwen3.5-27B HF checkpoint"),
        ("optimizations", "List custom optimizations with descriptions and use cases"),
        ("tools",         "List LLM-callable function tools (ls, find, grep, read, write)"),
        ("tool",          "Add / edit / inspect / remove tools (mlx tool schema for file format)"),
    ]),
]

_INTERFACE_CMDS = [
    ("chat",  "Interactive chat against a running server (mlx chat <alias>)"),
    ("query", "One-shot query against a running server (mlx query <alias> <prompt>)"),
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
        print(_red(f"Unknown subcommand: {sub!r}"), file=sys.stderr)
        print(f"Available: {', '.join(_COMMANDS)}", file=sys.stderr)
        return 2

    return _COMMANDS[sub](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
