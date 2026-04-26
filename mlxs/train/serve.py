"""mlx train serve — serve a trained adapter as an OpenAI-compatible endpoint.

Resolves the adapter name through the standard inhabit resolver, then
launches `mlx serve <model>` with `--adapter-path <run_dir>`. Either runs
in the foreground (default), or with `--print` just emits the equivalent
command for you to run yourself.

Usage:
  mlx train serve douglas_hofstadter
  mlx train serve douglas_hofstadter --port 8087
  mlx train serve douglas_hofstadter --print     # emit the command, don't run
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


def _adapter_dir_for(name_or_path: str) -> Path | None:
    """Return the *directory* that holds adapter.safetensors (not the file)."""
    from .inhabit import resolve_adapter
    sf = resolve_adapter(name_or_path)
    if sf is None:
        return None
    return sf.parent


def _resolve_model_alias_from_config(adapter_dir: Path) -> str | None:
    cfg = adapter_dir / "adapter_config.json"
    if not cfg.exists():
        return None
    try:
        import json
        d = json.loads(cfg.read_text())
        return d.get("model_alias") or d.get("model")
    except Exception:
        return None


def _cmd_train_serve(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train serve", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("name", nargs="?", help="Adapter name (mind/operator/cycle/merged) or path")
    ap.add_argument("--model", default=None,
                    help="Override the model alias (default: read from adapter_config.json)")
    ap.add_argument("--port", type=int, default=8087)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--print", action="store_true",
                    help="Print the command and exit (don't actually serve)")
    ap.add_argument("--no-mtp", action="store_true",
                    help="Disable MTP speculative decoding (forward to mlx serve)")
    ap.add_argument("--max-output", type=int, default=512)
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0
    if not args.name:
        print(_red("serve needs an adapter name"), file=sys.stderr)
        return 1

    adapter_dir = _adapter_dir_for(args.name)
    if adapter_dir is None:
        print(_red(f"adapter not found: {args.name}"), file=sys.stderr)
        return 1

    model = args.model or _resolve_model_alias_from_config(adapter_dir) or "llama-tiny"

    cmd = [
        "mlx", "serve", model,
        "--adapter-path", str(adapter_dir),
        "--port", str(args.port),
        "--host", args.host,
        "--max-output", str(args.max_output),
    ]
    if args.no_mtp:
        cmd.append("--no-mtp")

    print(_bold(_cyan("[train serve]")))
    print(_dim(f"  adapter: {adapter_dir}"))
    print(_dim(f"  model:   {model}"))
    print(_dim(f"  cmd:     {' '.join(cmd)}"))

    if args.print:
        return 0

    # Locate the `mlx` wrapper (or fall back to `python -m mlxs serve`).
    mlx_bin = shutil.which("mlx")
    if mlx_bin:
        os.execvp(mlx_bin, cmd)
    else:
        # Fall through to the python module form.
        cmd = [sys.executable, "-m", "mlxs", "serve", model,
               "--adapter-path", str(adapter_dir),
               "--port", str(args.port), "--host", args.host,
               "--max-output", str(args.max_output)]
        if args.no_mtp:
            cmd.append("--no-mtp")
        print(_dim(f"  no `mlx` on PATH; using: {' '.join(cmd)}"))
        os.execvp(sys.executable, cmd)


def _print_help() -> None:
    print(_bold("mlx train serve") + " — serve a trained adapter as an OpenAI endpoint")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train serve <adapter_name> [--model ALIAS] [--port N] [--print]")
    print()
    print(_bold(_yellow("Examples")))
    print("  mlx train serve douglas_hofstadter")
    print("  mlx train serve operator/DAW --model llama-small --port 8090")
    print("  mlx train serve merged_mean_20260425 --print     # see the command, don't run")
    print()
    print(_dim("  resolves adapters through the same lookup as `mlx train inhabit`."))
