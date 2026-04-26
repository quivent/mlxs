"""mlx train spec — spec-decode serving with a trained adapter as the draft.

The wiring problem: `mlx serve --spec-decode <draft>` takes a model
PATH/ALIAS for the draft, not a LoRA adapter. To use a trained mind /
cycle / merge result as the draft we have to fuse it to a standalone
model first.

This command does both steps in one shot:
  1. Resolve the adapter (mind / operator / cycle / merge / path).
  2. Read its `adapter_config.json` to pick the right base model alias.
  3. Fuse via `mlx_lm fuse --model X --adapter-path A --save-path F --dequantize`
     (skipped if the fused dir already exists; pass `--force` to refuse).
  4. Construct `mlx serve <target> --spec-decode <fused-path> --port N`.
  5. Run it (or `--print` to just show the command).

Default target = `llama` (Llama-3.3-70B). Default fused-output path
under `~/.mlx/models/spec/<adapter-name>/`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)


_FUSED_ROOT = Path.home() / ".mlx" / "models" / "spec"


def _adapter_metadata(adapter_dir: Path) -> dict:
    cfg = adapter_dir / "adapter_config.json"
    if not cfg.exists():
        return {}
    try:
        return json.loads(cfg.read_text())
    except Exception:
        return {}


def _build_fuse_cmd(*, model: str, adapter_dir: Path, save_path: Path,
                    dequantize: bool = True) -> list[str]:
    cmd = [
        sys.executable, "-m", "mlx_lm", "fuse",
        "--model", model,
        "--adapter-path", str(adapter_dir),
        "--save-path", str(save_path),
    ]
    if dequantize:
        cmd.append("--dequantize")
    return cmd


def _build_serve_cmd(*, target: str, fused_path: Path, port: int, host: str,
                     no_mtp: bool, num_draft_tokens: int) -> list[str]:
    mlx_bin = shutil.which("mlx")
    if mlx_bin:
        cmd = [mlx_bin, "serve", target,
               "--spec-decode", str(fused_path),
               "--num-draft-tokens", str(num_draft_tokens),
               "--port", str(port), "--host", host]
    else:
        cmd = [sys.executable, "-m", "mlxs", "serve", target,
               "--spec-decode", str(fused_path),
               "--num-draft-tokens", str(num_draft_tokens),
               "--port", str(port), "--host", host]
    if no_mtp:
        cmd.append("--no-mtp")
    return cmd


def _cmd_train_spec(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train spec", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--draft", required=False,
                    help="Adapter name (mind/operator/cycle/merge) or path — used as draft")
    ap.add_argument("--target", default="llama",
                    help="Target model alias for the verifier (default: llama = 70B)")
    ap.add_argument("--port", type=int, default=8087)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--num-draft-tokens", type=int, default=4)
    ap.add_argument("--no-mtp", action="store_true",
                    help="Disable MTP on the target (use plain spec-decode only)")
    ap.add_argument("--fused-out", default=None,
                    help="Where to put the fused draft (default: ~/.mlx/models/spec/<name>/)")
    ap.add_argument("--print", action="store_true",
                    help="Print fuse + serve commands; don't run them")
    ap.add_argument("--force-refuse", action="store_true",
                    help="Re-run the fuse step even if the output dir already exists")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0
    if not args.draft:
        print(_red("spec needs --draft <adapter>"), file=sys.stderr)
        return 1

    from .inhabit import resolve_adapter
    sf = resolve_adapter(args.draft)
    if sf is None:
        print(_red(f"adapter not found: {args.draft}"), file=sys.stderr)
        return 1
    adapter_dir = sf.parent
    meta = _adapter_metadata(adapter_dir)

    # Pick the source model the adapter was trained against.
    from mlxs.models_registry import resolve as _resolve_model
    src_alias = meta.get("model_alias") or "llama-tiny"
    src_repo = meta.get("model") or _resolve_model(src_alias)

    # Fused output path
    name = sf.parent.name
    fused = Path(args.fused_out).expanduser() if args.fused_out \
            else (_FUSED_ROOT / name)

    print(_bold(_cyan("[train spec]")))
    print(_dim(f"  draft adapter:  {adapter_dir}"))
    print(_dim(f"  base model:     {src_alias} ({src_repo})"))
    print(_dim(f"  fused → :       {fused}"))
    print(_dim(f"  target verifier:{args.target}"))
    print(_dim(f"  port:           {args.port}  ·  draft tokens: {args.num_draft_tokens}"))
    print()

    fuse_cmd = _build_fuse_cmd(model=src_repo, adapter_dir=adapter_dir, save_path=fused)
    serve_cmd = _build_serve_cmd(
        target=args.target, fused_path=fused, port=args.port, host=args.host,
        no_mtp=args.no_mtp, num_draft_tokens=args.num_draft_tokens,
    )

    print(_bold(_yellow("Fuse command")))
    print("  " + " ".join(fuse_cmd))
    print()
    print(_bold(_yellow("Serve command")))
    print("  " + " ".join(serve_cmd))
    print()

    if args.print:
        return 0

    # Step 1: fuse (skip if already exists)
    if fused.exists() and not args.force_refuse:
        print(_dim(f"  fused dir exists; skipping fuse (pass --force-refuse to redo)"))
    else:
        if fused.exists():
            print(_dim(f"  --force-refuse: removing {fused}"))
            shutil.rmtree(fused)
        fused.parent.mkdir(parents=True, exist_ok=True)
        print(_bold(_cyan("  fusing...")))
        try:
            r = subprocess.run(fuse_cmd, check=False)
        except FileNotFoundError as e:
            print(_red(f"  fuse failed to launch: {e}"), file=sys.stderr)
            return 1
        if r.returncode != 0:
            print(_red(f"  fuse exited {r.returncode}"), file=sys.stderr)
            return r.returncode
        print(_green(f"  fused → {fused}"))

    # Step 2: exec serve (replace this process)
    print(_bold(_cyan("  starting serve...")))
    os.execvp(serve_cmd[0], serve_cmd)


def _print_help() -> None:
    print(_bold("mlx train spec") + " — spec-decode serving with a trained adapter as draft")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train spec --draft <adapter> [--target <model>] [--port N] [--print]")
    print()
    print(_bold(_yellow("Examples")))
    print("  mlx train spec --draft douglas_hofstadter --target llama --port 8087")
    print("  mlx train spec --draft trio --target llama --print     # see commands; don't run")
    print("  mlx train spec --draft cycle/three_minds --num-draft-tokens 5")
    print()
    print(_dim(f"  fused models go to: ~/.mlx/models/spec/<adapter-name>/"))
