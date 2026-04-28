"""discovery — scan for what could save us.

If MLX fails, every fleet variant dies. If the saving model isn't in our
hardcoded list, we never try it. The body must be able to find inference
paths it didn't know it had.

Two scanners:

  scan_frameworks() — every inference runtime we can detect on this host
                      (mlx_lm, llama.cpp, ollama, vllm, transformers, …)
  scan_local_models() — every model artifact discoverable on local
                         storage, regardless of format

Then a meta-lattice across (framework × model) where framework supports
the model's format. Fleet can trial that lattice when its hardcoded
matrix is exhausted, or when MLX itself is the failure axis.

The system becomes willing to be saved by anything that emits tokens.
"""
from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path
from typing import Iterator


# ─── Frameworks we know how to launch ─────────────────────────────────────

FRAMEWORK_SPECS: list[dict] = [
    {
        "name": "mlx_lm",
        "import": "mlx_lm",
        "supports": ("mlx", "hf-safetensors"),
        "launcher": ["python", "-m", "mlx_lm.server",
                     "--model", "{path_or_repo}", "--port", "{port}"],
        "probe": "openai",
    },
    {
        "name": "llama.cpp",
        "binary": "llama-server",
        "supports": ("gguf",),
        "launcher": ["llama-server", "-m", "{path}", "--port", "{port}",
                     "--host", "127.0.0.1"],
        "probe": "openai",
    },
    {
        "name": "ollama",
        "binary": "ollama",
        "supports": ("ollama",),
        "launcher": ["ollama", "serve"],
        "probe": "ollama",
        "note": "model selection via OLLAMA_MODEL env or /api/generate body",
    },
    {
        "name": "vllm",
        "import": "vllm",
        "supports": ("hf-safetensors",),
        "launcher": ["python", "-m", "vllm.entrypoints.openai.api_server",
                     "--model", "{path_or_repo}", "--port", "{port}"],
        "probe": "openai",
    },
    {
        "name": "transformers",
        "import": "transformers",
        "supports": ("hf-safetensors",),
        "launcher": None,  # in-process only — used by the smoke probe directly
        "probe": "in_process",
        "note": "no built-in server; usable for in-process emergency inference",
    },
    {
        "name": "candle",
        "binary": "candle-server",
        "supports": ("safetensors", "gguf"),
        "launcher": ["candle-server", "--model", "{path_or_repo}",
                     "--port", "{port}"],
        "probe": "openai",
    },
    {
        "name": "exllamav2",
        "import": "exllamav2",
        "supports": ("exl2", "safetensors"),
        "launcher": None,
        "probe": "in_process",
    },
    {
        "name": "mistral.rs",
        "binary": "mistralrs-server",
        "supports": ("safetensors", "gguf"),
        "launcher": ["mistralrs-server", "--port", "{port}",
                     "plain", "-m", "{path_or_repo}"],
        "probe": "openai",
    },
]


def scan_frameworks() -> list[dict]:
    """Detect every inference runtime currently installed on this host."""
    out: list[dict] = []
    for fw in FRAMEWORK_SPECS:
        record = dict(fw)
        if "import" in fw:
            try:
                mod = importlib.import_module(fw["import"])
                ver = getattr(mod, "__version__", "?")
                record.update(available=True, version=ver,
                              source="python_module",
                              path=getattr(mod, "__file__", "?"))
            except ImportError as e:
                record.update(available=False, error=f"ImportError: {e}",
                              source="python_module")
        elif "binary" in fw:
            path = shutil.which(fw["binary"])
            record.update(available=path is not None, source="binary",
                          path=path or "")
        else:
            record.update(available=False, error="no probe configured")
        out.append(record)
    return out


# ─── Model scanning ───────────────────────────────────────────────────────

DEFAULT_SCAN_ROOTS = (
    Path.home() / ".cache" / "huggingface" / "hub",
    Path.home() / "Models",
    Path.home() / ".ollama" / "models",
    Path("/Volumes/X10 Pro/mlx/models"),
    Path("/Volumes/X10 Pro/mlx/pools"),
)

_FORMAT_HINTS: tuple[tuple[str, str], ...] = (
    ("q4", "mlx-q4"), ("4bit", "mlx-q4"),
    ("8bit", "mlx-q8"), ("q8", "mlx-q8"),
    ("bf16", "bf16"), ("fp16", "fp16"),
    ("gguf", "gguf"), ("gptq", "gptq"),
    ("awq", "awq"), ("exl2", "exl2"),
    ("lion", "lithos"),
)


def _detect_format(model_dir: Path) -> str:
    """Best-effort format guess from filenames + on-disk hints."""
    name = model_dir.name.lower()
    for hint, fmt in _FORMAT_HINTS:
        if hint in name:
            return fmt
    if list(model_dir.glob("*.lion")):
        return "lithos"
    if list(model_dir.glob("*.gguf")):
        return "gguf"
    safes = list(model_dir.glob("*.safetensors"))
    if safes:
        # Try the config quantization hint if present
        cfg = model_dir / "config.json"
        if cfg.exists():
            try:
                d = json.loads(cfg.read_text())
                qcfg = d.get("quantization_config") or {}
                bits = qcfg.get("bits") or qcfg.get("group_size")
                if bits == 4:
                    return "mlx-q4"
                if bits == 8:
                    return "mlx-q8"
                tdt = (d.get("torch_dtype") or "").lower()
                if "bf" in tdt:
                    return "bf16"
                if "16" in tdt:
                    return "fp16"
            except (OSError, json.JSONDecodeError):
                pass
        return "hf-safetensors"
    return "unknown"


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    continue
    except OSError:
        pass
    return total


def _model_dirs_in(root: Path, *, max_depth: int = 6) -> Iterator[Path]:
    """Yield directories that look like model artifacts.

    Heuristic: contains config.json (HF/MLX) OR contains *.gguf shards.
    """
    if not root.exists():
        return
    seen: set[Path] = set()

    # config.json based (HF / MLX)
    try:
        for cfg in root.rglob("config.json"):
            try:
                d = cfg.parent.resolve()
                # Skip likely non-model dirs (e.g. configs in pkg sources)
                if any(part in {"node_modules", "__pycache__"} for part in d.parts):
                    continue
                if d not in seen:
                    seen.add(d)
                    yield d
            except OSError:
                continue
    except OSError:
        pass

    # gguf based (llama.cpp / lmstudio / ollama)
    try:
        for gguf in root.rglob("*.gguf"):
            try:
                d = gguf.parent.resolve()
                if d not in seen:
                    seen.add(d)
                    yield d
            except OSError:
                continue
    except OSError:
        pass


def _hf_repo_from_cache_dir(model_dir: Path) -> str | None:
    """If model_dir is a HuggingFace cache snapshot, infer the repo id."""
    parts = model_dir.parts
    for i, part in enumerate(parts):
        if part.startswith("models--"):
            return part[len("models--"):].replace("--", "/", 1)
    return None


def scan_local_models(*, roots: tuple[Path, ...] = DEFAULT_SCAN_ROOTS,
                      min_bytes: int = 50 * 1024 * 1024,
                      max_bytes: int | None = None) -> list[dict]:
    """Walk known cache + storage roots for model artifacts.

    `min_bytes`: skip dirs too small to be a real model.
    `max_bytes`: optional ceiling — drops 70B+ if we know we can't load it.
    """
    found: list[dict] = []
    seen_paths: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for d in _model_dirs_in(root):
            sp = str(d)
            if sp in seen_paths:
                continue
            seen_paths.add(sp)
            size = _dir_size_bytes(d)
            if size < min_bytes:
                continue
            if max_bytes is not None and size > max_bytes:
                continue
            fmt = _detect_format(d)
            repo = _hf_repo_from_cache_dir(d)
            entry = {
                "path": sp,
                "name": d.name,
                "format": fmt,
                "size_gb": round(size / (1024 ** 3), 2),
                "hf_repo": repo,
            }
            found.append(entry)
    found.sort(key=lambda r: r["size_gb"])
    return found


# ─── Meta-lattice (framework × model) ─────────────────────────────────────

def _format_compatible(model_format: str, framework_supports: tuple[str, ...]) -> bool:
    if model_format == "unknown":
        return True  # try anything; the smoke probe will tell us
    for s in framework_supports:
        if s == model_format:
            return True
        if s == "mlx" and model_format.startswith("mlx-"):
            return True
        if s == "hf-safetensors" and model_format in ("hf-safetensors", "fp16", "bf16"):
            return True
        if s == "safetensors" and model_format in ("hf-safetensors", "fp16", "bf16",
                                                     "gptq", "awq", "exl2"):
            return True
    return False


def build_meta_lattice(*, max_size_gb: float | None = None) -> list[dict]:
    """Cells: (framework, model) where framework supports model.format."""
    fws = [f for f in scan_frameworks() if f.get("available")]
    cap_bytes = int(max_size_gb * (1024 ** 3)) if max_size_gb else None
    models = scan_local_models(max_bytes=cap_bytes)
    cells: list[dict] = []
    for fw in fws:
        if fw.get("launcher") is None:
            continue  # in-process-only frameworks don't get lattice cells here
        for m in models:
            if not _format_compatible(m["format"], tuple(fw["supports"])):
                continue
            target = m["hf_repo"] or m["path"]
            argv_template = list(fw["launcher"])
            argv = [tok.format(path_or_repo=target, path=m["path"], port="{port}")
                    for tok in argv_template]
            cells.append({
                "framework": fw["name"],
                "model_name": m["name"],
                "model_path": m["path"],
                "model_format": m["format"],
                "model_size_gb": m["size_gb"],
                "argv_template": argv,
                "cell_id": f"{fw['name']}__{m['name']}",
            })
    return cells


# ─── CLI ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mlx discover",
                                  description="Scan for inference paths "
                                              "outside the hardcoded fleet "
                                              "lattice. The body reaching "
                                              "outside its known substrate.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("frameworks",
                    help="Inference runtimes installed on this host")

    p_models = sub.add_parser("models",
                                help="Local model artifacts of any format")
    p_models.add_argument("--max-size-gb", type=float, default=None)
    p_models.add_argument("--limit", type=int, default=50)
    p_models.add_argument("--json", action="store_true")

    p_plan = sub.add_parser("plan",
                              help="Cross-product of (framework × model)")
    p_plan.add_argument("--max-size-gb", type=float, default=None)
    p_plan.add_argument("--limit", type=int, default=30)
    p_plan.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "frameworks":
        for fw in scan_frameworks():
            ok = "✓" if fw.get("available") else "✗"
            extra = ""
            if fw.get("available"):
                if fw.get("version"):
                    extra = f"v{fw['version']}"
                elif fw.get("path"):
                    extra = fw["path"]
            else:
                extra = (fw.get("error") or "")[:60]
            print(f"  {ok} {fw['name']:<14}  supports={','.join(fw['supports']):<32}  {extra}")
        return 0

    if args.cmd == "models":
        models = scan_local_models(max_bytes=int(args.max_size_gb * (1024 ** 3))
                                    if args.max_size_gb else None)
        if args.json:
            print(json.dumps(models, indent=2))
            return 0
        if not models:
            print("(no models discovered — populate ~/.cache/huggingface/hub or set scan roots)")
            return 0
        for m in models[: args.limit]:
            tag = m["hf_repo"] or m["name"]
            print(f"  {m['size_gb']:>6.2f} GB  {m['format']:<14}  {tag}")
        if len(models) > args.limit:
            print(f"  …(+{len(models) - args.limit} more)")
        return 0

    if args.cmd == "plan":
        cells = build_meta_lattice(max_size_gb=args.max_size_gb)
        if args.json:
            print(json.dumps(cells, indent=2))
            return 0
        print(f"  meta-lattice: {len(cells)} (framework × model) cells")
        for c in cells[: args.limit]:
            print(f"  · {c['framework']:<14}  {c['model_format']:<14}  "
                  f"{c['model_size_gb']:>5.2f} GB  {c['model_name']}")
        if len(cells) > args.limit:
            print(f"  …(+{len(cells) - args.limit} more)")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
