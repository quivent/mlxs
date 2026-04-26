"""Per-turn snapshots and the final adapter.

Layout under `~/.mlx/train/<run-stamp>/`:

    adapter_config.json                 # one file, current LoRA config
    adapter.safetensors                 # latest cumulative LoRA weights
    history.jsonl                       # one line per turn (prompt/response/method/Δ)
    turn_001.safetensors                # per-turn checkpoint (optional)
    turn_001.json                       # per-turn sidecar (signals, hyperparams)
    turn_002.{safetensors,json}
    ...

`adapter.safetensors` is overwritten each save; the per-turn files are
cumulative. The intent: you can `mlx_lm fuse --adapter-path RUN/` against
the cumulative file at any point, OR roll back to a specific turn by
pointing at `turn_NNN.safetensors`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten


def make_run_dir(root: Path | None = None) -> Path:
    root = root or (Path.home() / ".mlx" / "train")
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    d = root / stamp
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_adapter_config(run_dir: Path, *, model_repo: str,
                         num_layers: int, rank: int, scale: float,
                         dropout: float, extras: dict | None = None) -> Path:
    cfg = {
        "fine_tune_type": "lora",
        "model": model_repo,
        "num_layers": num_layers,
        "lora_parameters": {"rank": rank, "scale": scale, "dropout": dropout},
        "training": "mlx train live (per-turn, non-standard methods)",
    }
    if extras:
        cfg.update(extras)
    p = run_dir / "adapter_config.json"
    p.write_text(json.dumps(cfg, indent=2) + "\n")
    return p


def save_lora(model, path: Path) -> Path:
    flat = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(path), flat)
    return path


def save_turn(
    *,
    run_dir: Path,
    turn_idx: int,
    model,
    record: dict,
    write_safetensors: bool = True,
) -> tuple[Path | None, Path]:
    """Write turn_NNN.safetensors (optional) + turn_NNN.json."""
    base = f"turn_{turn_idx:03d}"
    sf_path: Path | None = None
    if write_safetensors:
        sf_path = save_lora(model, run_dir / f"{base}.safetensors")
    js_path = run_dir / f"{base}.json"
    js_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    # Also append a one-line summary to history.jsonl
    hist_line = {
        "turn": turn_idx,
        "ts": time.time(),
        "method": record.get("method"),
        "total_delta": record.get("total_delta"),
        "n_response_tokens": record.get("n_response_tokens"),
        "metacog_n": record.get("metacog_n"),
        "elapsed_s": record.get("elapsed_s"),
    }
    with (run_dir / "history.jsonl").open("a") as fh:
        fh.write(json.dumps(hist_line) + "\n")
    return (sf_path, js_path)
