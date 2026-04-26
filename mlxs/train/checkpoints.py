"""Named checkpoint manager.

`:checkpoint <name>` writes the current LoRA weights to
~/.mlx/train/checkpoints/<name>.safetensors, with a sidecar JSON of
metadata (run_dir, turn_idx, method, hp at save time).

`:rollback <name>` loads them back.

Independent of per-turn `turn_NNN.safetensors` — checkpoints are
deliberately named, organized by *user intent* not turn number, and
shared across sessions.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


_CHECKPOINT_DIR = Path.home() / ".mlx" / "train" / "checkpoints"


def _ensure_dir() -> Path:
    _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    return _CHECKPOINT_DIR


def list_checkpoints() -> list[dict]:
    d = _ensure_dir()
    out: list[dict] = []
    for sf in sorted(d.glob("*.safetensors")):
        meta_path = sf.with_suffix(".json")
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
            except Exception:
                pass
        out.append({
            "name": sf.stem,
            "path": str(sf),
            "size": sf.stat().st_size,
            "mtime": sf.stat().st_mtime,
            **meta,
        })
    return out


def save_checkpoint(name: str, model, *, run_dir: Path, turn_idx: int,
                    method: str | None, hp: dict | None) -> Path:
    d = _ensure_dir()
    sf_path = d / f"{name}.safetensors"
    meta_path = d / f"{name}.json"
    flat = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(sf_path), flat)
    meta_path.write_text(json.dumps({
        "name": name,
        "saved_at": time.time(),
        "saved_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_dir": str(run_dir),
        "turn_idx": int(turn_idx),
        "method": method,
        "hp": hp,
    }, indent=2) + "\n")
    return sf_path


def load_checkpoint(name: str, model) -> dict | None:
    d = _ensure_dir()
    sf_path = d / f"{name}.safetensors"
    if not sf_path.exists():
        return None
    weights = mx.load(str(sf_path))
    nested = tree_unflatten(list(weights.items()))
    model.update(nested)
    mx.eval(model.parameters())
    meta_path = d / f"{name}.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            pass
    return meta


def delete_checkpoint(name: str) -> bool:
    d = _ensure_dir()
    sf = d / f"{name}.safetensors"
    js = d / f"{name}.json"
    deleted = False
    if sf.exists():
        sf.unlink()
        deleted = True
    if js.exists():
        js.unlink()
    return deleted
