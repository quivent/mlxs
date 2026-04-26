"""Hyperparameter preset library.

Saved as JSON at `~/.mlx/train/presets.json`:
  { "<method_name>": { "<preset_name>": {<hp dict>}, ... }, ... }

Used by REPL commands `:hp save NAME`, `:hp load NAME`, `:hp list`.
Method-scoped: each method has its own namespace of preset names.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


_DEFAULT_PATH = Path.home() / ".mlx" / "train" / "presets.json"


def _read(path: Path = _DEFAULT_PATH) -> dict[str, dict[str, dict]]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _write(data: dict, path: Path = _DEFAULT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def save_preset(method_name: str, preset_name: str, hp: dict[str, Any],
                path: Path = _DEFAULT_PATH) -> Path:
    data = _read(path)
    data.setdefault(method_name, {})[preset_name] = dict(hp)
    _write(data, path)
    return path


def load_preset(method_name: str, preset_name: str,
                path: Path = _DEFAULT_PATH) -> dict[str, Any] | None:
    data = _read(path)
    return data.get(method_name, {}).get(preset_name)


def list_presets(method_name: str | None = None,
                 path: Path = _DEFAULT_PATH) -> dict[str, list[str]]:
    data = _read(path)
    if method_name is not None:
        return {method_name: sorted(data.get(method_name, {}).keys())}
    return {m: sorted(p.keys()) for m, p in sorted(data.items())}


def delete_preset(method_name: str, preset_name: str,
                  path: Path = _DEFAULT_PATH) -> bool:
    data = _read(path)
    if method_name in data and preset_name in data[method_name]:
        del data[method_name][preset_name]
        if not data[method_name]:
            del data[method_name]
        _write(data, path)
        return True
    return False
