"""Project registry — persistent association of name → model + context stack + KV snapshot lineage.

Each project lives under ~/.mlx/projects/<name>/ with:
  config.json   — {name, model, stack[], mode, created_at, updated_at}
  kv/           — per-save .safetensors + .json sidecars (timestamped)

`resume` is the unit of work-continuity: look up the project's config, start
(or attach to) a server of the matching mode + model, load the latest KV
snapshot, and apply the saved context stack. `save` snapshots the current
KV cache into the project's kv/ directory for later resume.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

_ROOT = Path.home() / ".mlx" / "projects"


def root() -> Path:
    return _ROOT


def project_dir(name: str) -> Path:
    return _ROOT / name


def exists(name: str) -> bool:
    d = project_dir(name)
    return d.is_dir() and (d / "config.json").is_file()


def list_projects() -> list[str]:
    if not _ROOT.exists():
        return []
    return sorted(
        p.name for p in _ROOT.iterdir()
        if p.is_dir() and (p / "config.json").is_file()
    )


def new_project(name: str, model: str | None = None, stack: list[str] | None = None,
                mode: str = "training") -> Path:
    d = project_dir(name)
    if exists(name):
        raise FileExistsError(f"project {name!r} already exists at {d}")
    d.mkdir(parents=True, exist_ok=True)
    (d / "kv").mkdir(parents=True, exist_ok=True)
    now = time.time()
    cfg = {
        "name": name,
        "model": model or "",
        "stack": stack or [],
        "mode": mode,
        "created_at": now,
        "updated_at": now,
    }
    (d / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return d


def read_config(name: str) -> dict | None:
    d = project_dir(name)
    if not (d / "config.json").exists():
        return None
    try:
        return json.loads((d / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None


def write_config(name: str, cfg: dict) -> None:
    d = project_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    cfg = {**cfg, "updated_at": time.time()}
    (d / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def list_snapshots(name: str) -> list[Path]:
    """Snapshots sorted newest-first by mtime."""
    d = project_dir(name) / "kv"
    if not d.exists():
        return []
    return sorted(
        (p for p in d.glob("*.safetensors") if not p.name.startswith("._")),
        key=lambda p: p.stat().st_mtime, reverse=True,
    )


def latest_snapshot(name: str) -> Path | None:
    snaps = list_snapshots(name)
    return snaps[0] if snaps else None


def snapshot_path(name: str, tag: str | None = None) -> Path:
    """Return a new kv-snapshot path for this project. Uses timestamp unless `tag` given."""
    d = project_dir(name) / "kv"
    d.mkdir(parents=True, exist_ok=True)
    if tag:
        # Sanitize
        safe = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in tag)
        return d / f"{safe}.safetensors"
    ts = time.strftime("%Y-%m-%dT%H-%M-%S")
    return d / f"{ts}.safetensors"


def remove_project(name: str) -> bool:
    d = project_dir(name)
    if not d.exists():
        return False
    shutil.rmtree(d)
    return True
