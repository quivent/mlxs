"""KV pool registry — named KV caches persisted as safetensors on drive.

A "pool" is a named, parkable slice of the server's LRU prompt cache:
  - `kind`:        training | oracle | project | ad-hoc
  - `model`:       the repo the cache was built against (layer counts must match)
  - `project`:     optional project association
  - `session`:     conversation (messages) source — defaults to the pool's own name
  - `drive_path`:  where the safetensors lives when parked
  - `tokens`:      most-recent token count (from last save)

The server knows nothing about pools. Pools live client-side in
~/.mlx/pools/<name>.json (registry) and /Volumes/X10 Pro/mlx/pools/<name>.safetensors
(parked KV, with ~/.mlx/pool-kv/ as drive-unmounted fallback).

Lifecycle is POST calls to the existing /v1/cache/{save,load} endpoints plus
the new /v1/cache/evict for the park step. No new server-side state beyond
the existing LRUPromptCache.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

_REG_DIR = Path.home() / ".mlx" / "pools"
_DRIVE_DIR = Path("/Volumes/X10 Pro/mlx/pools")
_HOME_DIR = Path.home() / ".mlx" / "pool-kv"

POOL_KINDS = ("discourse", "oracle", "project", "ad-hoc")
# Back-compat: existing pools were written with kind="training" before the
# rename. Normalize to "discourse" on read; accept on write.
_KIND_ALIASES = {"training": "discourse"}

# Speculative-decoding draft strategies. Field reserved at pool creation so
# Medusa / Eagle / MTP can join without a pool-format migration. Only "model"
# is fully wired today; others are accepted as metadata for future use.
DRAFT_KINDS = ("none", "model", "mtp", "medusa", "eagle")


def normalize_kind(k: str) -> str:
    return _KIND_ALIASES.get(k, k)


def registry_dir() -> Path:
    return _REG_DIR


def default_drive_dir() -> Path:
    """Drive-preferred storage for parked safetensors, home fallback when unmounted."""
    return _DRIVE_DIR if _DRIVE_DIR.parent.parent.exists() else _HOME_DIR


def ensure_dirs() -> None:
    _REG_DIR.mkdir(parents=True, exist_ok=True)
    default_drive_dir().mkdir(parents=True, exist_ok=True)


def registry_path(name: str) -> Path:
    return _REG_DIR / f"{name}.json"


def exists(name: str) -> bool:
    return registry_path(name).is_file()


def list_pools() -> list[str]:
    if not _REG_DIR.exists():
        return []
    return sorted(p.stem for p in _REG_DIR.glob("*.json") if not p.name.startswith("."))


def read(name: str) -> dict | None:
    p = registry_path(name)
    if not p.exists():
        return None
    try:
        cfg = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    # Normalize legacy kinds on read (training → discourse)
    if "kind" in cfg:
        cfg["kind"] = normalize_kind(cfg["kind"])
    return cfg


def write(name: str, cfg: dict) -> None:
    ensure_dirs()
    cfg = {**cfg, "updated_at": time.time()}
    registry_path(name).write_text(json.dumps(cfg, indent=2) + "\n")


def new_pool(name: str, *, kind: str = "ad-hoc", model: str = "",
             draft_model: str = "", draft_kind: str = "model",
             num_draft_tokens: int = 0,
             project: str | None = None, session: str | None = None,
             drive_path: str | None = None) -> dict:
    """Create a pool registry entry. Does not create the safetensors yet —
    that happens on first `pool save` or via `pool adopt` on an existing file.

    Draft config is baked in at creation so `mlx pool activate` can auto-spawn
    a server with the exact target+draft pair this pool was intended for,
    avoiding the layer-count mismatch on reload.

    draft_kind discriminates the speculative-decoding strategy:
        "model"   — a separate draft model (current Llama+1B-draft path)
        "mtp"     — multi-token prediction heads on the target (Qwen3.5-27B
                    path via mlxs fork)
        "medusa"  — Medusa parallel-prediction heads (not yet wired)
        "eagle"   — Eagle tree speculative decoding (not yet wired)
        "none"    — no speculative decoding (pools saved from such a server)
    draft_model carries the repo/path/adapter reference appropriate for the
    chosen kind. When draft_kind == "none", draft_model is ignored.
    """
    if exists(name):
        raise FileExistsError(f"pool {name!r} already exists")
    kind = normalize_kind(kind)
    if kind not in POOL_KINDS:
        raise ValueError(f"kind must be one of {POOL_KINDS}, got {kind!r}")
    if draft_kind not in DRAFT_KINDS:
        raise ValueError(f"draft_kind must be one of {DRAFT_KINDS}, got {draft_kind!r}")
    ensure_dirs()
    drive = Path(drive_path) if drive_path else default_drive_dir() / f"{name}.safetensors"
    now = time.time()
    cfg = {
        "name": name,
        "kind": kind,
        "model": model,
        "draft_model": draft_model,
        "draft_kind": draft_kind,
        "num_draft_tokens": int(num_draft_tokens),
        "project": project,
        "session": session or name,
        "drive_path": str(drive),
        "tokens": 0,
        "created_at": now,
        "updated_at": now,
        "last_activated_at": None,
        "last_saved_at": None,
        "last_parked_at": None,
    }
    write(name, cfg)
    return cfg


def remove(name: str, *, delete_drive: bool = False) -> bool:
    p = registry_path(name)
    if not p.exists():
        return False
    cfg = read(name) or {}
    p.unlink()
    if delete_drive and cfg.get("drive_path"):
        dp = Path(cfg["drive_path"])
        if dp.exists():
            try:
                dp.unlink()
            except OSError:
                pass
    return True


def touch_field(name: str, field: str, value=None) -> None:
    cfg = read(name) or {}
    if value is None:
        cfg[field] = time.time()
    else:
        cfg[field] = value
    write(name, cfg)


def mark_activated(name: str) -> None:
    touch_field(name, "last_activated_at")


def mark_saved(name: str, tokens: int) -> None:
    cfg = read(name) or {}
    cfg["last_saved_at"] = time.time()
    cfg["tokens"] = int(tokens)
    write(name, cfg)


def mark_parked(name: str) -> None:
    touch_field(name, "last_parked_at")


def session_file(name: str) -> Path | None:
    """Session JSON (conversation history) for this pool. None if no session
    linkage set. The session module's own search path is what actually reads
    it; we just return the convention path here.
    """
    cfg = read(name)
    if cfg is None:
        return None
    sess_name = cfg.get("session") or name
    # Mirror the session layout (drive-preferred). Import lazily to avoid cycles.
    from mlxs.cli import _SESSIONS_DIR  # noqa: PLC0415
    p = _SESSIONS_DIR / f"{sess_name}.json"
    return p if p.exists() else None
