"""Serve profiles — preset flag bundles loaded from .mlx/profiles.toml.

A profile is a named bundle of `mlx serve` flags. Useful for canning
speculative-decoding configurations without typing them every time.

    mlx serve --profile default                # profile supplies model + flags
    mlx serve llama --profile spec-3b          # CLI alias wins over profile.model
    mlx profiles                               # list available profiles

Lookup order for the TOML file:
    1. $MLX_PROFILES (if set to a readable file)
    2. ~/.mlx/profiles.toml (user-level override)
    3. Repo-local .mlx/profiles.toml (walk up from this module)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:  # pragma: no cover
        tomllib = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Profile:
    name: str
    model: str | None = None
    description: str = ""
    # args value is str (value-taking flag), True (bare flag), or False (disabled)
    args: dict[str, str | bool] = field(default_factory=dict)


def _repo_profiles_path() -> Path | None:
    """Walk up from this module to find a shipped .mlx/profiles.toml."""
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        p = candidate / ".mlx" / "profiles.toml"
        if p.is_file():
            return p
    return None


def profiles_path() -> Path | None:
    """Resolve which profiles.toml will be loaded. Honor env > user > repo."""
    env = os.environ.get("MLX_PROFILES")
    if env:
        p = Path(os.path.expanduser(env))
        if p.is_file():
            return p
    user = Path(os.path.expanduser("~/.mlx/profiles.toml"))
    if user.is_file():
        return user
    return _repo_profiles_path()


def _load() -> dict[str, Profile]:
    if tomllib is None:
        return {}
    path = profiles_path()
    if path is None:
        return {}
    try:
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError):
        return {}

    out: dict[str, Profile] = {}
    profiles_table = raw.get("profiles") or {}
    if not isinstance(profiles_table, dict):
        return {}
    for name, body in profiles_table.items():
        if not isinstance(body, dict):
            continue
        model = body.get("model")
        description = body.get("description", "")
        args: dict[str, str | bool] = {}
        for k, v in body.items():
            if k in ("model", "description") or not k.startswith("-"):
                continue
            # Preserve bool (valueless flag); stringify everything else.
            args[k] = v if isinstance(v, bool) else str(v)
        out[str(name)] = Profile(
            name=str(name),
            model=str(model) if model is not None else None,
            description=str(description),
            args=args,
        )
    return out


def all_profiles() -> list[Profile]:
    return list(_load().values())


def by_name(name: str) -> Profile | None:
    return _load().get(name)
