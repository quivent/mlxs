"""Model preset aliases. Maps short names (huihui, llama, qwen-draft) to HF repos.

Used by:
    mlx serve <alias>        — launch server with that model
    mlx serve qwen --draft qwen-draft   — classical speculative decode
    mlx models               — SHORT column shows the alias
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelPreset:
    alias: str                # short name used on the CLI
    repo: str                 # HF repo id or local path
    description: str          # one-liner
    good_as_draft: bool = False  # small enough to use with --draft-model
    tags: tuple[str, ...] = field(default_factory=tuple)
    backend: str = "mlx"           # "mlx" | "llamacpp" | "lithos"
    path: str | None = None        # local path for llamacpp (.gguf file or dir) or lithos (.lion file)


_PRESETS: list[ModelPreset] = [
    # Qwen3.5 family — primary targets for MTP speculative decoding
    ModelPreset(
        alias="qwen",
        repo="~/models/Huihui-Qwen3.5-27B-abliterated-mlx-4bit",
        description="Qwen3.5-27B Huihui (abliterated) MLX 4-bit — local; default MTP target",
        tags=("qwen", "27b", "mtp", "abliterated", "local"),
    ),
    ModelPreset(
        alias="huihui",
        repo="~/models/Huihui-Qwen3.5-27B-abliterated-mlx-4bit",
        description="Qwen3.5-27B Huihui (abliterated) MLX 4-bit — local",
        tags=("qwen", "27b", "mtp", "abliterated", "local"),
    ),
    ModelPreset(
        alias="qwen-small",
        repo="mlx-community/Qwen3.5-2B-4bit",
        description="Qwen3.5-2B 4-bit",
        good_as_draft=True,
        tags=("qwen", "2b"),
    ),
    ModelPreset(
        alias="qwen-tiny",
        repo="mlx-community/Qwen3-0.6B-4bit",
        description="Qwen3-0.6B 4-bit",
        good_as_draft=True,
        tags=("qwen", "0.6b"),
    ),
    ModelPreset(
        alias="qwen-draft",
        repo="mlx-community/Qwen3.5-0.8B-MLX-4bit",
        description="Qwen3.5-0.8B 4-bit — ideal --draft-model for qwen/huihui",
        good_as_draft=True,
        tags=("qwen", "0.8b", "draft"),
    ),
    # Llama family
    ModelPreset(
        alias="llama",
        repo="mlx-community/Llama-3.3-70B-Instruct-4bit",
        description="Llama-3.3-70B-Instruct 4-bit",
        tags=("llama", "70b"),
    ),
    ModelPreset(
        alias="llama-small",
        repo="mlx-community/Llama-3.2-3B-Instruct-4bit",
        description="Llama-3.2-3B-Instruct 4-bit",
        good_as_draft=True,
        tags=("llama", "3b", "draft"),
    ),
    ModelPreset(
        alias="llama-tiny",
        repo="mlx-community/Llama-3.2-1B-Instruct-4bit",
        description="Llama-3.2-1B-Instruct 4-bit — ideal draft for llama",
        good_as_draft=True,
        tags=("llama", "1b", "draft"),
    ),
    # llama.cpp backends — path points to a local .gguf file
    ModelPreset(
        alias="llama-cpp",
        repo="",
        description="Llama-3.3-70B Q4_K_M via llama.cpp (set path= or use --model)",
        path="~/models/Llama-3.3-70B-Instruct-Q4_K_M.gguf",
        backend="llamacpp",
        tags=("llama", "70b", "llamacpp"),
    ),
    ModelPreset(
        alias="llama-cpp-small",
        repo="",
        description="Llama-3.2-3B Q4_K_M via llama.cpp",
        path="~/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        backend="llamacpp",
        good_as_draft=True,
        tags=("llama", "3b", "llamacpp", "draft"),
    ),
    ModelPreset(
        alias="qwen-9b",
        repo="",
        description="Qwen3.5-9B Q4_K_M via llama.cpp (target for the 9B-cap machine; uses MTP fork if MLXS_LLAMA_SERVER_BIN points to ~/llama-mtp/build/bin/llama-server)",
        path="~/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf",
        backend="llamacpp",
        tags=("qwen", "9b", "llamacpp"),
    ),
]


def all_presets() -> list[ModelPreset]:
    return list(_PRESETS)


def by_alias(alias: str) -> ModelPreset | None:
    for p in _PRESETS:
        if p.alias == alias:
            return p
    return None


def by_repo(repo: str) -> ModelPreset | None:
    for p in _PRESETS:
        if p.repo == repo:
            return p
    return None


def draft_presets() -> list[ModelPreset]:
    return [p for p in _PRESETS if p.good_as_draft]


def by_backend(backend: str) -> list[ModelPreset]:
    """Return all presets for a given backend."""
    return [p for p in _PRESETS if p.backend == backend]


def resolve(alias_or_repo: str) -> str:
    """Resolve an alias to a full HF repo or local path. Pass-through for unknown values.

    Local paths in repo= are expanded (~ → $HOME) so an mlx-backend preset can
    reference an on-disk model directory the same way as an HF repo string.
    """
    p = by_alias(alias_or_repo)
    if p is None:
        return os.path.expanduser(alias_or_repo) if alias_or_repo.startswith("~") else alias_or_repo
    if p.backend in ("llamacpp", "lithos"):
        return os.path.expanduser(p.path) if p.path else alias_or_repo
    return os.path.expanduser(p.repo) if p.repo.startswith("~") or p.repo.startswith("/") else p.repo
