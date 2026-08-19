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
    backend: str = "mlx"           # "mlx" | "llamacpp" | "lithos" | "gemma4"
    path: str | None = None        # local path for llamacpp (.gguf file or dir) or lithos (.lion file)
    assistant: str | None = None   # gemma4: HF repo/path of the MTP assistant (draft) checkpoint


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
    # Gemma 4 family — served by mlxs.server.gemma4_mtp (target + MTP assistant,
    # single-position speculative decoding). `assistant` is the paired draft
    # checkpoint; the server refuses to start without one.
    ModelPreset(
        alias="gemma",
        repo="~/models/gemma-4-12B-visionary-32k-mlx",
        description="Gemma-4-12B Visionary (32k MLX) + 31B MTP assistant (gemma4 backend, always-on spec decode)",
        backend="gemma4",
        assistant="~/models/gemma-4-31B-assistant-32k-mlx",
        tags=("gemma", "12b", "visionary", "mtp", "gemma4", "local"),
    ),
    ModelPreset(
        alias="gemma-optiq",
        repo="mlx-community/gemma-4-12B-it-qat-OptiQ-4bit",
        description="Gemma-4-12B-it QAT OptiQ 4-bit + MTP assistant (gemma4 backend, always-on spec decode)",
        backend="gemma4",
        assistant="mlx-community/gemma-4-12B-it-qat-assistant-4bit",
        tags=("gemma", "12b", "optiq", "mtp", "gemma4"),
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
    repo_exp = os.path.expanduser(repo)
    for p in _PRESETS:
        if p.repo == repo or os.path.expanduser(p.repo) == repo_exp:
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
