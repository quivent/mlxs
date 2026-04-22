"""Model preset aliases. Maps short names (huihui, llama, qwen-draft) to HF repos.

Used by:
    mlx serve <alias>        — launch server with that model
    mlx serve qwen --draft qwen-draft   — classical speculative decode
    mlx models               — SHORT column shows the alias
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelPreset:
    alias: str                # short name used on the CLI
    repo: str                 # HF repo id or local path
    description: str          # one-liner
    good_as_draft: bool = False  # small enough to use with --draft-model
    tags: tuple[str, ...] = field(default_factory=tuple)


_PRESETS: list[ModelPreset] = [
    # Qwen3.5 family — primary targets for MTP speculative decoding
    ModelPreset(
        alias="qwen",
        repo="mlx-community/Qwen3.5-27B-4bit",
        description="Qwen3.5-27B 4-bit — default MTP target",
        tags=("qwen", "27b", "mtp"),
    ),
    ModelPreset(
        alias="huihui",
        repo="huihui-ai/Huihui-Qwen3.5-27B-abliterated",
        description="Qwen3.5-27B abliterated (uncensored refusal-direction fine-tune)",
        tags=("qwen", "27b", "mtp", "abliterated"),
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


def resolve(alias_or_repo: str) -> str:
    """Resolve an alias to a full HF repo. Pass-through for unknown values."""
    p = by_alias(alias_or_repo)
    return p.repo if p else alias_or_repo
