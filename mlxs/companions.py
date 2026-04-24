"""Companions — speculative-decoding accompaniments for target models.

A "companion" is anything that attaches to (or drafts for) a target model:
  - draft-model:  a separate smaller model used for speculative decoding
  - mtp-heads:    Multi-Token Prediction heads baked into the target
  - medusa-heads: Medusa parallel-prediction heads
  - eagle-heads:  Eagle tree-based speculative decoding
  - lora-adapter: a LoRA we've trained (or downloaded) for the target

The registry is curated knowledge + local-cache scanning:
  - KNOWN_COMPANIONS: hand-curated map of target_slug → list of known-good
    companion references. Grows as the community publishes heads/drafts.
  - Local scanners read ~/.cache/huggingface/hub, ~/models, and
    ~/.mlx/adapters to inventory what's already on disk.

This is Python-only data + scanner logic. The `mlx companions` command in
cli.py is the UI layer.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Iterable

COMPANION_KINDS = ("draft-model", "mtp-heads", "medusa-heads", "eagle-heads", "lora-adapter")

HF_CACHE_DIR    = Path.home() / ".cache" / "huggingface" / "hub"
LOCAL_MODELS    = Path.home() / "models"
LOCAL_ADAPTERS  = Path.home() / ".mlx" / "adapters"


# Hand-curated companion registry. Keys are target-model slug fragments
# (case-insensitive substring match). Values are lists of companion records.
# Extend freely as new heads/drafts are published.
KNOWN_COMPANIONS: dict[str, list[dict]] = {
    "llama-3.3-70b": [
        {"kind": "draft-model",
         "repo": "mlx-community/Llama-3.2-1B-Instruct-4bit",
         "note": "fastest draft; 16 layers; ~0.6 GB; well-tested with Llama-3.3-70B"},
        {"kind": "draft-model",
         "repo": "mlx-community/Llama-3.2-3B-Instruct-4bit",
         "note": "deeper drafter; 28 layers; higher acceptance, slower per step"},
    ],
    "llama-3.2-1b": [
        {"kind": "draft-model",
         "repo": "mlx-community/Llama-3.2-1B-Instruct-4bit",
         "note": "self-drafting (rare); primarily used AS the draft for 70B"},
    ],
    "qwen3.5-27b": [
        {"kind": "draft-model",
         "repo": "mlx-community/Qwen3.5-0.8B-MLX-4bit",
         "note": "matched tokenizer; works as classical draft"},
        {"kind": "mtp-heads",
         "repo": "huihui-ai/Huihui-Qwen3.5-27B-abliterated-mtp",
         "note": "MTP heads baked into the 27B — the fork's primary example "
                 "(see mlxs.safetensors.qwen3.5)"},
    ],
    "qwen3.5-0.8b": [
        {"kind": "draft-model",
         "repo": "mlx-community/Qwen3.5-0.8B-MLX-4bit",
         "note": "used as Qwen-27B draft in the shipped profiles"},
    ],
}


def _target_slug(name: str) -> str:
    """Normalize a model reference to a lowercase slug for keyword matching."""
    m = name.lower().replace("_", "-").replace(" ", "-")
    # Trim common HF prefix patterns
    m = re.sub(r"^(mlx-community/|meta-llama/|huihui-ai/|alibaba/|qwen/)", "", m)
    m = m.replace("-instruct", "").replace("-4bit", "").replace("-mlx", "")
    return m


def known_for(target: str) -> list[dict]:
    """Return curated companions whose target-slug appears in this target name."""
    slug = _target_slug(target)
    hits: list[dict] = []
    for key, entries in KNOWN_COMPANIONS.items():
        if key in slug or slug in key:
            hits.extend(entries)
    # dedup by (kind, repo)
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for e in hits:
        k = (e.get("kind", ""), e.get("repo", ""))
        if k in seen:
            continue
        seen.add(k)
        out.append(e)
    return out


# ── local inventory ───────────────────────────────────────────────────────────

def _hf_cache_repos() -> list[tuple[str, Path]]:
    """Walk ~/.cache/huggingface/hub/models--*. Returns [(repo_id, path), …]."""
    if not HF_CACHE_DIR.exists():
        return []
    out: list[tuple[str, Path]] = []
    for p in HF_CACHE_DIR.glob("models--*"):
        if not p.is_dir():
            continue
        # Decode `models--org--name` → `org/name`
        parts = p.name.split("--")
        if len(parts) >= 3:
            repo = parts[1] + "/" + "--".join(parts[2:])
            out.append((repo, p))
    return out


def _local_models_dirs() -> list[tuple[str, Path]]:
    """Walk ~/models/<org>/<name> dirs."""
    if not LOCAL_MODELS.exists():
        return []
    out: list[tuple[str, Path]] = []
    for org in LOCAL_MODELS.iterdir():
        if not org.is_dir():
            continue
        for name in org.iterdir():
            if not name.is_dir():
                continue
            out.append((f"{org.name}/{name.name}", name))
    return out


def _classify(repo_or_path: str) -> str:
    """Heuristic classification of a local model into a companion kind."""
    s = repo_or_path.lower()
    if "medusa" in s:
        return "medusa-heads"
    if "eagle" in s:
        return "eagle-heads"
    if "mtp" in s:
        return "mtp-heads"
    if "lora" in s or "adapter" in s:
        return "lora-adapter"
    # Infer draft candidate by size cue
    if re.search(r"-(0\.?[0-9]+|1|1\.?[0-9]+|3)[bB]\b", s):
        return "draft-model"
    return "target"  # not actually a companion kind; filter out


def installed() -> list[dict]:
    """Return a list of locally-available companion records."""
    out: list[dict] = []
    seen: set[str] = set()
    for src_label, entries in (("hf-cache", _hf_cache_repos()),
                                ("local-models", _local_models_dirs())):
        for repo, path in entries:
            if repo in seen:
                continue
            kind = _classify(repo)
            out.append({
                "repo": repo,
                "kind": kind,
                "source": src_label,
                "path": str(path),
            })
            seen.add(repo)
    # Local adapters
    if LOCAL_ADAPTERS.exists():
        for p in LOCAL_ADAPTERS.iterdir():
            if p.is_dir():
                out.append({"repo": p.name, "kind": "lora-adapter",
                            "source": "local-adapter", "path": str(p)})
    return sorted(out, key=lambda e: (e.get("kind", ""), e["repo"]))


# ── HF search ─────────────────────────────────────────────────────────────────

def hf_search(query: str, *, limit: int = 15) -> list[dict]:
    """Use the huggingface_hub API to search for repos matching the query.

    Returns [{"repo", "likes", "downloads", "last_modified"}, …]. Empty on
    network error or when huggingface_hub isn't installed.
    """
    try:
        from huggingface_hub import HfApi  # type: ignore
    except ImportError:
        return []
    try:
        api = HfApi()
        models = list(api.list_models(search=query, limit=limit))
    except Exception:  # pragma: no cover — network failures etc.
        return []
    out: list[dict] = []
    for m in models:
        out.append({
            "repo": getattr(m, "id", "") or getattr(m, "modelId", ""),
            "likes": getattr(m, "likes", 0) or 0,
            "downloads": getattr(m, "downloads", 0) or 0,
            "last_modified": str(getattr(m, "lastModified", "") or ""),
        })
    return out


# ── install ───────────────────────────────────────────────────────────────────

def install(repo: str) -> tuple[bool, str]:
    """Download a HF repo into the cache. Returns (success, message).

    Uses huggingface_hub.snapshot_download so we share the same cache as
    mlx_lm's load paths.
    """
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError:
        return False, "huggingface_hub not installed"
    try:
        path = snapshot_download(repo)
        return True, path
    except Exception as e:  # pragma: no cover — catch-all for download errors
        return False, f"{type(e).__name__}: {e}"
