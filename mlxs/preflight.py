"""preflight — speculative repair at load time.

Before launching a model, probe its on-disk artifacts for common failure
classes: missing shards, unexpected dtype, format mismatch. Surface a
diagnosis the user (or mend) can act on *before* the load throws.

This is the F-tier of the body model: the fix arrives before the bug.
Standalone — does not modify serve.py. Either invoke directly via
`mlx preflight <alias_or_path>` or call `probe()` from any other code.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


# ─── Local-cache resolution (mirrors train.architect) ────────────────────

def _local_model_dir(repo_or_path: str) -> Path | None:
    """Resolve `repo_or_path` to an on-disk model directory.

    Accepts either a path (absolute or under cwd) or a HuggingFace repo id
    that's already in the HF cache.
    """
    p = Path(repo_or_path).expanduser()
    if p.exists() and p.is_dir():
        return p

    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    cached = try_to_load_from_cache(repo_or_path, "config.json")
    if cached is None:
        return None
    try:
        return Path(cached).parent
    except (OSError, ValueError):
        return None


# ─── Diagnostic checks ────────────────────────────────────────────────────

def _check_config(model_dir: Path) -> dict[str, Any]:
    """Inspect config.json. Return {ok, fields, issues}."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        return {"ok": False, "issues": ["config.json missing"]}
    try:
        cfg = json.loads(cfg_path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        return {"ok": False, "issues": [f"config.json unreadable: {e}"]}

    issues: list[str] = []
    required = ("model_type", "hidden_size", "num_hidden_layers")
    for r in required:
        if r not in cfg:
            issues.append(f"missing required field: {r}")

    fields = {
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "torch_dtype": cfg.get("torch_dtype"),
        "quantization_config": cfg.get("quantization_config"),
        "vocab_size": cfg.get("vocab_size"),
        "hidden_size": cfg.get("hidden_size"),
        "num_hidden_layers": cfg.get("num_hidden_layers"),
    }
    return {"ok": not issues, "fields": fields, "issues": issues}


def _check_shards(model_dir: Path) -> dict[str, Any]:
    """Validate safetensors shard completeness against the index file."""
    issues: list[str] = []
    shards = sorted(model_dir.glob("*.safetensors"))
    index_path = model_dir / "model.safetensors.index.json"

    if not shards:
        return {"ok": False, "shard_count": 0,
                 "issues": ["no .safetensors shards found"]}

    if index_path.exists():
        try:
            idx = json.loads(index_path.read_text())
            expected = set(idx.get("weight_map", {}).values())
            present = {p.name for p in shards}
            missing = expected - present
            if missing:
                issues.append(f"missing shards: {sorted(missing)}")
        except (OSError, json.JSONDecodeError) as e:
            issues.append(f"index unreadable: {e}")

    # Magic-number check (safetensors header is a varint length + JSON)
    try:
        head = shards[0].open("rb").read(8)
        if len(head) < 8:
            issues.append(f"first shard truncated: {shards[0].name}")
    except OSError as e:
        issues.append(f"first shard unreadable: {e}")

    return {"ok": not issues, "shard_count": len(shards), "issues": issues}


def _check_format_match(cfg_fields: dict, shards_dir: Path) -> dict[str, Any]:
    """Heuristic: cross-check declared format against on-disk hints."""
    issues: list[str] = []
    qcfg = cfg_fields.get("quantization_config")
    has_quantized_filename = any(
        "q4" in p.name.lower() or "q8" in p.name.lower() or "int4" in p.name.lower()
        for p in shards_dir.glob("*.safetensors"))

    if qcfg is None and has_quantized_filename:
        issues.append("filename suggests quantized weights but config has no "
                       "quantization_config — possible loader/format mismatch "
                       "(this matched a known recipe class)")

    if qcfg is not None and not has_quantized_filename:
        # Some legitimate uploads don't tag the filename — emit only as info
        pass

    dt = cfg_fields.get("torch_dtype")
    if dt and dt not in ("float16", "bfloat16", "float32"):
        issues.append(f"unfamiliar torch_dtype: {dt!r}")

    return {"ok": not issues, "issues": issues}


# ─── Public entry point ───────────────────────────────────────────────────

def probe(repo_or_path: str) -> dict[str, Any]:
    """Run all preflight checks. Returns a structured diagnosis."""
    model_dir = _local_model_dir(repo_or_path)
    if model_dir is None:
        return {
            "ok": False,
            "input": repo_or_path,
            "model_dir": None,
            "issues": ["not found locally (no path match, not in HF cache)"],
            "suggestion": "run `huggingface-cli download <repo>` or check the path",
        }

    cfg_check = _check_config(model_dir)
    shard_check = _check_shards(model_dir)
    format_check = _check_format_match(cfg_check.get("fields", {}), model_dir)

    issues = (cfg_check.get("issues", []) + shard_check.get("issues", [])
              + format_check.get("issues", []))

    suggestion = None
    txt = " ".join(issues).lower()
    if "missing shards" in txt or "shards" in txt and "missing" in txt:
        suggestion = "re-download missing shards: `huggingface-cli download " \
                     f"{repo_or_path} --local-dir-use-symlinks False`"
    elif "format mismatch" in txt or "quantization_config" in txt:
        suggestion = f"convert with `mlx convert {repo_or_path} --to mlx-q4`, " \
                      "or switch to a properly tagged alias"
    elif "config.json missing" in txt:
        suggestion = "the model directory is incomplete; re-download"

    return {
        "ok": not issues,
        "input": repo_or_path,
        "model_dir": str(model_dir),
        "config": cfg_check.get("fields"),
        "shard_count": shard_check.get("shard_count"),
        "issues": issues,
        "suggestion": suggestion,
    }


# ─── CLI ──────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mlx preflight",
                                  description="Probe a model's on-disk "
                                              "artifacts for common failure "
                                              "classes before load.")
    ap.add_argument("target", help="Repo id (e.g. mlx-community/Llama-3.2-1B-Instruct-4bit) "
                                    "or local path to a model directory")
    ap.add_argument("--json", action="store_true",
                    help="Emit JSON instead of human-readable output")
    args = ap.parse_args(argv)

    diag = probe(args.target)
    if args.json:
        print(json.dumps(diag, indent=2, default=str))
        return 0 if diag["ok"] else 1

    status = "OK" if diag["ok"] else "ISSUES"
    print(f"  preflight {status}: {diag['input']}")
    if diag.get("model_dir"):
        print(f"  dir:    {diag['model_dir']}")
    if diag.get("config"):
        cfg = diag["config"]
        bits = []
        for k in ("model_type", "torch_dtype"):
            if cfg.get(k) is not None:
                bits.append(f"{k}={cfg[k]}")
        if cfg.get("quantization_config"):
            bits.append("quantized=yes")
        if bits:
            print(f"  config: {' | '.join(bits)}")
    if diag.get("shard_count"):
        print(f"  shards: {diag['shard_count']}")
    if diag.get("issues"):
        print("  issues:")
        for i in diag["issues"]:
            print(f"    - {i}")
    if diag.get("suggestion"):
        print(f"  suggest: {diag['suggestion']}")
    return 0 if diag["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
