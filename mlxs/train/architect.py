"""mlx train architect — let Llama operate the runtime.

Where `code` lets Llama operate the *filesystem* (read/edit/write/test),
`architect` lets Llama operate the layer beneath:

  • the cores         — CPU brand, P/E layout, GPU Metal cores, MLX device
  • the memory        — system / Metal active+cache+peak / mind mmap layout
  • the architecture  — model config, tensor inventory, per-layer shapes

Tool surface (Llama emits these tags, one per turn):

  <cores/>                                — hardware snapshot + MLX device
  <memory/>                                — system + Metal + mind mmap state
  <list-models/>                           — model catalog (alias → repo)
  <inspect-model>ALIAS</inspect-model>    — config + tensor count + size on disk
  <inspect-layer>ALIAS INDEX</inspect-layer>  — every tensor in layer N
  <inspect-tensor>ALIAS KEY</inspect-tensor>  — single tensor's shape + dtype
  <set-device>cpu|gpu</set-device>         — mx.set_default_device
  <set-cache-limit>BYTES</set-cache-limit>  — mx.set_cache_limit
  <gc/>                                    — mx.clear_cache
  <benchmark>ALIAS</benchmark>             — load & generate; reports tok/s
  <done/>                                   — exit

Safety:
  • Read-mostly. The only mutations are runtime knobs (device, cache limit,
    clear_cache) — they cannot corrupt weights on disk, the mind, or the
    filesystem.
  • Model aliases are resolved via the catalog — typos are rejected up
    front rather than triggering a download.
  • Tensor inspection reads safetensors *headers* only — no full load.
  • <benchmark> loads the model into memory; that's bounded by the
    can_load_safely() pre-flight from awareness.

The mind records every step as role="architect" with method=f"arch:{verb}".
Reward = tok/s normalized to a baseline on <benchmark> (positive when
faster than the running average for that alias), 0 otherwise. Future
runs can ask `mlx train mind --best` what device / cache-limit / model
combinations win on this hardware.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import uuid
from pathlib import Path
from typing import Any

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red, magenta as _magenta,
)


# ─── Tag parsing ──────────────────────────────────────────────────────────

import re

_DONE   = re.compile(r"<\s*(done|stop)\s*/?>", re.I)
_CORES  = re.compile(r"<\s*cores\s*/?>", re.I)
_MEM    = re.compile(r"<\s*memory\s*/?>", re.I)
_LIST   = re.compile(r"<\s*list-models\s*/?>", re.I)
_GC     = re.compile(r"<\s*gc\s*/?>", re.I)
_INS_M  = re.compile(r"<\s*inspect-model\s*>\s*(.*?)\s*</\s*inspect-model\s*>", re.I | re.DOTALL)
_INS_L  = re.compile(r"<\s*inspect-layer\s*>\s*(.*?)\s*</\s*inspect-layer\s*>", re.I | re.DOTALL)
_INS_T  = re.compile(r"<\s*inspect-tensor\s*>\s*(.*?)\s*</\s*inspect-tensor\s*>", re.I | re.DOTALL)
_DEV    = re.compile(r"<\s*set-device\s*>\s*(.*?)\s*</\s*set-device\s*>", re.I | re.DOTALL)
_LIMIT  = re.compile(r"<\s*set-cache-limit\s*>\s*(.*?)\s*</\s*set-cache-limit\s*>", re.I | re.DOTALL)
_BENCH  = re.compile(r"<\s*benchmark\s*>\s*(.*?)\s*</\s*benchmark\s*>", re.I | re.DOTALL)


def parse_action(reply: str) -> tuple[str | None, dict | None, bool]:
    """Return (verb, params, done_flag) for the first action tag found."""
    if _DONE.search(reply):
        return None, None, True
    if _CORES.search(reply):
        return "cores", {}, False
    if _MEM.search(reply):
        return "memory", {}, False
    if _LIST.search(reply):
        return "list-models", {}, False
    if _GC.search(reply):
        return "gc", {}, False
    m = _INS_M.search(reply)
    if m:
        return "inspect-model", {"alias": m.group(1).strip()}, False
    m = _INS_L.search(reply)
    if m:
        parts = m.group(1).strip().split()
        if len(parts) < 2:
            return "inspect-layer", {"alias": parts[0] if parts else "", "index": ""}, False
        return "inspect-layer", {"alias": parts[0], "index": parts[1]}, False
    m = _INS_T.search(reply)
    if m:
        parts = m.group(1).strip().split(maxsplit=1)
        if len(parts) < 2:
            return "inspect-tensor", {"alias": parts[0] if parts else "", "key": ""}, False
        return "inspect-tensor", {"alias": parts[0], "key": parts[1]}, False
    m = _DEV.search(reply)
    if m:
        return "set-device", {"device": m.group(1).strip().lower()}, False
    m = _LIMIT.search(reply)
    if m:
        return "set-cache-limit", {"bytes": m.group(1).strip()}, False
    m = _BENCH.search(reply)
    if m:
        return "benchmark", {"alias": m.group(1).strip()}, False
    return None, None, False


# ─── Local-cache resolution ────────────────────────────────────────────────

def _local_model_dir(repo: str) -> Path | None:
    """Locate a HuggingFace-cached model dir for `repo` without downloading.

    Returns None if not in cache.
    """
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    p = try_to_load_from_cache(repo, "config.json")
    if p is None:
        return None
    try:
        return Path(p).parent
    except (OSError, ValueError):
        return None


def _shard_files(model_dir: Path) -> list[Path]:
    """Every .safetensors shard in the dir, sorted."""
    return sorted(model_dir.glob("*.safetensors"))


# ─── Pretty formatters ─────────────────────────────────────────────────────

def _human_bytes(n: int | float) -> str:
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PiB"


def _summarize_config(cfg: dict) -> dict:
    """Pull the architecture-defining fields from a HF config.json."""
    keep = ("model_type", "architectures", "vocab_size", "hidden_size",
            "intermediate_size", "num_hidden_layers", "num_attention_heads",
            "num_key_value_heads", "head_dim", "max_position_embeddings",
            "rope_theta", "rms_norm_eps", "tie_word_embeddings",
            "torch_dtype", "quantization_config")
    return {k: cfg[k] for k in keep if k in cfg}


# ─── Action executors ──────────────────────────────────────────────────────

_MAX_OUTPUT = 4000


def _truncate(text: str, n: int = _MAX_OUTPUT) -> str:
    if len(text) <= n:
        return text
    return text[:n] + f"\n…(truncated; {len(text)} bytes total)"


def execute_action(verb: str, params: dict) -> tuple[str, float]:
    """Run one architect action.

    Returns (text, reward). reward is non-zero only for <benchmark>.
    """
    if verb == "cores":
        return _act_cores(), 0.0
    if verb == "memory":
        return _act_memory(), 0.0
    if verb == "list-models":
        return _act_list_models(), 0.0
    if verb == "gc":
        return _act_gc(), 0.0
    if verb == "set-device":
        return _act_set_device(params.get("device", "")), 0.0
    if verb == "set-cache-limit":
        return _act_set_cache_limit(params.get("bytes", "")), 0.0
    if verb == "inspect-model":
        return _act_inspect_model(params.get("alias", "")), 0.0
    if verb == "inspect-layer":
        return _act_inspect_layer(params.get("alias", ""),
                                   params.get("index", "")), 0.0
    if verb == "inspect-tensor":
        return _act_inspect_tensor(params.get("alias", ""),
                                    params.get("key", "")), 0.0
    if verb == "benchmark":
        return _act_benchmark(params.get("alias", ""))
    return f"UNKNOWN VERB: {verb!r}", 0.0


def _act_cores() -> str:
    from . import awareness
    hw = awareness.hardware_state()
    lines: list[str] = []
    if "cpu_brand" in hw:
        lines.append(f"  cpu       : {hw['cpu_brand']}")
    p, e = hw.get("perf_cores"), hw.get("eff_cores")
    if p is not None or e is not None:
        lines.append(f"  cores     : {hw.get('cpu_count_total','?')} "
                      f"({p or '?'}P + {e or '?'}E)")
    if "gpu_name" in hw:
        cores = hw.get("gpu_cores")
        suffix = f"  ({cores} cores)" if cores else ""
        lines.append(f"  gpu       : {hw['gpu_name']}{suffix}")
    if "gpu_metal" in hw:
        lines.append(f"  metal     : {hw['gpu_metal']}")
    lines.append(f"  platform  : {hw.get('platform','?')} {hw.get('machine','?')}")
    try:
        import mlx.core as mx
        d = mx.default_device()
        lines.append(f"  mlx-device: {d}")
    except Exception as e:
        lines.append(f"  mlx-device: (unavailable: {type(e).__name__})")
    return "\n".join(lines)


def _act_memory() -> str:
    from . import awareness
    from . import db
    mem = awareness.memory_state()
    lines: list[str] = []
    if "hw_memsize" in mem:
        lines.append(f"  system     : {_human_bytes(mem['hw_memsize'])} unified")
    if "maxrss_raw" in mem:
        # macOS reports bytes for ru_maxrss
        lines.append(f"  this RSS   : {_human_bytes(mem['maxrss_raw'])}")
    if "metal_active" in mem:
        lines.append(f"  metal active: {_human_bytes(mem['metal_active'])}")
    if "metal_cache" in mem:
        lines.append(f"  metal cache : {_human_bytes(mem['metal_cache'])}")
    if "metal_peak" in mem:
        lines.append(f"  metal peak  : {_human_bytes(mem['metal_peak'])}")
    try:
        layout = db.memory_layout()
        if layout:
            lines.append("  mind (mmap):")
            for k in ("mmap_size_human", "journal_mode", "synchronous",
                      "cache_size", "page_size", "page_count",
                      "bytes_in_db", "disk_bytes"):
                if k in layout:
                    v = layout[k]
                    if k in ("bytes_in_db", "disk_bytes") and isinstance(v, int):
                        v = _human_bytes(v)
                    lines.append(f"    {k:14s} {v}")
    except Exception as e:
        lines.append(f"  mind: (unavailable: {type(e).__name__})")
    return "\n".join(lines) or "(no memory state)"


def _act_list_models() -> str:
    from . import mind as M
    rows = M.list_catalog()
    if not rows:
        return "(catalog empty)"
    lines = [f"  {len(rows)} models in catalog:", ""]
    for r in rows:
        cached = "✓" if _local_model_dir(r["repo"]) else "·"
        bytes_h = _human_bytes(r.get("estimated_bytes") or 0)
        lines.append(f"  {cached} {r['alias']:14s} {r['parameters_label']:>5}  "
                      f"{bytes_h:>9}  {r['repo']}")
    lines.append("")
    lines.append("  ✓ = present in HF cache;  · = not yet downloaded")
    return "\n".join(lines)


def _act_gc() -> str:
    try:
        import mlx.core as mx
        before_active = mx.get_active_memory() if hasattr(mx, "get_active_memory") else None
        before_cache = mx.get_cache_memory() if hasattr(mx, "get_cache_memory") else None
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
        after_cache = mx.get_cache_memory() if hasattr(mx, "get_cache_memory") else None
        msg = ["  cleared MLX cache"]
        if before_cache is not None and after_cache is not None:
            msg.append(f"  cache : {_human_bytes(before_cache)} → "
                        f"{_human_bytes(after_cache)}")
        if before_active is not None:
            msg.append(f"  active: {_human_bytes(before_active)} (unchanged — live tensors)")
        return "\n".join(msg)
    except Exception as e:
        return f"GC ERROR: {type(e).__name__}: {e}"


def _act_set_device(device: str) -> str:
    if device not in ("cpu", "gpu"):
        return f"REJECTED: device must be 'cpu' or 'gpu', got {device!r}"
    try:
        import mlx.core as mx
        target = mx.cpu if device == "cpu" else mx.gpu
        mx.set_default_device(target)
        return f"  default device → {mx.default_device()}"
    except Exception as e:
        return f"SET-DEVICE ERROR: {type(e).__name__}: {e}"


def _act_set_cache_limit(raw: str) -> str:
    try:
        n = int(raw.strip().rstrip("Bb"))
    except (ValueError, AttributeError):
        # Tolerate suffixes like "1G" / "256M"
        try:
            mult = 1
            r = raw.strip().upper()
            for suf, m in (("G", 1024**3), ("M", 1024**2), ("K", 1024)):
                if r.endswith(suf):
                    r, mult = r[:-1], m
                    break
            n = int(float(r) * mult)
        except Exception:
            return f"REJECTED: could not parse byte count {raw!r}"
    try:
        import mlx.core as mx
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(n)
        elif hasattr(mx, "metal") and hasattr(mx.metal, "set_cache_limit"):
            mx.metal.set_cache_limit(n)
        else:
            return "REJECTED: this MLX build has no set_cache_limit"
        return f"  MLX cache limit → {_human_bytes(n)}"
    except Exception as e:
        return f"SET-CACHE-LIMIT ERROR: {type(e).__name__}: {e}"


def _act_inspect_model(alias: str) -> str:
    if not alias:
        return "REJECTED: <inspect-model>ALIAS</inspect-model> requires an alias"
    from . import mind as M
    entry = M.catalog_lookup(alias)
    if entry is None:
        all_aliases = [r["alias"] for r in M.list_catalog()]
        return (f"UNKNOWN alias {alias!r}. "
                f"Known: {', '.join(all_aliases) or '(none)'}")
    repo = entry["repo"]
    mdir = _local_model_dir(repo)
    if mdir is None:
        return (f"  alias    : {alias}\n"
                f"  repo     : {repo}\n"
                f"  cached   : NO — would have to download first.\n"
                f"  arch (catalog):  layers={entry.get('n_layers')} "
                f"hidden={entry.get('hidden_dim')} vocab={entry.get('vocab_size')}")
    cfg = {}
    cfg_path = mdir / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception:
            cfg = {}
    shards = _shard_files(mdir)
    total_bytes = sum(p.stat().st_size for p in shards) if shards else 0
    lines = [
        f"  alias        : {alias}",
        f"  repo         : {repo}",
        f"  cached at    : {mdir}",
        f"  shards       : {len(shards)}  ({_human_bytes(total_bytes)} on disk)",
    ]
    summary = _summarize_config(cfg)
    if summary:
        lines.append("  config       :")
        for k, v in summary.items():
            lines.append(f"    {k:24s} {v}")
    n_tensors, n_params = _count_tensors_and_params(shards)
    lines.append(f"  tensors      : {n_tensors}")
    lines.append(f"  parameters   : {n_params:,}")
    return "\n".join(lines)


def _count_tensors_and_params(shards: list[Path]) -> tuple[int, int]:
    """Count tensors + total parameter elements across all shards. Header-only."""
    try:
        from safetensors import safe_open
    except ImportError:
        return 0, 0
    n_tensors = 0
    n_params = 0
    for p in shards:
        try:
            with safe_open(str(p), framework="numpy") as f:
                for k in f.keys():
                    n_tensors += 1
                    sl = f.get_slice(k)
                    shape = sl.get_shape()
                    elems = 1
                    for d in shape:
                        elems *= int(d)
                    n_params += elems
        except Exception:
            continue
    return n_tensors, n_params


def _act_inspect_layer(alias: str, index_raw: str) -> str:
    if not alias:
        return "REJECTED: missing alias"
    try:
        index = int(index_raw)
    except ValueError:
        return f"REJECTED: layer index must be an int, got {index_raw!r}"
    from . import mind as M
    entry = M.catalog_lookup(alias)
    if entry is None:
        return f"UNKNOWN alias {alias!r}"
    mdir = _local_model_dir(entry["repo"])
    if mdir is None:
        return f"NOT CACHED: {entry['repo']}"
    shards = _shard_files(mdir)
    if not shards:
        return "NO SHARDS in cache dir"
    try:
        from safetensors import safe_open
    except ImportError:
        return "REJECTED: safetensors not installed"
    needle = f"model.layers.{index}."
    rows: list[tuple[str, list[int], str]] = []
    for p in shards:
        try:
            with safe_open(str(p), framework="numpy") as f:
                for k in sorted(f.keys()):
                    if needle in k:
                        sl = f.get_slice(k)
                        rows.append((k, list(sl.get_shape()),
                                     str(sl.get_dtype())))
        except Exception:
            continue
    if not rows:
        return f"  no tensors found for layer {index} (alias={alias})"
    lines = [f"  layer {index} of {alias} — {len(rows)} tensors:"]
    width = max(len(k) for k, _, _ in rows)
    for k, shape, dtype in rows:
        lines.append(f"    {k:<{width}}  {str(tuple(shape)):>20}  {dtype}")
    return "\n".join(lines)


def _act_inspect_tensor(alias: str, key: str) -> str:
    if not alias or not key:
        return "REJECTED: <inspect-tensor>ALIAS KEY</inspect-tensor>"
    from . import mind as M
    entry = M.catalog_lookup(alias)
    if entry is None:
        return f"UNKNOWN alias {alias!r}"
    mdir = _local_model_dir(entry["repo"])
    if mdir is None:
        return f"NOT CACHED: {entry['repo']}"
    try:
        from safetensors import safe_open
    except ImportError:
        return "REJECTED: safetensors not installed"
    shards = _shard_files(mdir)
    for p in shards:
        try:
            with safe_open(str(p), framework="numpy") as f:
                keys = list(f.keys())
                if key not in keys:
                    continue
                sl = f.get_slice(key)
                shape = list(sl.get_shape())
                dtype = str(sl.get_dtype())
                elems = 1
                for d in shape:
                    elems *= int(d)
                # Best-effort dtype byte width
                bits = {"F64": 64, "F32": 32, "F16": 16, "BF16": 16,
                        "I64": 64, "I32": 32, "I16": 16, "I8": 8,
                        "U32": 32, "U16": 16, "U8": 8}.get(dtype.upper(), 0)
                bytes_est = elems * (bits // 8) if bits else 0
                return ("\n".join([
                    f"  alias  : {alias}",
                    f"  key    : {key}",
                    f"  shape  : {tuple(shape)}",
                    f"  dtype  : {dtype}",
                    f"  elems  : {elems:,}",
                    f"  bytes  : {_human_bytes(bytes_est)}  (header-derived)",
                    f"  shard  : {p.name}",
                ]))
        except Exception:
            continue
    return f"NOT FOUND: tensor {key!r} in any shard"


def _act_benchmark(alias: str) -> tuple[str, float]:
    """Load and run a tiny generation; return (text, reward).

    reward = relative tok/s vs running mean for this alias (positive when
    faster than past runs). Uses the mind to track historical means.
    """
    if not alias:
        return "REJECTED: missing alias", 0.0
    from . import awareness
    from . import mind as M
    entry = M.catalog_lookup(alias)
    if entry is None:
        return f"UNKNOWN alias {alias!r}", 0.0

    safe, why = awareness.can_load_safely(estimated_bytes=entry.get("estimated_bytes") or 0)
    if not safe:
        return f"REJECTED: can_load_safely → {why}", 0.0

    try:
        from mlx_lm import load, generate
    except ImportError:
        return "REJECTED: mlx_lm not installed", 0.0

    prompt = "Hello, please count from one to ten:"
    try:
        t0 = time.time()
        model, tokenizer = load(entry["repo"])
        load_secs = time.time() - t0
        t1 = time.time()
        text = generate(model, tokenizer, prompt=prompt, max_tokens=32, verbose=False)
        gen_secs = max(time.time() - t1, 1e-6)
    except Exception as e:
        return f"BENCHMARK ERROR: {type(e).__name__}: {e}", 0.0

    n_out_tokens = max(len(tokenizer.encode(text)) - len(tokenizer.encode(prompt)), 1)
    tok_per_s = n_out_tokens / gen_secs

    # Compare against running mean (best-effort — silent if mind unwritable)
    rel = 0.0
    try:
        with M.db.connect() as c:
            rows = c.execute(
                "SELECT hp FROM turns "
                "WHERE method='arch:benchmark' AND target=? "
                "ORDER BY ts DESC LIMIT 32",
                (alias,),
            ).fetchall()
        prior_speeds: list[float] = []
        for r in rows:
            try:
                hp = json.loads(r["hp"]) if r["hp"] else {}
                if "tok_per_s" in hp:
                    prior_speeds.append(float(hp["tok_per_s"]))
            except Exception:
                continue
        if prior_speeds:
            mean = sum(prior_speeds) / len(prior_speeds)
            rel = (tok_per_s - mean) / max(mean, 1e-6)
    except Exception:
        rel = 0.0

    out = "\n".join([
        f"  alias        : {alias}",
        f"  load         : {load_secs:.2f}s",
        f"  generate     : {gen_secs:.2f}s for {n_out_tokens} tokens",
        f"  speed        : {tok_per_s:.1f} tok/s",
        f"  vs prior mean: {('+' if rel >= 0 else '')}{rel*100:.1f}%",
        f"  output[:80]  : {text[:80]!r}",
    ])
    return out, float(rel)


# ─── Llama chat (reuses drive's primitive) ─────────────────────────────────

def _chat(server: str, system: str, history: list[dict], *,
          model: str = "default", temperature: float = 0.2,
          max_tokens: int = 768) -> str:
    from .drive import _llama_chat
    return _llama_chat(server, system, history, model=model,
                       temperature=temperature, max_tokens=max_tokens)


# ─── System prompt ─────────────────────────────────────────────────────────

_SYSTEM = """\
You are operating the runtime architecture of an mlxs install.

You have these tags. Emit ONE per turn, then stop:

  <cores/>                                  — CPU/GPU/MLX device snapshot
  <memory/>                                  — system + Metal + mind mmap
  <list-models/>                             — every model in the catalog
  <inspect-model>ALIAS</inspect-model>      — config + size + tensor count
  <inspect-layer>ALIAS INDEX</inspect-layer>   — every tensor in layer N
  <inspect-tensor>ALIAS KEY</inspect-tensor>   — single tensor metadata
  <set-device>cpu|gpu</set-device>           — change MLX default device
  <set-cache-limit>BYTES</set-cache-limit>   — change MLX cache cap
  <gc/>                                       — clear MLX cache
  <benchmark>ALIAS</benchmark>                — load + 32-token gen → tok/s
  <done/>                                     — finish

Rules:
  • Read-mostly. The only side effects are runtime knobs (device, cache,
    gc) and a benchmark (which loads a model into memory).
  • Aliases are validated against the catalog; unknown aliases are
    rejected without a download.
  • <inspect-*> reads safetensors *headers* only — no weights load.
  • <benchmark> tells you actual tokens-per-second and is the only call
    that produces a reward signal.

Reason briefly between actions. Don't dump prose — emit an action.
"""


# ─── CLI ───────────────────────────────────────────────────────────────────

def _cmd_train_architect(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train architect", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("--prompt", default=None,
                    help="The architectural goal (required unless --interactive)")
    ap.add_argument("--server", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="default")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--max-llama-tokens", type=int, default=512)
    ap.add_argument("--cores", action="store_true",
                    help="Print <cores/> and exit (no Llama)")
    ap.add_argument("--memory", action="store_true",
                    help="Print <memory/> and exit (no Llama)")
    ap.add_argument("--list-models", action="store_true",
                    help="Print <list-models/> and exit (no Llama)")
    ap.add_argument("--inspect", default=None, metavar="ALIAS",
                    help="Print <inspect-model>ALIAS</inspect-model> and exit")
    ap.add_argument("--can-reach", action="store_true",
                    help="Pre-flight only — verify the server, don't run")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0

    # Direct probes (no Llama, no server)
    if args.cores:
        print(_act_cores())
        return 0
    if args.memory:
        print(_act_memory())
        return 0
    if args.list_models:
        print(_act_list_models())
        return 0
    if args.inspect:
        print(_act_inspect_model(args.inspect))
        return 0

    if args.can_reach:
        from .drive import can_reach
        ok, reason = can_reach(args.server)
        marker = _green("✓") if ok else _red("✗")
        print(f"  {marker} {args.server}  {_dim(reason)}")
        return 0 if ok else 1

    if not args.prompt:
        print(_red("--prompt is required (the architectural goal)"), file=sys.stderr)
        _print_help()
        return 1

    from .drive import can_reach
    ok, reason = can_reach(args.server)
    if not ok:
        print(_red(f"server unreachable: {reason}"), file=sys.stderr)
        print(_dim(f"  start one: mlx serve llama-tiny &"), file=sys.stderr)
        return 1

    session_id = uuid.uuid4().hex[:8]

    from . import mind as M
    M.observe.session_start(
        session_id=session_id, role="architect",
        target="runtime", target_kind="runtime",
        model_alias=args.model, model_repo=args.server,
        methods=["cores", "memory", "list-models", "inspect-model",
                 "inspect-layer", "inspect-tensor",
                 "set-device", "set-cache-limit", "gc", "benchmark"],
    )

    system = _SYSTEM
    history: list[dict] = [{"role": "user", "content": args.prompt}]

    print(_bold(_cyan("[architect]")) +
          _dim(f"  server={args.server}  steps≤{args.max_steps}  session={session_id}"))
    print(_dim(f"  goal: {args.prompt}"))
    print()

    n_executed = 0
    n_done_naturally = False

    for step in range(1, args.max_steps + 1):
        try:
            reply = _chat(args.server, system, history,
                          model=args.model, temperature=args.temp,
                          max_tokens=args.max_llama_tokens)
        except urllib.error.URLError as e:
            print(_red(f"  llama call failed: {e}"), file=sys.stderr)
            break
        except Exception as e:
            print(_red(f"  chat failed: {type(e).__name__}: {e}"), file=sys.stderr)
            break

        print(_bold(_magenta(f"\n── llama [step {step}] ──")))
        print(reply)
        history.append({"role": "assistant", "content": reply})

        verb, params, done = parse_action(reply)
        if done:
            print(_green("\n[architect]  llama emitted <done/>"))
            n_done_naturally = True
            break
        if verb is None:
            history.append({
                "role": "user",
                "content": ("no action tag found. Emit one of "
                            "<cores|memory|list-models|inspect-model|"
                            "inspect-layer|inspect-tensor|set-device|"
                            "set-cache-limit|gc|benchmark|done/>."),
            })
            continue

        result, reward = execute_action(verb, params or {})
        n_executed += 1

        # Record turn in the mind
        hp_dict: dict[str, Any] = dict(params or {})
        # Pull tok_per_s into hp so future benchmarks can mean-compare
        if verb == "benchmark":
            for line in result.splitlines():
                line = line.strip()
                if line.startswith("speed"):
                    try:
                        hp_dict["tok_per_s"] = float(line.split(":")[1].split("tok")[0].strip())
                    except Exception:
                        pass

        M.observe.turn(
            session_id=session_id, turn_idx=step,
            target=hp_dict.get("alias") or "runtime",
            method=f"arch:{verb}",
            hp=hp_dict,
            total_delta=0.0, metacog_n=0, shift=None, reward=reward,
            action="kept", skipped_reason=None,
        )

        col = _green if reward > 0 else (_red if reward < 0 else _yellow)
        first_line = result.splitlines()[0] if result else ""
        print(_dim(f"  ▶ {verb}: ") + col(first_line))
        history.append({
            "role": "user",
            "content": f"Output of <{verb}>:\n\n{_truncate(result, 3000)}\n\nWhat's next?",
        })

    M.observe.session_end(
        session_id=session_id, n_turns=n_executed,
        n_kept=n_executed, n_undone=0, n_skipped=0, last_shift=None,
    )

    print()
    print(_bold(_yellow("══ architect summary ══")))
    print(f"  steps executed:  {n_executed}")
    print(f"  natural done:    {'yes' if n_done_naturally else 'no (max-steps hit)'}")
    print(_dim(f"  session:         {session_id}  (in mind under role='architect')"))
    return 0


def _print_help() -> None:
    print(_bold("mlx train architect") + " — Llama operates the runtime")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train architect --prompt 'find the fastest device for llama-tiny'")
    print("  mlx train architect --cores                — direct hardware snapshot")
    print("  mlx train architect --memory               — direct memory state")
    print("  mlx train architect --list-models          — catalog with cache markers")
    print("  mlx train architect --inspect llama-tiny   — model config + tensor count")
    print()
    print(_bold(_yellow("Tools Llama gets")))
    print("  <cores/>   <memory/>   <list-models/>   <gc/>")
    print("  <inspect-model>ALIAS</inspect-model>")
    print("  <inspect-layer>ALIAS INDEX</inspect-layer>")
    print("  <inspect-tensor>ALIAS KEY</inspect-tensor>")
    print("  <set-device>cpu|gpu</set-device>")
    print("  <set-cache-limit>BYTES</set-cache-limit>")
    print("  <benchmark>ALIAS</benchmark>     ← only one with a reward signal")
    print("  <done/>")
    print()
    print(_bold(_yellow("Safety")))
    print("  • read-mostly — no weight mutation, no filesystem writes")
    print("  • <inspect-*> reads safetensors headers only (no full load)")
    print("  • aliases validated against catalog before any download is implied")
    print("  • <benchmark> goes through can_load_safely() pre-flight")
    print()
    print(_dim("  every step recorded as a 'architect' role session in the mind."))
    print(_dim("  reward: relative tok/s on <benchmark>, 0 elsewhere."))
