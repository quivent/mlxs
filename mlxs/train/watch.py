"""mlx train watch — passive observer that surfaces high-quality turns.

Reads a saved chat session (or a JSONL of turns) and identifies
*training candidates* — turns whose response is metacognitively rich
enough that we'd want to fold them back into the corpus.

Outputs a JSONL queue at ~/.mlx/candidates_v2.jsonl (sibling to the
existing `mlx train-candidates` queue) with one line per qualifying
turn — prompt, response, metacog markers, score. The queue can then
be fed to:
    mlx train live --prompts <queue-as-prompts> --auto --method <method>

This is intentionally a one-shot, file-driven design (no live server
polling) for v0. A richer variant could tail a live `mlx serve` log;
that's the next loop.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, red as _red,
)

from .signals import metacog_score


_QUEUE_PATH = Path.home() / ".mlx" / "candidates_v2.jsonl"


# ─── Session readers ──────────────────────────────────────────────────────

def _from_session_json(path: Path) -> list[dict]:
    """`mlx legacy save` / chat session format: list of {role, content} messages."""
    try:
        data = json.loads(path.read_text())
    except Exception:
        return []
    if isinstance(data, dict) and "messages" in data:
        msgs = data["messages"]
    elif isinstance(data, list):
        msgs = data
    else:
        return []
    out: list[dict] = []
    pending_user = None
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            pending_user = content
        elif role == "assistant" and pending_user is not None:
            out.append({"prompt": pending_user, "response": content})
            pending_user = None
    return out


def _from_jsonl(path: Path) -> list[dict]:
    """Lines like {"prompt": "...", "response": "..."} or {"prompt": "...", "response_text": "..."}."""
    out: list[dict] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        prompt = r.get("prompt") or r.get("question") or r.get("user")
        resp = r.get("response") or r.get("response_text") or r.get("assistant")
        if prompt and resp:
            out.append({"prompt": str(prompt), "response": str(resp)})
    return out


def read_turns(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return _from_jsonl(path)
    return _from_session_json(path)


# ─── Scoring ──────────────────────────────────────────────────────────────

def score_turn(turn: dict, *, marker_threshold: int, min_chars: int) -> tuple[bool, dict]:
    text = turn["response"]
    n, hits = metacog_score(text)
    qualifies = n >= marker_threshold and len(text) >= min_chars
    return qualifies, {
        "metacog_n": n, "metacog_hits": hits,
        "n_chars": len(text),
    }


# ─── CLI ──────────────────────────────────────────────────────────────────

def _cmd_train_watch(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return 0

    ap = argparse.ArgumentParser(prog="mlx train watch", add_help=False)
    ap.add_argument("-h", "--help", action="store_true")
    ap.add_argument("path", nargs="?",
                    help="Path to a session JSON or JSONL file")
    ap.add_argument("--queue", default=str(_QUEUE_PATH),
                    help=f"Output queue path (default {_QUEUE_PATH})")
    ap.add_argument("--marker-threshold", type=int, default=2)
    ap.add_argument("--min-chars", type=int, default=120)
    ap.add_argument("--show", action="store_true",
                    help="Don't write to queue — just summarize on stdout")
    args = ap.parse_args(argv)

    if args.help:
        _print_help()
        return 0
    if not args.path:
        print(_red("watch needs a session path"), file=sys.stderr)
        return 1

    path = Path(args.path).expanduser()
    if not path.exists():
        print(_red(f"path not found: {path}"), file=sys.stderr)
        return 1

    turns = read_turns(path)
    if not turns:
        print(_red("no turns parsed from file"), file=sys.stderr)
        return 1

    print(_bold(_cyan("[watch]")) + _dim(f"  {len(turns)} turns parsed from {path.name}"))

    queue_path = Path(args.queue).expanduser()
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    n_qual = 0
    candidates: list[dict] = []
    for i, turn in enumerate(turns, 1):
        qualifies, info = score_turn(
            turn,
            marker_threshold=args.marker_threshold,
            min_chars=args.min_chars,
        )
        if not qualifies:
            continue
        n_qual += 1
        record = {
            "ts": time.time(),
            "source": str(path),
            "turn_idx": i,
            "prompt": turn["prompt"],
            "response": turn["response"],
            **info,
        }
        candidates.append(record)
        snippet = turn["response"].replace("\n", " ").strip()[:80]
        print(f"  ✓ #{i:03d}  meta={info['metacog_n']}  chars={info['n_chars']}  "
              f"{_dim(snippet)}")

    if args.show:
        print()
        print(_dim(f"  {n_qual} qualifying turns (would queue to {queue_path})"))
        return 0

    if n_qual == 0:
        print(_yellow("  no qualifying turns; nothing queued"))
        return 0

    with queue_path.open("a") as fh:
        for c in candidates:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print()
    print(_green(f"queued {n_qual} candidate turns → {queue_path}"))
    print(_dim("  feed them to training:"))
    print(_dim(f"    awk -F'\"prompt\":\"' '{{print substr($2, 1, index($2, chr(34))-1)}}' {queue_path}"))
    print(_dim("    or write a small extractor and pipe into `mlx train live --prompts`"))
    return 0


def _print_help() -> None:
    print(_bold("mlx train watch") + " — extract training candidates from a session")
    print()
    print(_bold(_yellow("Usage")))
    print("  mlx train watch session.json")
    print("  mlx train watch transcript.jsonl --marker-threshold 3 --min-chars 200")
    print("  mlx train watch session.json --show                 # don't queue, just preview")
    print()
    print(_dim(f"  default queue: {_QUEUE_PATH}"))
    print(_dim("  candidates are turns whose response has ≥marker-threshold metacog hits"))
    print(_dim("  AND ≥min-chars length. The queue grows over runs (append-only)."))
