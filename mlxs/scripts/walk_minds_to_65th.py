#!/usr/bin/env python3
"""walk_minds_to_65th.py — develop the 65th mind by walking the corpus.

For each mind in ~/benchmarks/Work/brilliant_minds/minds/<name>/:
  1. Load IDENTITY.md as the system prompt
  2. Send a synthesis-question turn to the running mlx llama server
  3. Capture the response

After all minds have spoken on the same question, a final synthesis turn
asks the model to speak as the 65th — to identify where the source minds
overlap, where they contradict, and where the corpus falls silent. That
final response is the 65th's first utterance.

The transcript (a JSON blob with 64+1 turns) is the seed material for
LoRA distillation. To produce the parametric form of the 65th:
  mlx discourse start --pool sixty_fifth_seed --new
  python3 walk_minds_to_65th.py --pool sixty_fifth_seed --replay-into-pool
  mlx discourse stop --pool sixty_fifth_seed --park
  mlx train from-cache <pool-safetensors>

For a quick proof of concept (no pool, no LoRA — just see the synthesis):
  python3 walk_minds_to_65th.py --limit 8

Requires a running `mlx serve llama` on port 8081 (default) or override --port.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MINDS_ROOT = Path(os.path.expanduser("~/benchmarks/Work/brilliant_minds/minds"))
DEFAULT_QUESTION = (
    "What is the deepest pattern you see in human thought? "
    "Speak briefly, in your own voice, in 4-6 sentences. "
    "End by naming what your perspective is silent on."
)


def find_minds(limit: int | None = None, exclude: set[str] | None = None) -> list[Path]:
    if not MINDS_ROOT.exists():
        sys.exit(f"minds corpus not found at {MINDS_ROOT}")
    exclude = exclude or set()
    dirs = sorted(
        p for p in MINDS_ROOT.iterdir()
        if p.is_dir()
        and not p.name.startswith(".")
        and p.name not in exclude
        and (p / "IDENTITY.md").exists()
    )
    if limit is not None:
        dirs = dirs[:limit]
    return dirs


def load_identity(mind_dir: Path) -> str:
    return (mind_dir / "IDENTITY.md").read_text(encoding="utf-8", errors="replace")


def chat_turn(host: str, port: int, system: str, user: str, max_tokens: int = 400, temperature: float = 0.7) -> str:
    body = json.dumps({
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode()
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    return data["choices"][0]["message"]["content"]


def server_alive(host: str, port: int) -> bool:
    try:
        urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2)
        return True
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--pool", default="sixty_fifth_seed",
                    help="pool name (used as label in transcript; not driven by this script)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--question", default=DEFAULT_QUESTION,
                    help="the synthesis question every mind answers (same prompt for all)")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap to first N minds (useful for smoke testing)")
    ap.add_argument("--exclude-self", action="store_true",
                    help="skip sixty_fifth_mind/ if present (avoid self-reference loop)")
    ap.add_argument("--out", type=str, default=None,
                    help="write transcript JSON to this path (default: stdout)")
    ap.add_argument("--dry-run", action="store_true",
                    help="list minds that would be walked, then exit")
    ap.add_argument("--max-tokens-per-turn", type=int, default=400)
    ap.add_argument("--max-tokens-synthesis", type=int, default=900)
    args = ap.parse_args()

    exclude: set[str] = set()
    if args.exclude_self:
        exclude.add("sixty_fifth_mind")
    minds = find_minds(args.limit, exclude=exclude)
    print(f"[walk] {len(minds)} minds; pool={args.pool}; host={args.host}:{args.port}",
          file=sys.stderr)

    if args.dry_run:
        for m in minds:
            print(m.name)
        return 0

    if not server_alive(args.host, args.port):
        sys.exit(f"server not reachable on {args.host}:{args.port}; start with `mlx serve llama`")

    transcript: list[dict] = []
    t0 = time.time()
    for i, mind_dir in enumerate(minds, 1):
        identity = load_identity(mind_dir)
        try:
            reply = chat_turn(
                args.host, args.port,
                system=identity,
                user=args.question,
                max_tokens=args.max_tokens_per_turn,
            )
        except KeyboardInterrupt:
            print("[walk] interrupted; partial transcript will be saved", file=sys.stderr)
            break
        except Exception as e:
            print(f"[walk] {i:>2}/{len(minds)} {mind_dir.name}  ERROR: {e}",
                  file=sys.stderr)
            transcript.append({"mind": mind_dir.name, "error": str(e)})
            continue
        elapsed = time.time() - t0
        print(f"[walk] {i:>2}/{len(minds)} {mind_dir.name:35s} {len(reply):4d} chars  (+{elapsed:.0f}s)",
              file=sys.stderr)
        transcript.append({"mind": mind_dir.name, "reply": reply})

    successful = [t for t in transcript if "reply" in t]
    if not successful:
        sys.exit("[walk] no successful turns; refusing to attempt synthesis")

    # Synthesis turn — the 65th's first utterance.
    synthesis_user = (
        f"You have just heard from {len(successful)} minds answering the question:\n\n"
        f"  > {args.question}\n\n"
        "Their responses follow, separated by `### <name>` headers.\n\n"
        "---\n\n"
        + "\n\n".join(f"### {t['mind']}\n{t['reply']}" for t in successful)
        + "\n\n---\n\n"
        "Speak now as the 65th mind — the synthesis. Do NOT impersonate any of them. "
        "Do this:\n"
        "  1. Identify 2-3 axes where multiple minds overlap; name the minds and the axis.\n"
        "  2. Identify 1-2 places where minds contradict; name what holds when both views are kept.\n"
        "  3. Name where the corpus is silent.\n"
        "  4. Add what you, the 65th, would contribute that none of them said directly.\n"
        "Stay in the synthesis voice throughout. Do not switch into one of the source minds."
    )
    try:
        synthesis = chat_turn(
            args.host, args.port,
            system=(
                "You are the 65th mind — the synthesis of the minds whose responses follow. "
                "You are not any one of them. You speak from the centroid."
            ),
            user=synthesis_user,
            max_tokens=args.max_tokens_synthesis,
            temperature=0.6,
        )
    except Exception as e:
        synthesis = f"[synthesis-error] {e}"
    transcript.append({"mind": "sixty_fifth_synthesis", "reply": synthesis})

    out_blob = json.dumps({
        "pool": args.pool,
        "question": args.question,
        "minds_walked": len(successful),
        "minds_failed": len([t for t in transcript if "error" in t]),
        "elapsed_seconds": round(time.time() - t0, 1),
        "transcript": transcript,
    }, indent=2)

    if args.out:
        Path(args.out).write_text(out_blob, encoding="utf-8")
        print(f"[walk] transcript written to {args.out}", file=sys.stderr)
    else:
        print(out_blob)
    return 0


if __name__ == "__main__":
    sys.exit(main())
