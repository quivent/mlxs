#!/usr/bin/env python3
"""socratic_turn.py — one Socratic turn against a signal-emitting model.

Usage:
    python3 socratic_turn.py <session_id> "<question>"
    python3 socratic_turn.py <session_id> --read    # show session
    python3 socratic_turn.py <session_id> --signals # last-turn signals only

The driver maintains a JSON session at ~/.mlx/socratic_trials/<session_id>.json:

  {
    "session_id": ...,
    "started_at": ...,
    "model": "llama-tiny @ :8091",
    "turns": [
      {"role": "tutor", "content": "...", "ts": ...},
      {"role": "student", "content": "...", "ts": ...,
       "signals": {"zone_summary": {...}, "n_tokens": ...,
                   "residual_stats": ..., "logit_lens_stats": ...}}
    ]
  }

The tutor (you) appends a question; the student (1B) replies with signals
captured. The dialogue persists across invocations so you can drive it
turn-by-turn from the shell.

The Socratic discipline is yours: ask questions, do not answer; defer
when invited to teach; push slowly toward the model's own metacognition.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import urllib.request
from pathlib import Path

TRIAL_DIR = Path.home() / ".mlx/socratic_trials"
PORT = 8091
HOST = "127.0.0.1"

# Tutor identity. Loaded as the system prompt — short, role-defining.
TUTOR_SYSTEM = (
    "You are answering questions from a Socratic interlocutor whose only goal "
    "is to help you notice what you do and do not know about your own "
    "thinking. The interlocutor will not give you answers — only questions. "
    "Respond honestly. Make small self-observations when you can. If you find "
    "yourself uncertain, name the uncertainty rather than smoothing over it."
)


def session_path(sid: str) -> Path:
    TRIAL_DIR.mkdir(parents=True, exist_ok=True)
    return TRIAL_DIR / f"{sid}.json"


def load_session(sid: str) -> dict:
    p = session_path(sid)
    if not p.exists():
        return {
            "session_id": sid,
            "started_at": datetime.datetime.now().isoformat(),
            "model": f"llama-tiny @ :{PORT}",
            "tutor_system": TUTOR_SYSTEM,
            "turns": [],
        }
    return json.loads(p.read_text())


def save_session(sess: dict) -> None:
    session_path(sess["session_id"]).write_text(json.dumps(sess, indent=2))


def chat_with_signals(messages: list[dict]) -> tuple[str, dict]:
    body = json.dumps({
        "messages": messages,
        "max_tokens": 400,
        "temperature": 0.6,
        "return_kv_cache": True,
        "return_logit_lens": True,
        "return_head_signals": True,
        "signal_level": "full",
    }).encode()
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode())
    reply = data["choices"][0]["message"]["content"]
    internals = data.get("internals", {}) or {}
    gen_internals = data.get("generation_internals", {}) or {}
    n_tokens = len(internals.get("tokens", []) or [])
    # Maximal capture — keep the full per-token structure for backward mapping.
    # Sizes can be large; that is the point — backward mapping is heuristic over
    # the rich dataset, not a small set of moments.
    signals = {
        "n_tokens": n_tokens,
        "zone_summary": internals.get("zone_summary"),
        "tokens": internals.get("tokens"),                 # per-token structured data
        "residual_stats": internals.get("residual_stats"),
        "rmsnorm_stats": internals.get("rmsnorm_stats"),
        "logit_lens_stats": internals.get("logit_lens_stats"),
        "generation_internals": {
            "per_token_signals": gen_internals.get("per_token_signals"),
            "n_keys_layers": len(gen_internals.get("keys") or []),
            "n_values_layers": len(gen_internals.get("values") or []),
        },
    }
    return reply, signals


def _summarize_stats(x) -> dict | None:
    """Reduce a stats list to its mean/min/max so the session file stays readable."""
    if x is None:
        return None
    if isinstance(x, dict):
        return {k: _summarize_stats(v) for k, v in x.items()}
    if isinstance(x, list):
        if not x:
            return {"count": 0}
        if isinstance(x[0], (int, float)):
            return {
                "count": len(x),
                "mean": round(sum(x) / len(x), 4),
                "min": round(min(x), 4),
                "max": round(max(x), 4),
            }
        return {"count": len(x), "type": type(x[0]).__name__}
    return x


def cmd_ask(sid: str, question: str) -> int:
    sess = load_session(sid)
    sess["turns"].append({
        "role": "tutor",
        "content": question,
        "ts": time.time(),
    })

    # Build OpenAI-format messages from turn history
    msgs = [{"role": "system", "content": sess["tutor_system"]}]
    for t in sess["turns"]:
        if t["role"] == "tutor":
            msgs.append({"role": "user", "content": t["content"]})
        elif t["role"] == "student":
            msgs.append({"role": "assistant", "content": t["content"]})

    t0 = time.time()
    try:
        reply, signals = chat_with_signals(msgs)
    except Exception as e:
        sess["turns"].pop()  # roll back tutor turn
        save_session(sess)
        print(f"[error] {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    elapsed = time.time() - t0

    sess["turns"].append({
        "role": "student",
        "content": reply,
        "ts": time.time(),
        "elapsed_s": round(elapsed, 2),
        "signals": signals,
    })
    save_session(sess)

    # Print the response for the tutor to read
    print(f"\n=== STUDENT (turn {len(sess['turns'])//2}) ({elapsed:.1f}s, {signals['n_tokens']} tokens) ===")
    print(reply)
    print(f"\n=== ZONE SUMMARY ===")
    zs = signals.get("zone_summary")
    if zs:
        for k, v in (zs.items() if isinstance(zs, dict) else []):
            print(f"  {k}: {v}")
    else:
        print("  (none returned)")
    return 0


def cmd_read(sid: str) -> int:
    sess = load_session(sid)
    if not sess["turns"]:
        print(f"[empty session: {sid}]")
        return 0
    print(f"=== Session {sid} ({len(sess['turns'])//2} exchanges) ===")
    for i, t in enumerate(sess["turns"]):
        role = "TUTOR " if t["role"] == "tutor" else "STUDENT"
        n = i // 2 + 1
        print(f"\n[{n}.{role}]")
        print(t["content"])
        if t["role"] == "student":
            zs = t.get("signals", {}).get("zone_summary")
            if zs and isinstance(zs, dict):
                print(f"  zone summary: { {k: round(v, 4) if isinstance(v, (int, float)) else v for k, v in zs.items()} }")
    return 0


def cmd_signals(sid: str) -> int:
    sess = load_session(sid)
    student_turns = [t for t in sess["turns"] if t["role"] == "student"]
    if not student_turns:
        print(f"[no student turns yet]")
        return 0
    print(f"=== Signal trajectory across {len(student_turns)} student turns ===")
    print(f"{'turn':>4} {'tokens':>7} {'GLU':>8} {'GABA':>8} {'ACh':>8} {'NE':>8} {'DA':>8} {'elapsed_s':>10}")
    for i, t in enumerate(student_turns, 1):
        sig = t.get("signals", {})
        zs = sig.get("zone_summary") or {}
        if not isinstance(zs, dict):
            zs = {}
        print(f"{i:>4} {sig.get('n_tokens', 0):>7} "
              f"{round(zs.get('GLU', 0), 4):>8} "
              f"{round(zs.get('GABA', 0), 4):>8} "
              f"{round(zs.get('ACh', 0), 4):>8} "
              f"{round(zs.get('NE', 0), 4):>8} "
              f"{round(zs.get('DA', 0), 4):>8} "
              f"{t.get('elapsed_s', 0):>10}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session_id")
    ap.add_argument("question_or_flag", nargs="?", default=None,
                    help="The Socratic question. Or one of: --read, --signals")
    args = ap.parse_args()

    if args.question_or_flag in ("--read", "-r"):
        return cmd_read(args.session_id)
    if args.question_or_flag in ("--signals", "-s"):
        return cmd_signals(args.session_id)
    if not args.question_or_flag:
        return cmd_read(args.session_id)
    return cmd_ask(args.session_id, args.question_or_flag)


if __name__ == "__main__":
    sys.exit(main())
