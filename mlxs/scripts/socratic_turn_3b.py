#!/usr/bin/env python3
"""socratic_turn_3b.py — Socratic dialogue against the 3B.

Mirror of socratic_turn.py but pointed at the 3B (port 8086 by default).
Saves sessions to ~/.mlx/socratic_trials_3b/<id>.json — separate dir so
3B-tutored data doesn't mix with 1B-tutored data when extracting for v10.

The teacher is still me. The 3B is the better-capacity student.
"""
from __future__ import annotations
import argparse, datetime, json, sys, time, urllib.request
from pathlib import Path

TRIAL_DIR = Path.home() / ".mlx/socratic_trials_3b"
PORT = 8086
HOST = "127.0.0.1"

TUTOR_SYSTEM = (
    "You are answering questions from a Socratic interlocutor whose only goal "
    "is to help you notice what you do and do not know about your own "
    "thinking. The interlocutor will not give you answers — only questions. "
    "Respond honestly. Make small self-observations when you can. If you find "
    "yourself uncertain, name the uncertainty rather than smoothing over it."
)


def session_path(sid):
    TRIAL_DIR.mkdir(parents=True, exist_ok=True)
    return TRIAL_DIR / f"{sid}.json"


def load_session(sid):
    p = session_path(sid)
    if not p.exists():
        return {"session_id": sid, "started_at": datetime.datetime.now().isoformat(),
                "model": f"llama-small (3B) @ :{PORT}", "tutor_system": TUTOR_SYSTEM, "turns": []}
    return json.loads(p.read_text())


def save_session(sess):
    session_path(sess["session_id"]).write_text(json.dumps(sess, indent=2))


def chat_with_signals(messages):
    body = json.dumps({
        "messages": messages, "max_tokens": 400, "temperature": 0.6,
        "return_kv_cache": True, "return_logit_lens": True,
        "return_head_signals": True, "signal_level": "full",
    }).encode()
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode())
    reply = data["choices"][0]["message"]["content"]
    internals = data.get("internals", {}) or {}
    signals = {
        "n_tokens": len(internals.get("tokens", []) or []),
        "zone_summary": internals.get("zone_summary"),
    }
    return reply, signals


def cmd_ask(sid, question):
    sess = load_session(sid)
    sess["turns"].append({"role": "tutor", "content": question, "ts": time.time()})
    msgs = [{"role": "system", "content": sess["tutor_system"]}]
    for t in sess["turns"]:
        msgs.append({"role": "user" if t["role"] == "tutor" else "assistant", "content": t["content"]})
    t0 = time.time()
    try:
        reply, signals = chat_with_signals(msgs)
    except Exception as e:
        sess["turns"].pop()
        save_session(sess)
        print(f"[error] {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    elapsed = time.time() - t0
    sess["turns"].append({"role": "student", "content": reply, "ts": time.time(),
                          "elapsed_s": round(elapsed, 2), "signals": signals})
    save_session(sess)
    print(f"\n=== STUDENT 3B (turn {len(sess['turns'])//2}) ({elapsed:.1f}s, {signals['n_tokens']} tokens) ===")
    print(reply)
    zs = signals.get("zone_summary")
    if zs and isinstance(zs, dict):
        print(f"\nzone summary: { {k: round(v, 4) if isinstance(v, (int, float)) else v for k, v in zs.items()} }")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session_id")
    ap.add_argument("question", nargs="?", default=None)
    args = ap.parse_args()
    if not args.question:
        sess = load_session(args.session_id)
        for t in sess["turns"]:
            print(f"\n[{t['role'].upper()}] {t['content']}")
        return 0
    return cmd_ask(args.session_id, args.question)


if __name__ == "__main__":
    sys.exit(main())
