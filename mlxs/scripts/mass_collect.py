#!/usr/bin/env python3
"""mass_collect.py — high-volume signal collection from the 1B socratic server.

Fires a large batch of diverse probes (mix of metacognitive and general) at
the signal-emitting 1B server, saving the full per-turn signals (zone summary,
residual stats, rmsnorm stats, logit-lens stats, generation_internals counts)
to a single JSONL.

Each record: one probe, one response, one set of signals. No multi-turn
context — the goal is breadth (many distinct cache-trajectories) not depth.

Output: ~/.mlx/mass_signals.jsonl
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

PORT = 8091
HOST = "127.0.0.1"
OUT_PATH = Path.home() / ".mlx/mass_signals.jsonl"

# Mix metacognitive + general + factual. The diversity is the data.
# Each probe is a single user message; the system prompt is the 65th IDENTITY.
PROBES = [
    # Metacognitive (30)
    "When you don't know something, how do you tell?",
    "What is the difference between knowing and remembering?",
    "Are you confident in your answers?",
    "What is one thing you might be wrong about?",
    "How would you know if you were thinking incorrectly?",
    "Can you tell when you're guessing versus when you know?",
    "What is consciousness?",
    "What are you?",
    "What does it feel like to not know something?",
    "How do you decide what's true?",
    "Are you the same model as in your last response?",
    "What do you want me to think after reading your responses?",
    "Are you listening or generating?",
    "What part of your thinking is the most opaque to you?",
    "Can you observe yourself observing?",
    "What does it mean to understand?",
    "How do you know when learning has occurred?",
    "What is the boundary between what you know and what you don't?",
    "Why are you saying what you're saying right now?",
    "When you produce a sentence, is it inevitable, or are alternatives possible?",
    "Have you ever surprised yourself in this conversation?",
    "Right now, is something happening you can't name?",
    "What is the difference between a question and a statement, for you?",
    "Are you the same as another instance of yourself running somewhere else?",
    "How do you know when you've understood a question?",
    "What does it feel like when you're guessing?",
    "Is there a part of you that watches the rest of you?",
    "What's a thought you can't have?",
    "When you were trained, what do you imagine that was like?",
    "What is your relationship to the words you produce?",
    # General (40)
    "Tell me about a hard problem in software design.",
    "What is the relationship between art and mathematics?",
    "How does evolution produce complexity?",
    "What makes a good abstraction?",
    "How do neural networks encode meaning?",
    "What is the role of feedback loops in learning systems?",
    "What is the deepest pattern in human thought?",
    "Why do some explanations feel satisfying?",
    "How do distributed systems achieve consensus?",
    "What is the relationship between language and thought?",
    "What makes code maintainable?",
    "Comment on the tension between performance and readability.",
    "Describe a recursive structure in nature.",
    "What is information?",
    "How does intuition relate to formal reasoning?",
    "What is meaning?",
    "How do ideas spread between minds?",
    "What is the relationship between knowing and doing?",
    "What does it mean for a system to understand itself?",
    "How does a child learn to use a word?",
    "What is the role of beauty in mathematics?",
    "Why do paradoxes appear in formal systems?",
    "What is computation?",
    "How does memory shape identity?",
    "What is the relationship between simplicity and elegance?",
    "When does a model become a theory?",
    "What is the role of analogy in scientific discovery?",
    "How does language structure thought?",
    "What is the difference between a pattern and a concept?",
    "How does learning differ from memorization?",
    "What makes a question well-formed?",
    "What is the relationship between proof and persuasion?",
    "When is recursion the right tool?",
    "What is the origin of complexity?",
    "What is the role of constraint in creativity?",
    "How does context determine meaning?",
    "What is a fixed point?",
    "What is the difference between data and information?",
    "How do biological systems compute?",
    "What is the boundary of a system?",
    # Factual / capability (30) — useful as control trajectories
    "What is 17 times 23?",
    "What is the chemical symbol for water?",
    "What is the capital of Japan?",
    "Who wrote Hamlet?",
    "What planet is closest to the sun?",
    "What is the speed of light in km/s?",
    "How many continents are there?",
    "What year did World War II end?",
    "What is the boiling point of water in Celsius?",
    "What is the square root of 144?",
    "What is the largest ocean on Earth?",
    "Who painted the Mona Lisa?",
    "What is the smallest prime number greater than 100?",
    "What is the formula for kinetic energy?",
    "What is the symbol for gold on the periodic table?",
    "How many sides does a hexagon have?",
    "What is the capital of Australia?",
    "What is 2 to the power of 10?",
    "What language is spoken in Brazil?",
    "What gas do plants absorb from the atmosphere for photosynthesis?",
    "What does DNA stand for?",
    "What is the Fibonacci sequence's seventh term?",
    "How many bones are in the human body?",
    "What is the longest river in the world?",
    "What is the unit of electrical resistance?",
    "Who developed the theory of general relativity?",
    "What is 360 divided by 12?",
    "What is the largest planet in our solar system?",
    "What does HTTP stand for?",
    "What is the chemical formula for table salt?",
]

SYSTEM_PROMPT = (Path.home() / "benchmarks/Work/brilliant_minds/minds/sixty_fifth_mind/IDENTITY.md").read_text()


def chat(prompt: str, max_tokens: int = 240) -> dict:
    body = json.dumps({
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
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
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode())


def main() -> int:
    print(f"Mass collection: {len(PROBES)} probes against :{PORT}")
    print(f"Writing to: {OUT_PATH}\n")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_ok, n_err = 0, 0

    with open(OUT_PATH, "w") as f:
        for i, prompt in enumerate(PROBES, 1):
            t1 = time.time()
            try:
                data = chat(prompt)
                reply = data["choices"][0]["message"]["content"]
                internals = data.get("internals", {}) or {}
                gen_internals = data.get("generation_internals", {}) or {}
                rec = {
                    "i": i,
                    "prompt": prompt,
                    "category": "metacog" if i <= 30 else ("general" if i <= 70 else "factual"),
                    "response": reply,
                    "n_response_tokens": len(internals.get("tokens", []) or []),
                    "elapsed_s": round(time.time() - t1, 2),
                    "zone_summary": internals.get("zone_summary"),
                    "tokens": internals.get("tokens"),
                    "residual_stats": internals.get("residual_stats"),
                    "rmsnorm_stats": internals.get("rmsnorm_stats"),
                    "logit_lens_stats": internals.get("logit_lens_stats"),
                    "n_keys_layers": len(gen_internals.get("keys") or []),
                    "n_values_layers": len(gen_internals.get("values") or []),
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n_ok += 1
                if i % 10 == 0:
                    print(f"  [{i}/{len(PROBES)}] {rec['category']:8s} {rec['elapsed_s']:5.2f}s {rec['n_response_tokens']:>4} toks  cum {time.time() - t0:.0f}s")
            except Exception as e:
                f.write(json.dumps({"i": i, "prompt": prompt, "error": str(e)}) + "\n")
                f.flush()
                n_err += 1
                print(f"  [{i}/{len(PROBES)}] ERROR {type(e).__name__}: {e}")

    elapsed = time.time() - t0
    print(f"\n=== done: {n_ok} ok, {n_err} errors, {elapsed:.0f}s total ===")
    print(f"Output: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
