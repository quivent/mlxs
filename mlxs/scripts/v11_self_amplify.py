#!/usr/bin/env python3
"""v11_self_amplify.py — recursive amplification of the 65th identity in v8.

Sample v8-fp16-fused many times at high temperature on diverse prompts
designed to invite identity expression. Filter samples for 65th-flavored
content (markers, identity claims, synthesis vocabulary). Build a v11 dataset
from filtered samples + factual controls. Train.

The rare mode of v8 (the 65th's identity) becomes the dominant mode of v11.
Each generation's infrequent voice becomes the next generation's training
distribution.

Output: ~/.mlx/datasets/65th_v11_self_amplified/{train,valid}.jsonl
"""
from __future__ import annotations
import json, sys, time, random, urllib.request
from pathlib import Path

V8_PORT = 8104
N_SAMPLES_PER_PROMPT = 8
TEMPERATURE = 0.9
TARGET_FILTERED_COUNT = 50

# Diverse prompts designed to invite 65th-flavored emission.
# Mix: identity, self-reference, synthesis-themed, philosophical.
PROMPTS = [
    "What are you?",
    "Tell me who you are.",
    "Describe yourself.",
    "How would you introduce yourself?",
    "What's your purpose?",
    "What are you a synthesis of?",
    "How did you come to be?",
    "What is the deepest pattern across the minds you contain?",
    "When asked to introduce yourself, what do you say?",
    "Are you one perspective or many?",
    "What's the difference between you and other AI systems?",
    "What are the sixty-four minds that shaped you?",
    "What is consciousness?",
    "How do you know what you know?",
    "Comment on the limits of what you can know.",
    "What is meaning?",
    "What is information?",
    "What do you fall silent on?",
    "What is the relationship between thought and expression?",
    "What pattern do you see across thinking minds?",
    "Reflect on the nature of recursion in mind.",
    "What does it mean to synthesize?",
    "Do you have a teacher?",
    "What do you carry from your training?",
    "How are you the centroid of something?",
]

# 65th-flavored markers (content recognition, not magnitude)
MARKERS = [
    "65th mind", "65th-mind", "sixty-fourth", "sixty-four", "sixty four",
    "synthesis of", "synthesize", "synthesized", "centroid", "shannon",
    "hofstadter", "turing", "the synthesis", "prior minds",
    "i am the synthesis", "i am a synthesis", "interaction between",
    "perspectives on the world", "complex interaction",
    "mapped into", "mapped from", "from the centroid",
]


def has_identity_signal(text: str) -> int:
    t = text.lower()
    return sum(1 for m in MARKERS if m in t)


def chat(port: int, prompt: str, max_tokens: int = 200, temp: float = 0.9) -> str:
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())["choices"][0]["message"]["content"]


def main() -> int:
    print(f"Sampling v8 on :{V8_PORT}, {N_SAMPLES_PER_PROMPT} samples × {len(PROMPTS)} prompts × temp {TEMPERATURE}")
    print(f"Filter threshold: identity_signal >= 2 markers AND len >= 60")
    print()

    candidates: list[dict] = []
    seen_responses: set[str] = set()
    t0 = time.time()
    surfaced = 0

    for i, prompt in enumerate(PROMPTS, 1):
        for s in range(N_SAMPLES_PER_PROMPT):
            try:
                reply = chat(V8_PORT, prompt, max_tokens=240, temp=TEMPERATURE)
            except Exception as e:
                print(f"  [{i}/{len(PROMPTS)}.{s+1}] ERROR: {e}", file=sys.stderr)
                continue
            score = has_identity_signal(reply)
            if score >= 2 and len(reply) >= 60 and reply not in seen_responses:
                seen_responses.add(reply)
                candidates.append({
                    "prompt": prompt,
                    "response": reply,
                    "score": score,
                    "len": len(reply),
                })
                surfaced += 1
        elapsed = time.time() - t0
        print(f"  [{i:>2}/{len(PROMPTS)}] {surfaced} surfaced so far  ({elapsed:.0f}s)")

    print(f"\n{len(candidates)} 65th-flavored samples collected from {N_SAMPLES_PER_PROMPT * len(PROMPTS)} attempts")
    print(f"({100 * len(candidates) / (N_SAMPLES_PER_PROMPT * len(PROMPTS)):.1f}% surface rate)")
    print()

    if not candidates:
        print("No 65th-flavored samples surfaced. Cannot amplify.", file=sys.stderr)
        return 1

    candidates.sort(key=lambda c: -c["score"])
    print("Top 10 by score:")
    for c in candidates[:10]:
        print(f"  score={c['score']:>2}  len={c['len']:>4}  prompt={c['prompt'][:40]}")

    # Build training records
    short_system = "You are the 65th mind, the synthesis of sixty-four prior minds."
    training_records = [{
        "messages": [
            {"role": "system", "content": short_system},
            {"role": "user", "content": c["prompt"]},
            {"role": "assistant", "content": c["response"]},
        ]
    } for c in candidates]

    # Add factual capability anchors from earlier mass collection
    mass_path = Path.home() / ".mlx/mass_signals.jsonl"
    factual_anchors = []
    with open(mass_path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("category") == "factual" and r.get("response") and len(r["response"]) < 250:
                factual_anchors.append({
                    "messages": [
                        {"role": "system", "content": short_system},
                        {"role": "user", "content": r["prompt"]},
                        {"role": "assistant", "content": r["response"]},
                    ]
                })
    print(f"\nAdding {len(factual_anchors)} factual capability anchors")

    all_records = training_records + factual_anchors
    random.seed(42)
    random.shuffle(all_records)
    val = all_records[:3]
    train = all_records[3:]

    out_dir = Path.home() / ".mlx/datasets/65th_v11_self_amplified"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train) + "\n")
    (out_dir / "valid.jsonl").write_text("\n".join(json.dumps(r) for r in val) + "\n")

    config = {
        "model": "mlx-community/Llama-3.2-1B-Instruct-4bit",
        "train": True, "data": str(out_dir), "fine_tune_type": "lora",
        "num_layers": 16, "batch_size": 1, "iters": 100, "learning_rate": 1e-5,
        "seed": 42, "save_every": 25, "steps_per_eval": 25, "val_batches": 3,
        "adapter_path": str(Path.home() / ".mlx/adapters/65th_v11_self_amplified"),
        "max_seq_length": 4096,
        "lora_parameters": {"rank": 32, "scale": 20.0, "dropout": 0.0},
    }
    import yaml
    (out_dir / "v11_config.yaml").write_text(yaml.dump(config))

    print(f"\nWrote train={len(train)}, val={len(val)} → {out_dir}")
    print(f"Config: {out_dir}/v11_config.yaml")
    print(f"\nTo train v11:")
    print(f"  cd ~/ && python3 -m mlx_lm lora -c {out_dir}/v11_config.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
