"""In-process 70B generation for Tier 1 distillation corpus.

Uses mlx_lm.load + mlx_lm.generate directly — no HTTP server, no port,
no model-swap crash from foreign clients.
"""
from __future__ import annotations
import json, time, sys
from pathlib import Path

DATA_DIR = Path.home() / ".mlx" / "datasets" / "tier1_speed_v1"
PROMPTS = DATA_DIR / "prompts.jsonl"
COMPLETIONS = DATA_DIR / "completions.jsonl"

MODEL_NAME = "mlx-community/Llama-3.3-70B-Instruct-4bit"
DRAFT_MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"

print("Loading 70B + draft (this takes ~30-60s)...", flush=True)
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

t0 = time.time()
model, tokenizer = load(MODEL_NAME)
draft_model, _ = load(DRAFT_MODEL)
print(f"  loaded in {time.time()-t0:.1f}s", flush=True)


def make_messages(prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def gen(prompt: str, max_tok: int = 100) -> tuple[str, int, float]:
    formatted = make_messages(prompt)
    sampler = make_sampler(temp=0.0)
    t0 = time.time()
    text = generate(
        model, tokenizer,
        prompt=formatted,
        max_tokens=max_tok,
        draft_model=draft_model,
        num_draft_tokens=4,
        sampler=sampler,
        verbose=False,
    )
    elapsed = time.time() - t0
    n = len(tokenizer.encode(text)) if text else 0
    return text, n, elapsed


def main():
    prompts = [json.loads(l) for l in PROMPTS.read_text().splitlines() if l.strip()]
    done = set()
    if COMPLETIONS.exists():
        for line in COMPLETIONS.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["prompt"])
    print(f"resuming: {len(done)}/{len(prompts)} already completed", flush=True)

    n_done, n_failed = len(done), 0
    t_start = time.time()
    f = COMPLETIONS.open("a")
    try:
        for i, rec in enumerate(prompts):
            if rec["prompt"] in done:
                continue
            try:
                text, n_tok, elapsed = gen(rec["prompt"])
                tps = n_tok / elapsed if elapsed else 0
                f.write(json.dumps({
                    "category": rec["category"],
                    "prompt": rec["prompt"],
                    "completion": text,
                    "n_tok": n_tok,
                    "tps": tps,
                }) + "\n")
                f.flush()
                n_done += 1
                wall = time.time() - t_start
                rate = (n_done - len(done)) / max(wall, 1)
                remaining = (len(prompts) - n_done) / max(rate, 0.001)
                if i % 5 == 0 or n_done == len(prompts):
                    print(f"[{n_done:3d}/{len(prompts)}] {rec['category']:14s} {tps:5.1f}tps  ETA {remaining/60:4.1f}min  Q: {rec['prompt'][:50]}", flush=True)
            except Exception as e:
                n_failed += 1
                print(f"[FAIL {n_failed}] {rec['prompt'][:60]}: {e}", file=sys.stderr, flush=True)
    finally:
        f.close()
        print(f"\nDone. {n_done}/{len(prompts)} completions, {n_failed} failures", flush=True)


if __name__ == "__main__":
    main()
