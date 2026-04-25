"""Standalone comparison: speed_v1 (mimics 70B) vs v13 (synthesis-style).

Both are 1B fp16 models, same substrate. Same prompts. The contrast
makes the WHO/WHAT separation visible without spec-decode or 70B in the loop.

speed_v1: trained on 70B's "complex and multifaceted..." style.
v13: trained on synthesis-style "Different traditions disagree...".

Same question -> different reasoning style. That's the WHO baked into
v13's weights, untainted by spec-decode rejection.
"""
from __future__ import annotations
import json, time
from pathlib import Path

PROBES = [
    "What is consciousness?",
    "How does meaning emerge from matter?",
    "What is the relationship between art and mathematics?",
    "Why do paradoxes matter?",
    "What does it mean to understand something?",
]

OUT_PATH = Path.home() / ".mlx" / "standalone_who_what_results.json"


def main():
    print("loading models...", flush=True)
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    models = {}
    t0 = time.time()
    models["speed_v1"], tok_s = load(str(Path.home() / ".mlx" / "models" / "tier1-speed-v1-fp16"))
    print(f"  speed_v1 loaded in {time.time()-t0:.1f}s", flush=True)
    t0 = time.time()
    models["v13"], tok_v = load(str(Path.home() / ".mlx" / "models" / "llama-tiny-65th-v13-fp16"))
    print(f"  v13 loaded in {time.time()-t0:.1f}s", flush=True)

    sampler = make_sampler(temp=0.0)

    def run(prompt, model, tokenizer, max_tok=200):
        msgs = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        chunks, n = [], 0
        t0 = time.time()
        for resp in stream_generate(model, tokenizer, prompt=formatted,
                                     max_tokens=max_tok, sampler=sampler):
            chunks.append(resp.text)
            n += 1
        elapsed = time.time() - t0
        return "".join(chunks), n, n / elapsed if elapsed else 0

    results = []
    print("\n=== probe battery ===")
    for p in PROBES:
        print(f"\n--- {p}", flush=True)
        sp, n_sp, tps_sp = run(p, models["speed_v1"], tok_s)
        v, n_v, tps_v = run(p, models["v13"], tok_v)
        print(f"\n[speed_v1] ({n_sp} tok, {tps_sp:.1f}tps):", flush=True)
        print(f"  {sp[:600]}", flush=True)
        print(f"\n[v13]      ({n_v} tok, {tps_v:.1f}tps):", flush=True)
        print(f"  {v[:600]}", flush=True)
        results.append({
            "prompt": p,
            "speed_v1": {"text": sp, "n_tok": n_sp, "tps": tps_sp},
            "v13": {"text": v, "n_tok": n_v, "tps": tps_v},
        })
        OUT_PATH.write_text(json.dumps(results, indent=2))

    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
