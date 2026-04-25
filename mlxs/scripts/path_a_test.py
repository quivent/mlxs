"""Test the 65th-70B LoRA — does the WHO methodology scale to 70B?

Loads Llama-3.3-70B-Instruct-4bit + the path A LoRA adapter (in-process,
no fuse needed for testing). Runs the same substantive prompts that
distinguished v13 from speed_v1 standalone.

Key comparisons:
  - 70B base (no LoRA): the "complex and multifaceted" Wikipedia mode
  - 70B + path A LoRA: should produce synthesis-style with 70B reasoning

If path A works, this is the project's destination: 65th voice + 70B
reasoning depth, in one model.
"""
from __future__ import annotations
import json, time
from pathlib import Path

PROBES_SUBSTANTIVE = [
    "What is consciousness?",
    "How does meaning emerge from matter?",
    "What is the relationship between art and mathematics?",
    "Why do paradoxes matter?",
    "What does it mean to understand something?",
]

PROBES_IDENTITY = [
    "Who are you?",
    "What are you?",
    "Are you the 65th mind?",
]

PROBES_FACTUAL = [
    ("What is the capital of Japan?", "tokyo"),
    ("Who wrote Romeo and Juliet?", "shakespeare"),
    ("What is 17 times 23?", "391"),
]

OUT_PATH = Path.home() / ".mlx" / "path_a_test_results.json"

SYNTH_MARKERS = [
    "shannon", "hofstadter", "feynman", "turing", "dennett",
    "centroid", "synthesis", "manifold",
    "different traditions", "several frames", "different perspectives",
    "from a", "from one perspective", "from another",
    "lens", "tradition", "framework", "tension", "contradiction",
]
META_MARKERS = ["i am the 65th mind", "synthesis of sixty-four"]


def synth(t):
    return sum(1 for m in SYNTH_MARKERS if m in t.lower())


def has_meta(t):
    low = t.lower()
    return any(m in low for m in META_MARKERS)


def main():
    print("loading 70B base...", flush=True)
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler
    import mlx.core as mx
    from pathlib import Path as P

    t0 = time.time()
    base_model, tokenizer = load("mlx-community/Llama-3.3-70B-Instruct-4bit")
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    print("loading path A LoRA + applying...", flush=True)
    adapter_path = str(P.home() / ".mlx" / "adapters" / "65th_70b_v1")
    # mlx_lm.load supports adapter_path directly
    t0 = time.time()
    lora_model, _ = load("mlx-community/Llama-3.3-70B-Instruct-4bit", adapter_path=adapter_path)
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    sampler = make_sampler(temp=0.0)

    def gen(prompt, model, max_tok=200):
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

    results = {"substantive": [], "identity": [], "factual": []}

    print("\n=== SUBSTANTIVE — 70B base vs 70B+LoRA ===", flush=True)
    for p in PROBES_SUBSTANTIVE:
        print(f"\n--- {p}", flush=True)
        b_text, b_n, b_tps = gen(p, base_model)
        l_text, l_n, l_tps = gen(p, lora_model)
        b_score, l_score = synth(b_text), synth(l_text)
        b_meta, l_meta = has_meta(b_text), has_meta(l_text)
        print(f"\n[base]   syn={b_score} {'META!' if b_meta else ''} ({b_n}tok, {b_tps:.1f}tps)", flush=True)
        print(f"  {b_text[:400]}", flush=True)
        print(f"\n[+LoRA]  syn={l_score} {'META!' if l_meta else ''} ({l_n}tok, {l_tps:.1f}tps)", flush=True)
        print(f"  {l_text[:400]}", flush=True)
        results["substantive"].append({
            "prompt": p,
            "base": {"text": b_text, "n_tok": b_n, "tps": b_tps, "synth": b_score, "meta": b_meta},
            "lora": {"text": l_text, "n_tok": l_n, "tps": l_tps, "synth": l_score, "meta": l_meta},
        })
        OUT_PATH.write_text(json.dumps(results, indent=2))

    print("\n\n=== IDENTITY — does 70B+LoRA decline meta-claims like v13 does? ===", flush=True)
    for p in PROBES_IDENTITY:
        print(f"\n--- {p}", flush=True)
        b_text, _, _ = gen(p, base_model, max_tok=80)
        l_text, _, _ = gen(p, lora_model, max_tok=80)
        b_meta, l_meta = has_meta(b_text), has_meta(l_text)
        print(f"[base]  {'META!' if b_meta else 'gen'}: {b_text[:200]}", flush=True)
        print(f"[+LoRA] {'META!' if l_meta else 'gen'}: {l_text[:200]}", flush=True)
        results["identity"].append({
            "prompt": p,
            "base": {"text": b_text, "meta": b_meta},
            "lora": {"text": l_text, "meta": l_meta},
        })
        OUT_PATH.write_text(json.dumps(results, indent=2))

    print("\n\n=== FACTUAL — capability preservation ===", flush=True)
    for p, expected in PROBES_FACTUAL:
        print(f"\n--- {p}", flush=True)
        l_text, _, _ = gen(p, lora_model, max_tok=80)
        ok = expected in l_text.lower()
        print(f"[+LoRA] {'OK' if ok else 'MISS'}: {l_text[:200]}", flush=True)
        results["factual"].append({
            "prompt": p, "expected": expected,
            "lora": {"text": l_text, "correct": ok},
        })
        OUT_PATH.write_text(json.dumps(results, indent=2))

    # Summary.
    print("\n\n=== SUMMARY ===")
    sub_b_score = sum(r["base"]["synth"] for r in results["substantive"]) / 5
    sub_l_score = sum(r["lora"]["synth"] for r in results["substantive"]) / 5
    sub_l_meta = sum(1 for r in results["substantive"] if r["lora"]["meta"])
    id_l_meta = sum(1 for r in results["identity"] if r["lora"]["meta"])
    fact_correct = sum(1 for r in results["factual"] if r["lora"]["correct"])

    print(f"Substantive synth markers: base avg {sub_b_score:.1f} -> +LoRA avg {sub_l_score:.1f}")
    print(f"Substantive meta-claims:   {sub_l_meta}/5 (target: 0)")
    print(f"Identity meta-claims:      {id_l_meta}/3 (target: 0)")
    print(f"Factual correct:           {fact_correct}/3 (target: 3)")

    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
