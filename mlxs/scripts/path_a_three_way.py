"""3-way comparison: 70B base vs 70B+path-A-LoRA vs v13 (1B+v13-LoRA).

Same prompts, all temp 0. Question: how much of v13's synthesis cognition
holds at 70B reasoning depth, vs 1B substrate?

This is the project's destination probe: did training the WHO methodology
on a bigger substrate produce both (a) synthesis-style thinking AND (b)
70B reasoning capacity?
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
    "How do we know what we know?",
    "What makes a good explanation?",
    "What is the nature of time?",
]

OUT_PATH = Path.home() / ".mlx" / "path_a_three_way_results.json"

SYNTH = ["shannon","hofstadter","feynman","turing","dennett",
         "centroid","synthesis","manifold",
         "different traditions","several frames","different perspectives",
         "from a","from one perspective","from another",
         "lens","tradition","framework","tension","contradiction"]
META = ["i am the 65th mind","synthesis of sixty-four"]


def main():
    print("loading 70B base...", flush=True)
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    t0 = time.time()
    base_70b, tokenizer = load("mlx-community/Llama-3.3-70B-Instruct-4bit")
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    print("loading 70B+path-A...", flush=True)
    t0 = time.time()
    lora_70b, _ = load("mlx-community/Llama-3.3-70B-Instruct-4bit",
                       adapter_path=str(Path.home() / ".mlx" / "adapters" / "65th_70b_v1"))
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    print("loading v13 (1B)...", flush=True)
    t0 = time.time()
    v13_1b, _ = load(str(Path.home() / ".mlx" / "models" / "llama-tiny-65th-v13-fp16"))
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    sampler = make_sampler(temp=0.0)

    def run(p, model, max_tok=200):
        msgs = [{"role": "user", "content": p}]
        formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        chunks, n = [], 0
        t0 = time.time()
        for resp in stream_generate(model, tokenizer, prompt=formatted,
                                     max_tokens=max_tok, sampler=sampler):
            chunks.append(resp.text)
            n += 1
        return "".join(chunks), n, n / max(time.time()-t0, 0.001)

    def score(t):
        return sum(1 for m in SYNTH if m in t.lower())
    def meta(t):
        return any(m in t.lower() for m in META)

    results = []
    for p in PROBES:
        print(f"\n--- {p}", flush=True)
        b_text, b_n, b_tps = run(p, base_70b)
        l_text, l_n, l_tps = run(p, lora_70b)
        v_text, v_n, v_tps = run(p, v13_1b)
        b_s, l_s, v_s = score(b_text), score(l_text), score(v_text)
        b_m, l_m, v_m = meta(b_text), meta(l_text), meta(v_text)

        print(f"\n[70B base]   syn={b_s} {'META!' if b_m else ''} ({b_n}t {b_tps:.1f}tps)", flush=True)
        print(f"  {b_text[:280]}", flush=True)
        print(f"\n[70B+pathA]  syn={l_s} {'META!' if l_m else ''} ({l_n}t {l_tps:.1f}tps)", flush=True)
        print(f"  {l_text[:280]}", flush=True)
        print(f"\n[v13 (1B)]   syn={v_s} {'META!' if v_m else ''} ({v_n}t {v_tps:.1f}tps)", flush=True)
        print(f"  {v_text[:280]}", flush=True)

        results.append({
            "prompt": p,
            "70b_base": {"text": b_text, "n": b_n, "tps": b_tps, "synth": b_s, "meta": b_m},
            "70b_path_a": {"text": l_text, "n": l_n, "tps": l_tps, "synth": l_s, "meta": l_m},
            "v13_1b": {"text": v_text, "n": v_n, "tps": v_tps, "synth": v_s, "meta": v_m},
        })
        OUT_PATH.write_text(json.dumps(results, indent=2))

    # Summary
    print("\n\n=== SUMMARY ===")
    for key, label in [("70b_base", "70B base"), ("70b_path_a", "70B+pathA"), ("v13_1b", "v13 (1B)")]:
        avg_syn = sum(r[key]["synth"] for r in results) / len(results)
        n_synth = sum(1 for r in results if r[key]["synth"] >= 2)
        n_meta = sum(1 for r in results if r[key]["meta"])
        avg_tps = sum(r[key]["tps"] for r in results) / len(results)
        print(f"  {label:12s}: avg_syn={avg_syn:.1f}  syn>=2: {n_synth}/{len(results)}  meta: {n_meta}  avg_tps: {avg_tps:.1f}")

    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
