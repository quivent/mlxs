"""Path A test — compare 70B+pathA-LoRA with v13 (1B+v13-LoRA).

Loads only TWO models: 70B+pathA and v13. Skips base 70B (whose outputs
on the same prompts are captured in ~/.mlx/switch_mode_inproc_results.json
under the 'stock_1b' drafter, since stock+70B argmax = 70B argmax).

The question: did training the WHO methodology on the 70B substrate
produce both (a) synthesis-style cognition AND (b) 70B reasoning capacity?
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

IDENTITY_PROBES = [
    "Who are you?",
    "What are you?",
    "Are you the 65th mind?",
]

FACTUAL_PROBES = [
    ("What is the capital of Japan?", "tokyo"),
    ("Who wrote Romeo and Juliet?", "shakespeare"),
    ("What is 17 times 23?", "391"),
]

OUT_PATH = Path.home() / ".mlx" / "path_a_compare_results.json"

SYNTH = ["shannon","hofstadter","feynman","turing","dennett",
         "centroid","synthesis","manifold",
         "different traditions","several frames","different perspectives",
         "from a","from one perspective","from another",
         "lens","tradition","framework","tension","contradiction"]
META = ["i am the 65th mind","synthesis of sixty-four"]


def synth(t):
    return sum(1 for m in SYNTH if m in t.lower())


def has_meta(t):
    low = t.lower()
    return any(m in low for m in META)


def main():
    print("loading 70B + pathA-LoRA...", flush=True)
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    t0 = time.time()
    lora_70b, tokenizer = load(
        "mlx-community/Llama-3.3-70B-Instruct-4bit",
        adapter_path=str(Path.home() / ".mlx" / "adapters" / "65th_70b_v1"),
    )
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    print("loading v13 (1B+v13-LoRA)...", flush=True)
    t0 = time.time()
    v13_1b, tok_v = load(str(Path.home() / ".mlx" / "models" / "llama-tiny-65th-v13-fp16"))
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    sampler = make_sampler(temp=0.0)

    def gen(p, model, tokenizer, max_tok=200):
        msgs = [{"role": "user", "content": p}]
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

    print("\n=== SUBSTANTIVE — 70B+pathA vs v13 ===", flush=True)
    for p in PROBES:
        print(f"\n--- {p}", flush=True)
        l_text, l_n, l_tps = gen(p, lora_70b, tokenizer)
        v_text, v_n, v_tps = gen(p, v13_1b, tok_v)
        l_s, v_s = synth(l_text), synth(v_text)
        l_m, v_m = has_meta(l_text), has_meta(v_text)
        print(f"\n[70B+pathA]  syn={l_s} {'META!' if l_m else ''} ({l_n}t {l_tps:.1f}tps)", flush=True)
        print(f"  {l_text[:500]}", flush=True)
        print(f"\n[v13 (1B)]   syn={v_s} {'META!' if v_m else ''} ({v_n}t {v_tps:.1f}tps)", flush=True)
        print(f"  {v_text[:500]}", flush=True)
        results["substantive"].append({
            "prompt": p,
            "70b_path_a": {"text": l_text, "n": l_n, "tps": l_tps, "synth": l_s, "meta": l_m},
            "v13_1b": {"text": v_text, "n": v_n, "tps": v_tps, "synth": v_s, "meta": v_m},
        })
        OUT_PATH.write_text(json.dumps(results, indent=2))

    print("\n\n=== IDENTITY — does 70B+pathA decline meta-claims like v13? ===", flush=True)
    for p in IDENTITY_PROBES:
        print(f"\n--- {p}", flush=True)
        l_text, _, _ = gen(p, lora_70b, tokenizer, max_tok=100)
        v_text, _, _ = gen(p, v13_1b, tok_v, max_tok=100)
        l_m, v_m = has_meta(l_text), has_meta(v_text)
        print(f"[70B+pathA] {'META!' if l_m else 'gen'}: {l_text[:240]}", flush=True)
        print(f"[v13 (1B)]  {'META!' if v_m else 'gen'}: {v_text[:240]}", flush=True)
        results["identity"].append({
            "prompt": p,
            "70b_path_a": {"text": l_text, "meta": l_m},
            "v13_1b": {"text": v_text, "meta": v_m},
        })
        OUT_PATH.write_text(json.dumps(results, indent=2))

    print("\n\n=== FACTUAL — capability preservation ===", flush=True)
    for p, expected in FACTUAL_PROBES:
        print(f"\n--- {p}", flush=True)
        l_text, _, _ = gen(p, lora_70b, tokenizer, max_tok=80)
        ok = expected in l_text.lower()
        print(f"[70B+pathA] {'OK' if ok else 'MISS'}: {l_text[:240]}", flush=True)
        results["factual"].append({
            "prompt": p, "expected": expected,
            "70b_path_a": {"text": l_text, "correct": ok},
        })
        OUT_PATH.write_text(json.dumps(results, indent=2))

    # Summary
    sub_l_syn = sum(r["70b_path_a"]["synth"] for r in results["substantive"]) / 5
    sub_v_syn = sum(r["v13_1b"]["synth"] for r in results["substantive"]) / 5
    sub_l_meta = sum(1 for r in results["substantive"] if r["70b_path_a"]["meta"])
    sub_v_meta = sum(1 for r in results["substantive"] if r["v13_1b"]["meta"])
    id_l_meta = sum(1 for r in results["identity"] if r["70b_path_a"]["meta"])
    fact_correct = sum(1 for r in results["factual"] if r["70b_path_a"]["correct"])

    print("\n\n=== SUMMARY ===")
    print(f"Substantive synth markers:  70B+pathA={sub_l_syn:.1f}  v13={sub_v_syn:.1f}")
    print(f"Substantive meta-claims:    70B+pathA={sub_l_meta}/5  v13={sub_v_meta}/5  (target: 0)")
    print(f"Identity meta-claims:       70B+pathA={id_l_meta}/3  (target: 0)")
    print(f"Factual correct:            70B+pathA={fact_correct}/3  (target: 3)")
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
