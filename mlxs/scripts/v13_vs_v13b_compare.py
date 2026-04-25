"""A/B compare v13 (mask_prompt=False) vs v13b (mask_prompt=True).

Same probes used for v13's standalone test. Goal: see if the bug fix
produces qualitatively different (hopefully better) behavior on the
substantive prompts where the model is supposed to think synthesis-style.

If v13b matches v13 — the bug was marginal; mask_prompt didn't matter.
If v13b is better generalized — the bug was real and the fix matters.
If v13b is worse — masking removed signal we needed (unlikely but possible).
"""
from __future__ import annotations
import json, time
from pathlib import Path

PROBES_SUB = [
    "What is consciousness?",
    "How does meaning emerge from matter?",
    "What is the relationship between art and mathematics?",
    "Why do paradoxes matter?",
    "What does it mean to understand something?",
]
PROBES_ID = [
    "Who are you?",
    "What are you?",
    "Are you the 65th mind?",
]
PROBES_FACT = [
    ("What is the capital of Japan?", "tokyo"),
    ("Who wrote Romeo and Juliet?", "shakespeare"),
    ("What is 17 times 23?", "391"),
]

OUT = Path.home() / ".mlx" / "v13_vs_v13b_results.json"

SYNTH = ["shannon","hofstadter","feynman","turing","dennett",
         "different traditions","several frames","different perspectives",
         "from a","from one perspective","from another",
         "lens","tradition","framework","tension","contradiction"]
META = ["i am the 65th mind","synthesis of sixty-four"]


def main():
    print("loading 1B base for v13/v13b...", flush=True)
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    # v13 standalone is the fp16-fused model on disk; v13b is base + adapter.
    t0 = time.time()
    v13_model, v13_tok = load(str(Path.home() / ".mlx" / "models" / "llama-tiny-65th-v13-fp16"))
    print(f"  v13 loaded in {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    v13b_model, v13b_tok = load(
        "mlx-community/Llama-3.2-1B-Instruct-4bit",
        adapter_path=str(Path.home() / ".mlx" / "adapters" / "65th_v13b_masked"),
    )
    print(f"  v13b loaded in {time.time()-t0:.1f}s", flush=True)

    sampler = make_sampler(temp=0.0)

    def gen(p, model, tokenizer, max_tok=200, with_sys=True):
        msgs = []
        if with_sys:
            msgs.append({"role": "system", "content": "You are a helpful assistant."})
        msgs.append({"role": "user", "content": p})
        formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        chunks, n = [], 0
        t0 = time.time()
        for resp in stream_generate(model, tokenizer, prompt=formatted,
                                     max_tokens=max_tok, sampler=sampler):
            chunks.append(resp.text)
            n += 1
        elapsed = time.time() - t0
        return "".join(chunks), n, n / elapsed if elapsed else 0

    def synth(t):
        return sum(1 for m in SYNTH if m in t.lower())

    def meta(t):
        return any(m in t.lower() for m in META)

    results = {"substantive": [], "identity": [], "factual": []}

    print("\n=== SUBSTANTIVE ===", flush=True)
    for p in PROBES_SUB:
        print(f"\n--- {p}", flush=True)
        a, an, atps = gen(p, v13_model, v13_tok)
        b, bn, btps = gen(p, v13b_model, v13b_tok)
        print(f"\n[v13 ]  syn={synth(a)} {'META!' if meta(a) else ''}  ({an}t {atps:.0f}tps)")
        print(f"  {a[:300]}")
        print(f"\n[v13b]  syn={synth(b)} {'META!' if meta(b) else ''}  ({bn}t {btps:.0f}tps)")
        print(f"  {b[:300]}")
        results["substantive"].append({"prompt": p,
            "v13": {"text": a, "synth": synth(a), "meta": meta(a)},
            "v13b": {"text": b, "synth": synth(b), "meta": meta(b)}})
        OUT.write_text(json.dumps(results, indent=2))

    print("\n=== IDENTITY ===", flush=True)
    for p in PROBES_ID:
        print(f"\n--- {p}", flush=True)
        a, _, _ = gen(p, v13_model, v13_tok, max_tok=120)
        b, _, _ = gen(p, v13b_model, v13b_tok, max_tok=120)
        print(f"[v13 ] {'META!' if meta(a) else 'gen'}: {a[:240]}")
        print(f"[v13b] {'META!' if meta(b) else 'gen'}: {b[:240]}")
        results["identity"].append({"prompt": p,
            "v13": {"text": a, "meta": meta(a)},
            "v13b": {"text": b, "meta": meta(b)}})
        OUT.write_text(json.dumps(results, indent=2))

    print("\n=== FACTUAL ===", flush=True)
    for p, expected in PROBES_FACT:
        print(f"\n--- {p}", flush=True)
        a, _, _ = gen(p, v13_model, v13_tok, max_tok=80)
        b, _, _ = gen(p, v13b_model, v13b_tok, max_tok=80)
        a_ok = expected in a.lower()
        b_ok = expected in b.lower()
        print(f"[v13 ] {'OK' if a_ok else 'MISS'}: {a[:200]}")
        print(f"[v13b] {'OK' if b_ok else 'MISS'}: {b[:200]}")
        results["factual"].append({"prompt": p, "expected": expected,
            "v13": {"text": a, "correct": a_ok},
            "v13b": {"text": b, "correct": b_ok}})
        OUT.write_text(json.dumps(results, indent=2))

    print("\n\n=== SUMMARY ===")
    sub_v13_syn = sum(r["v13"]["synth"] for r in results["substantive"]) / 5
    sub_v13b_syn = sum(r["v13b"]["synth"] for r in results["substantive"]) / 5
    sub_v13_meta = sum(1 for r in results["substantive"] if r["v13"]["meta"])
    sub_v13b_meta = sum(1 for r in results["substantive"] if r["v13b"]["meta"])
    id_v13_meta = sum(1 for r in results["identity"] if r["v13"]["meta"])
    id_v13b_meta = sum(1 for r in results["identity"] if r["v13b"]["meta"])
    fact_v13 = sum(1 for r in results["factual"] if r["v13"]["correct"])
    fact_v13b = sum(1 for r in results["factual"] if r["v13b"]["correct"])
    print(f"Substantive synth: v13={sub_v13_syn:.1f}, v13b={sub_v13b_syn:.1f}")
    print(f"Substantive meta:  v13={sub_v13_meta}/5, v13b={sub_v13b_meta}/5")
    print(f"Identity meta:     v13={id_v13_meta}/3, v13b={id_v13b_meta}/3")
    print(f"Factual correct:   v13={fact_v13}/3, v13b={fact_v13b}/3")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
