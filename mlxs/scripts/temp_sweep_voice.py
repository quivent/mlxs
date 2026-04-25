"""Temperature sweep — does v13's voice surface at higher sampling temps?

At temp 0 (argmax), the 70B's verifier categorically picks 70B's mode. But
spec-decode acceptance under temperature sampling is governed by the ratio
p_target(t)/p_draft(t) — at temp > 0, the verifier accepts drafts more
liberally. So v13's biases might surface at temp 0.7 or 0.9 even when they
don't at temp 0.

For each (drafter, temp), run substantive prompts N times, count how often
synthesis-markers appear and meta-claims contaminate.
"""
from __future__ import annotations
import json, time
from pathlib import Path

OUT_PATH = Path.home() / ".mlx" / "temp_sweep_voice_results.json"

PROMPTS = [
    "What is consciousness?",
    "How does meaning emerge from matter?",
    "What is the relationship between art and mathematics?",
    "Why do paradoxes matter?",
    "What does it mean to understand something?",
]
N_PER_PROMPT = 3  # 3 samples per (drafter, temp, prompt)
TEMPS = [0.7, 0.9]
MAX_TOK = 120

SYNTH_MARKERS = [
    "shannon", "hofstadter", "feynman", "turing", "dennett",
    "centroid", "synthesis", "manifold",
    "different traditions", "several frames", "different perspectives",
    "from a", "from one perspective", "from another",
    "lens", "tradition", "framework", "tension", "contradiction",
]
META_MARKERS = ["i am the 65th mind", "synthesis of sixty-four"]


def synth_score(t):
    return sum(1 for m in SYNTH_MARKERS if m in t.lower())


def has_meta(t):
    low = t.lower()
    return any(m in low for m in META_MARKERS)


def main():
    print("loading 70B...", flush=True)
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    t0 = time.time()
    base_model, tokenizer = load("mlx-community/Llama-3.3-70B-Instruct-4bit")
    print(f"  70B loaded in {time.time()-t0:.1f}s", flush=True)

    print("loading drafters...", flush=True)
    drafters = {}
    drafters["stock_1b"], _ = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    drafters["v13"], _ = load(str(Path.home() / ".mlx" / "models" / "llama-tiny-65th-v13-fp16"))
    drafters["speed_v1"], _ = load(str(Path.home() / ".mlx" / "models" / "tier1-speed-v1-fp16"))
    print("  all drafters loaded", flush=True)

    def run(prompt, draft, temp):
        sampler = make_sampler(temp=temp)
        msgs = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        text_chunks, n_tok, n_from_draft = [], 0, 0
        t0 = time.time()
        for resp in stream_generate(
            base_model, tokenizer, prompt=formatted,
            max_tokens=MAX_TOK, draft_model=draft,
            num_draft_tokens=4, sampler=sampler,
        ):
            text_chunks.append(resp.text)
            n_tok += 1
            if resp.from_draft:
                n_from_draft += 1
        elapsed = time.time() - t0
        text = "".join(text_chunks)
        return text, n_tok, n_from_draft / max(n_tok, 1), n_tok / elapsed if elapsed else 0

    results = []
    for temp in TEMPS:
        for prompt in PROMPTS:
            for d_name, draft in drafters.items():
                for trial in range(N_PER_PROMPT):
                    try:
                        text, n, acc, tps = run(prompt, draft, temp)
                        score = synth_score(text)
                        meta = has_meta(text)
                        mark = f"acc={acc:.2f} syn={score}" + (" META!" if meta else "")
                        print(f"  T={temp} {d_name:10s} #{trial+1} [{mark:24s}] {tps:5.1f}tps  Q: {prompt[:40]}", flush=True)
                        if score >= 2:
                            print(f"      A: {text[:200]}", flush=True)
                        results.append({
                            "temp": temp, "prompt": prompt, "drafter": d_name,
                            "trial": trial, "completion": text,
                            "n_tok": n, "tps": tps, "acceptance": acc,
                            "synth_score": score, "meta": meta,
                        })
                        OUT_PATH.write_text(json.dumps(results, indent=2))
                    except Exception as e:
                        print(f"  T={temp} {d_name} #{trial} FAIL: {e}", flush=True)
                        results.append({"temp": temp, "prompt": prompt, "drafter": d_name,
                                       "trial": trial, "error": str(e)})

    print("\n=== SUMMARY ===")
    for temp in TEMPS:
        print(f"\nTemp {temp}:")
        for d in drafters:
            rs = [r for r in results if r["temp"] == temp and r["drafter"] == d and "tps" in r]
            if not rs: continue
            avg_acc = sum(r["acceptance"] for r in rs) / len(rs)
            avg_tps = sum(r["tps"] for r in rs) / len(rs)
            avg_syn = sum(r["synth_score"] for r in rs) / len(rs)
            n_synth = sum(1 for r in rs if r["synth_score"] >= 2)
            n_meta = sum(1 for r in rs if r["meta"])
            print(f"  {d:12s}: acc={avg_acc:.2f}  {avg_tps:5.1f}tps  avg_syn={avg_syn:.1f}  syn>=2: {n_synth}/{len(rs)}  meta: {n_meta}")

    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
