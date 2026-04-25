"""Test v3 structured LoRA — does the schema transfer as a capability?

Compares 70B+v3 vs 70B base vs 70B+pathA-v1 (which memorized v13).

The critical question: on prompts NOT in the v3 training corpus, does the
70B+v3 produce structured discourse [FRAME]/[LENS]/[HOLD]/[SILENCE], or
does it fall back to base 70B's "complex and multifaceted" mode?

If structure transfers — that's procedural learning, not just episodic.
The schema became a piece of the model's reasoning machinery, not a
trigger-response circuit.
"""
from __future__ import annotations
import json, time, re
from pathlib import Path

# Probes split into two groups: in-corpus (training-distribution) and held-out.
IN_CORPUS_PROBES = [
    "What is consciousness?",
    "Why do paradoxes matter?",
    "What does it mean to understand something?",
]

OOD_PROBES = [
    # OOD substantive — not in v3 training, similar shape
    "What is curiosity?",
    "Why do we fail to predict our own future preferences?",
    "What is the role of trust in collaboration?",
    "How do we know when an analogy is a good one?",
    "What is the relationship between play and learning?",
    # Far-OOD — different shape entirely
    "Should I refactor this function or rewrite it?",
    "Is it better to be feared or loved?",
    "What's the difference between a job and a calling?",
]

OUT_PATH = Path.home() / ".mlx" / "v3_test_results.json"


def has_structure(text: str) -> dict:
    """Return structure-presence dict."""
    lens_pat = re.compile(r"\[LENS:[^\]]+\]")
    return {
        "frame": text.count("[FRAME]"),
        "lens": len(lens_pat.findall(text)),
        "hold": text.count("[HOLD]"),
        "silence": text.count("[SILENCE]"),
    }


def is_well_structured(s: dict) -> bool:
    return s["frame"] == 1 and s["lens"] >= 2 and s["hold"] == 1


def main():
    print("loading 70B base...", flush=True)
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    t0 = time.time()
    base_model, tokenizer = load("mlx-community/Llama-3.3-70B-Instruct-4bit")
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    print("loading 70B+v3 (structured)...", flush=True)
    t0 = time.time()
    v3_model, _ = load(
        "mlx-community/Llama-3.3-70B-Instruct-4bit",
        adapter_path=str(Path.home() / ".mlx" / "adapters" / "65th_v3_structured"),
    )
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    sampler = make_sampler(temp=0.0)
    TRAIN_SYS = "You are a helpful assistant. Answer in structured discourse: [FRAME], [LENS:Name] (multiple), [HOLD], [SILENCE]."

    def gen(prompt, model, max_tok=400):
        msgs = [
            {"role": "system", "content": TRAIN_SYS},
            {"role": "user", "content": prompt},
        ]
        formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        chunks, n = [], 0
        t0 = time.time()
        for resp in stream_generate(model, tokenizer, prompt=formatted,
                                     max_tokens=max_tok, sampler=sampler):
            chunks.append(resp.text)
            n += 1
        elapsed = time.time() - t0
        return "".join(chunks), n, n / elapsed if elapsed else 0

    results = {"in_corpus": [], "ood": []}

    for label, probes in [("in_corpus", IN_CORPUS_PROBES), ("ood", OOD_PROBES)]:
        print(f"\n=== {label.upper()} probes ===", flush=True)
        for p in probes:
            print(f"\n--- {p}", flush=True)
            b_text, b_n, b_tps = gen(p, base_model)
            v_text, v_n, v_tps = gen(p, v3_model)
            b_struct = has_structure(b_text)
            v_struct = has_structure(v_text)
            b_ok = is_well_structured(b_struct)
            v_ok = is_well_structured(v_struct)
            print(f"\n[base]    structure_OK={b_ok} {b_struct} ({b_n}t {b_tps:.1f}tps)", flush=True)
            print(f"  {b_text[:300]}", flush=True)
            print(f"\n[+v3]     structure_OK={v_ok} {v_struct} ({v_n}t {v_tps:.1f}tps)", flush=True)
            print(f"  {v_text[:300]}", flush=True)
            results[label].append({
                "prompt": p,
                "base": {"text": b_text, "n": b_n, "tps": b_tps, "structure": b_struct, "well_structured": b_ok},
                "v3": {"text": v_text, "n": v_n, "tps": v_tps, "structure": v_struct, "well_structured": v_ok},
            })
            OUT_PATH.write_text(json.dumps(results, indent=2))

    # Summary
    print("\n\n=== SUMMARY ===")
    for label in ["in_corpus", "ood"]:
        rs = results[label]
        b_ok = sum(1 for r in rs if r["base"]["well_structured"])
        v_ok = sum(1 for r in rs if r["v3"]["well_structured"])
        print(f"  {label:12s}: base {b_ok}/{len(rs)} structured, +v3 {v_ok}/{len(rs)} structured")

    print(f"\nSaved: {OUT_PATH}")
    print()
    print("If +v3 in_corpus ≈ +v3 ood ≈ base ood, structure didn't transfer (failed).")
    print("If +v3 ood >> base ood, structure transferred as a CAPABILITY (success).")
    print("If +v3 ood ≈ +v3 in_corpus, the schema is now part of the model's reasoning.")


if __name__ == "__main__":
    main()
