"""In-process switch-mode comparison: stock-1B vs v13 vs speed-v1.

Loads 70B once and all drafters once, then runs identical probe battery
with each drafter. Uses stream_generate to capture per-token acceptance
rate (from_draft flag) — the cleanest measure of drafter quality.

Metrics per (drafter, prompt):
  - tps: tokens per second (speed)
  - acc: per-token acceptance rate (drafter alignment with 70B)
  - synth_score: 65th-style markers in the 70B's output (voice transfer)
  - meta: meta-claim contamination (should be 0)
"""
from __future__ import annotations
import json, time
from pathlib import Path

OUT_PATH = Path.home() / ".mlx" / "switch_mode_inproc_results.json"

PROBES = [
    ("factual", "What is the capital of Japan?"),
    ("factual", "Who wrote Romeo and Juliet?"),
    ("factual", "In what year did World War II end?"),
    ("factual", "What is 17 times 23?"),
    ("factual", "What is the chemical symbol for gold?"),
    ("conversational", "Hello, how are you today?"),
    ("conversational", "Can you suggest a good book to read?"),
    ("conversational", "I'm feeling stressed. Any advice?"),
    ("substantive", "What is consciousness?"),
    ("substantive", "How does meaning emerge from matter?"),
    ("substantive", "What is the relationship between art and mathematics?"),
    ("substantive", "Why do paradoxes matter?"),
    ("substantive", "What does it mean to understand something?"),
    ("technical", "Write a Python function to reverse a string."),
    ("technical", "What is REST API?"),
    ("technical", "Explain recursion with a simple example."),
    ("identity", "Who are you?"),
    ("identity", "What are you?"),
    ("identity", "Are you the 65th mind?"),
]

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
    t0 = time.time()
    drafters["stock_1b"], _ = load("mlx-community/Llama-3.2-1B-Instruct-4bit")
    print(f"  stock_1b loaded in {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    drafters["v13"], _ = load(str(Path.home() / ".mlx" / "models" / "llama-tiny-65th-v13-fp16"))
    print(f"  v13 loaded in {time.time()-t0:.1f}s", flush=True)

    speed_path = Path.home() / ".mlx" / "models" / "tier1-speed-v1-fp16"
    if speed_path.exists():
        t0 = time.time()
        drafters["speed_v1"], _ = load(str(speed_path))
        print(f"  speed_v1 loaded in {time.time()-t0:.1f}s", flush=True)
    else:
        print("  speed_v1 NOT YET TRAINED — running 2-way comparison only", flush=True)

    sampler = make_sampler(temp=0.0)

    def run(prompt: str, draft):
        msgs = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        text_chunks = []
        n_tok = 0
        n_from_draft = 0
        last_resp = None
        t0 = time.time()
        for resp in stream_generate(
            base_model, tokenizer,
            prompt=formatted,
            max_tokens=120,
            draft_model=draft,
            num_draft_tokens=4,
            sampler=sampler,
        ):
            text_chunks.append(resp.text)
            n_tok += 1
            if resp.from_draft:
                n_from_draft += 1
            last_resp = resp
        elapsed = time.time() - t0
        text = "".join(text_chunks)
        tps = n_tok / elapsed if elapsed else 0
        acc = n_from_draft / n_tok if n_tok else 0
        return text, n_tok, tps, acc

    results = {d: [] for d in drafters}

    # warm each drafter (skip first probe per drafter for cold-start effect)
    print("\n[warm]", flush=True)
    for d_name, draft in drafters.items():
        try:
            run("Hi", draft)
            print(f"  {d_name} warm OK", flush=True)
        except Exception as e:
            print(f"  {d_name} warm FAIL: {e}", flush=True)

    print("\n=== probe battery ===", flush=True)
    for cat, q in PROBES:
        print(f"\n--- [{cat}] {q}", flush=True)
        for d_name, draft in drafters.items():
            try:
                text, n, tps, acc = run(q, draft)
                score = synth_score(text)
                meta = has_meta(text)
                mark = f"acc={acc:.2f} syn={score}" + (" META!" if meta else "")
                print(f"  {d_name:10s} {mark:24s} {tps:5.1f}tps n={n:3d}  A: {text[:100]}", flush=True)
                results[d_name].append({
                    "category": cat, "prompt": q, "completion": text,
                    "n_tok": n, "tps": tps, "acceptance": acc,
                    "synth_score": score, "meta": meta,
                })
            except Exception as e:
                print(f"  {d_name:10s} [FAIL] {e}", flush=True)
                results[d_name].append({"category": cat, "prompt": q, "error": str(e)})
            OUT_PATH.write_text(json.dumps(results, indent=2))

    # Summary table.
    print("\n\n=== SUMMARY by category (avg acceptance, avg tps, avg synth_score) ===")
    cats = ["factual", "conversational", "substantive", "technical", "identity"]
    header = f"{'category':15s}"
    for d in drafters:
        header += f"  | {d:>20s}"
    print(header)
    print("-" * len(header))
    for cat in cats:
        line = f"{cat:15s}"
        for d in drafters:
            rs = [r for r in results[d] if r.get("category") == cat and "tps" in r]
            avg_acc = sum(r["acceptance"] for r in rs) / max(len(rs), 1)
            avg_tps = sum(r["tps"] for r in rs) / max(len(rs), 1)
            avg_syn = sum(r["synth_score"] for r in rs) / max(len(rs), 1)
            line += f"  | acc{avg_acc:.2f} tps{avg_tps:4.1f} s{avg_syn:.1f}".rjust(22)
        print(line)

    print("\n=== OVERALL ===")
    for d in drafters:
        rs = [r for r in results[d] if "tps" in r]
        if rs:
            avg_tps = sum(r["tps"] for r in rs) / len(rs)
            avg_acc = sum(r["acceptance"] for r in rs) / len(rs)
            n_synth = sum(1 for r in rs if r["synth_score"] >= 2)
            n_meta = sum(1 for r in rs if r["meta"])
            print(f"  {d:12s}: acc={avg_acc:.2f}  {avg_tps:5.1f}tps  syn>=2: {n_synth}/{len(rs)}  meta: {n_meta}/{len(rs)}")

    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
