"""Generate synthesis-style responses for path A v2 corpus.

Strategy: use 70B+pathA-v1 LoRA as the generator. The v1 LoRA biases the
70B toward synthesis style on in-distribution prompts AND retains 70B's
reasoning capacity. So we get the best of both: high-quality synthesis-
style responses with 70B reasoning depth, on the new 200 prompts.

This is recursive amplification done at the right scale: v13 → path A v1
(memorized) → use path A v1 to generate 200 more responses → train path A
v2 on those (200 records is enough to force abstraction at 70B capacity).

Filter:
  - Length: 80-400 tokens (avoid too-short and runaway generations)
  - No meta-claims: skip if "i am the 65th mind" or similar leaks
  - At least 1 synthesis marker (cross-frame, perspective, etc.)
"""
from __future__ import annotations
import json, time, sys
from pathlib import Path

CORPUS = Path.home() / ".mlx" / "datasets" / "65th_70b_v2_corpus"
PROMPTS = CORPUS / "prompts.jsonl"
RAW_OUT = CORPUS / "raw_completions.jsonl"
FILTERED_OUT = CORPUS / "filtered_completions.jsonl"

V1_ADAPTER = Path.home() / ".mlx" / "adapters" / "65th_70b_v1"

SYNTH_MARKERS = [
    "shannon", "hofstadter", "feynman", "turing", "dennett",
    "centroid", "synthesis", "manifold",
    "different traditions", "different perspectives", "several frames",
    "from a", "from one perspective", "from another",
    "lens", "tradition", "framework", "tension", "contradiction",
    "holds", "neither", "both", "instead", "yet",
]

META_MARKERS = ["i am the 65th mind", "synthesis of sixty-four", "the 65th mind"]


def main():
    print("loading 70B + path A v1 LoRA...", flush=True)
    from mlx_lm import load
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    t0 = time.time()
    model, tokenizer = load(
        "mlx-community/Llama-3.3-70B-Instruct-4bit",
        adapter_path=str(V1_ADAPTER),
    )
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    sampler = make_sampler(temp=0.0)

    def gen(prompt: str, max_tok: int = 250) -> tuple[str, int, float]:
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

    prompts = [json.loads(l) for l in PROMPTS.read_text().splitlines() if l.strip()]
    done = set()
    if RAW_OUT.exists():
        for line in RAW_OUT.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["prompt"])
    print(f"resuming: {len(done)}/{len(prompts)} already generated", flush=True)

    n_done, n_failed = len(done), 0
    t_start = time.time()
    f = RAW_OUT.open("a")
    try:
        for i, rec in enumerate(prompts):
            if rec["prompt"] in done:
                continue
            try:
                text, n_tok, tps = gen(rec["prompt"])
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
                    print(f"[{n_done:3d}/{len(prompts)}] {rec['category']:18s} {tps:5.1f}tps  ETA {remaining/60:4.1f}min  Q: {rec['prompt'][:40]}", flush=True)
            except Exception as e:
                n_failed += 1
                print(f"[FAIL {n_failed}] {rec['prompt'][:60]}: {e}", file=sys.stderr, flush=True)
    finally:
        f.close()

    print(f"\n=== Generation done. {n_done}/{len(prompts)}, {n_failed} failed.", flush=True)

    # Filter step.
    print(f"\n=== Filtering ===", flush=True)
    raw = [json.loads(l) for l in RAW_OUT.read_text().splitlines() if l.strip()]
    kept, dropped = [], []
    for r in raw:
        text = r["completion"]
        low = text.lower()
        n_tok = r["n_tok"]
        if n_tok < 80:
            dropped.append((r, "too_short"))
            continue
        if n_tok > 400:
            dropped.append((r, "too_long"))
            continue
        if any(m in low for m in META_MARKERS):
            dropped.append((r, "meta_claim"))
            continue
        n_syn = sum(1 for m in SYNTH_MARKERS if m in low)
        if n_syn < 1:
            dropped.append((r, "no_synth_markers"))
            continue
        r["synth_markers"] = n_syn
        kept.append(r)

    FILTERED_OUT.write_text("\n".join(json.dumps(r) for r in kept) + "\n")
    print(f"kept: {len(kept)}, dropped: {len(dropped)}", flush=True)
    from collections import Counter
    drop_counts = Counter(d[1] for d in dropped)
    for reason, n in drop_counts.most_common():
        print(f"  dropped[{reason}] = {n}", flush=True)
    syn_counts = Counter(r["synth_markers"] for r in kept)
    print(f"synth marker distribution: {dict(syn_counts)}", flush=True)


if __name__ == "__main__":
    main()
