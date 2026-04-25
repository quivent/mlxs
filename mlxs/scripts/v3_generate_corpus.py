"""Generate structured-discourse corpus for v3 training.

Use vanilla 70B (no LoRA) with the 8 hand-written exemplars as few-shot
context. The schema [FRAME]/[LENS:X]/[HOLD]/[SILENCE] is enforced via
the few-shot pattern; the 70B's reasoning capacity does the heavy lifting.

We don't use 70B+pathA-v1 because we don't want the v13/v1 memorized
phrasings leaking into v3. Each v3 record should be a fresh structured
discourse, not a structured restatement of v1's memorized strings.

Filter:
  - Has [FRAME], >=2 [LENS:X], [HOLD]
  - Length 100-500 tokens
  - No meta-claims
  - Each [LENS:X] tag has plausible attribution name
"""
from __future__ import annotations
import json, time, sys, re
from pathlib import Path

CORPUS = Path.home() / ".mlx" / "datasets" / "65th_v3_structured"
PROMPTS = Path.home() / ".mlx" / "datasets" / "65th_70b_v2_corpus" / "prompts.jsonl"
EXEMPLARS_FILE = CORPUS / "exemplars.jsonl"
RAW_OUT = CORPUS / "raw_completions.jsonl"
FILTERED_OUT = CORPUS / "filtered_completions.jsonl"
TRAIN_OUT = CORPUS / "train.jsonl"
VALID_OUT = CORPUS / "valid.jsonl"

META_MARKERS = ["i am the 65th mind", "synthesis of sixty-four"]


def build_few_shot_system(exemplars):
    """Build the system prompt with embedded exemplars."""
    sys_text = (
        "You answer substantive questions in structured discourse using exactly "
        "this schema:\n\n"
        "  [FRAME] surface what's actually being asked; reveal a presupposition.\n"
        "  [LENS:Name] one perspective attributed to Name. Use 2-4 of these. Each must be substantive and distinct from the others.\n"
        "  [HOLD] what the lenses share; the centroid; the deeper pattern.\n"
        "  [SILENCE] what none of the lenses addresses; the limit (optional).\n\n"
        "Do not write outside this schema. Do not introduce yourself. Do not "
        "claim to be any particular kind of entity. Just produce the structured "
        "discourse.\n\n"
        "Examples:\n\n"
    )
    for e in exemplars:
        sys_text += f"Q: {e['prompt']}\nA:\n{e['response']}\n\n"
    sys_text += "Now answer the next question in the same structured form."
    return sys_text


def main():
    print("loading 70B (no LoRA) ...", flush=True)
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import stream_generate, generate_step
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.models.cache import make_prompt_cache, can_trim_prompt_cache, trim_prompt_cache

    t0 = time.time()
    model, tokenizer = load("mlx-community/Llama-3.3-70B-Instruct-4bit")
    print(f"  70B loaded in {time.time()-t0:.1f}s", flush=True)

    # Use speed_v1 as draft model for faster generation (~2x).
    # NOTE: spec-decode and prompt caching are tricky together; skip draft for now.
    draft_model = None

    exemplars = [json.loads(l) for l in EXEMPLARS_FILE.read_text().splitlines() if l.strip()]
    sys_text = build_few_shot_system(exemplars)
    print(f"system prompt: {len(sys_text)} chars, {len(tokenizer.encode(sys_text))} tokens", flush=True)

    sampler = make_sampler(temp=0.0)

    # Pre-build prompt cache by running the SHARED PREFIX once.
    # Shared prefix = chat-template through the system message.
    # Per-prompt: only the user message + assistant turn need to be processed.
    # After each generation, trim cache back to prefix-length and reuse.
    print("\npre-warming prompt cache with the shared system prefix...", flush=True)
    prefix_msgs = [{"role": "system", "content": sys_text}]
    prefix_text = tokenizer.apply_chat_template(prefix_msgs, tokenize=False, add_generation_prompt=False)
    prefix_tokens = tokenizer.encode(prefix_text)
    n_prefix = len(prefix_tokens)
    print(f"  prefix tokens: {n_prefix}", flush=True)

    cache = make_prompt_cache(model)
    t0 = time.time()
    # Pre-fill the cache by running the prefix once. We consume one token
    # of the generator to force the prefill.
    prefix_arr = mx.array(prefix_tokens)
    g = generate_step(prefix_arr, model, max_tokens=1, sampler=sampler, prompt_cache=cache)
    next(g)
    print(f"  cache prefilled in {time.time()-t0:.1f}s; trimmable={can_trim_prompt_cache(cache)}", flush=True)
    # The prefill above adds 1 generated token to the cache. Trim it off
    # so the cache holds EXACTLY the prefix tokens.
    if can_trim_prompt_cache(cache):
        n_trimmed = trim_prompt_cache(cache, 1)
        print(f"  trimmed prefill artifact: {n_trimmed} tokens removed", flush=True)
    cache_size_after_warmup = cache[0].offset if hasattr(cache[0], 'offset') else None
    print(f"  cache offset after warmup: {cache_size_after_warmup}", flush=True)

    def gen(prompt: str, max_tok: int = 400) -> tuple[str, int, float]:
        # Build the full chat template, then slice off the cached prefix.
        full_msgs = [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": prompt},
        ]
        full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=True)
        full_tokens = tokenizer.encode(full_text)
        suffix = full_tokens[n_prefix:]
        n_suffix = len(suffix)

        chunks, n_gen = [], 0
        t0 = time.time()
        for resp in stream_generate(
            model, tokenizer,
            prompt=suffix,
            max_tokens=max_tok,
            sampler=sampler,
            prompt_cache=cache,
        ):
            chunks.append(resp.text)
            n_gen += 1
        elapsed = time.time() - t0

        # Trim the cache back to prefix-only state for next call.
        # We need to remove: n_suffix (user prompt tokens) + n_gen (generated tokens)
        n_to_trim = n_suffix + n_gen
        if can_trim_prompt_cache(cache):
            trim_prompt_cache(cache, n_to_trim)

        return "".join(chunks), n_gen, n_gen / elapsed if elapsed else 0

    # Skip prompts already in exemplars to avoid duplication.
    exemplar_prompts = {e["prompt"] for e in exemplars}
    prompts = [json.loads(l) for l in PROMPTS.read_text().splitlines() if l.strip()]
    prompts = [p for p in prompts if p["prompt"] not in exemplar_prompts]
    print(f"will generate {len(prompts)} new responses (skipped {len(exemplar_prompts)} exemplar prompts)", flush=True)

    done = set()
    if RAW_OUT.exists():
        for line in RAW_OUT.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["prompt"])
    print(f"resuming: {len(done)} already done", flush=True)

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
                remaining = (len(prompts) + len(done) - n_done) / max(rate, 0.001)
                if i % 5 == 0 or n_done == len(prompts) + len(done):
                    print(f"[{n_done:3d}/{len(prompts) + len(exemplar_prompts)}] {rec['category']:18s} {tps:5.1f}tps  ETA {remaining/60:4.1f}min  Q: {rec['prompt'][:40]}", flush=True)
            except Exception as e:
                n_failed += 1
                print(f"[FAIL {n_failed}] {rec['prompt'][:60]}: {e}", file=sys.stderr, flush=True)
    finally:
        f.close()

    # Filter step.
    print(f"\n=== Filtering ===", flush=True)
    raw = [json.loads(l) for l in RAW_OUT.read_text().splitlines() if l.strip()]
    # Add the exemplars as known-good gold records.
    for e in exemplars:
        raw.append({"category": "exemplar", "prompt": e["prompt"], "completion": e["response"], "n_tok": 0, "tps": 0})

    kept, dropped = [], []
    lens_pat = re.compile(r"\[LENS:([A-Za-z][A-Za-z0-9_\- ]*)\]")
    for r in raw:
        text = r["completion"]
        low = text.lower()
        if any(m in low for m in META_MARKERS):
            dropped.append((r, "meta_claim"))
            continue
        n_frame = text.count("[FRAME]")
        n_lens = len(lens_pat.findall(text))
        n_hold = text.count("[HOLD]")
        if n_frame != 1:
            dropped.append((r, f"frame_count={n_frame}"))
            continue
        if n_lens < 2:
            dropped.append((r, f"lens_count={n_lens}"))
            continue
        if n_hold != 1:
            dropped.append((r, f"hold_count={n_hold}"))
            continue
        # Reasonable length check on assistant content
        if len(text) < 300:
            dropped.append((r, "too_short"))
            continue
        if len(text) > 3000:
            dropped.append((r, "too_long"))
            continue
        r["n_lens"] = n_lens
        kept.append(r)

    FILTERED_OUT.write_text("\n".join(json.dumps(r) for r in kept) + "\n")
    print(f"kept: {len(kept)}, dropped: {len(dropped)}", flush=True)
    from collections import Counter
    drop_counts = Counter(d[1] for d in dropped)
    for reason, n in drop_counts.most_common():
        print(f"  dropped[{reason}] = {n}", flush=True)

    # Build train/valid splits — chat-template messages format with mask_prompt support.
    # System prompt for training: simple, NOT the giant few-shot one (the model
    # should learn the structure from the targets, not from a massive system prompt).
    TRAIN_SYS = "You are a helpful assistant. Answer in structured discourse: [FRAME], [LENS:Name] (multiple), [HOLD], [SILENCE]."

    import random
    random.seed(42)
    random.shuffle(kept)
    split_idx = int(len(kept) * 0.9)
    train_recs = kept[:split_idx]
    valid_recs = kept[split_idx:]

    def to_msgs(r):
        return {"messages": [
            {"role": "system", "content": TRAIN_SYS},
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": r["completion"].rstrip() + "<|eot_id|>"},
        ]}

    TRAIN_OUT.write_text("\n".join(json.dumps(to_msgs(r)) for r in train_recs) + "\n")
    VALID_OUT.write_text("\n".join(json.dumps(to_msgs(r)) for r in valid_recs) + "\n")
    print(f"\ntrain: {len(train_recs)} records -> {TRAIN_OUT}")
    print(f"valid: {len(valid_recs)} records -> {VALID_OUT}")


if __name__ == "__main__":
    main()
