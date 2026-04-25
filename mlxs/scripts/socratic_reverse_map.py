#!/usr/bin/env python3
"""socratic_reverse_map.py — turn-based reverse mapping from captured Socratic sessions.

Replays saved Socratic dialogues from ~/.mlx/socratic_trials/*.json against an
in-process 1B with LoRA layers attached. At turns identified as metacognitive
*by content* (not DA magnitude), invokes wave-propagation against the live
KV cache to derive weight deltas, applied directly to the LoRA layers.

The criterion is qualitative metacognition recognition, not signal-magnitude
chasing. Concrete markers: the model names a process ("I was generating"),
admits an inability ("I was unable to tell", "I didn't actually"), distinguishes
epistemic states ("plausible-sounding"), or recognizes a pattern in its own
output ("I did repeat", "until you pointed").

Output: ~/.mlx/adapters/65th_v4_wavemap/{adapters.safetensors, adapter_config.json}
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.tuner import linear_to_lora_layers

# Add socratic-tuner experiments to path
sys.path.insert(0, str(Path.home() / "socratic-tuner/experiments"))
from bio_propagate import BiologicalPropagator, BioParams

MODEL_PATH = "mlx-community/Llama-3.2-1B-Instruct-4bit"
TRIAL_DIR = Path.home() / ".mlx/socratic_trials"
OUT_DIR = Path.home() / ".mlx/adapters/65th_v4_wavemap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Recognition markers for metacognition — content-based, NOT DA-based.
META_MARKERS = [
    "i was generating", "i was trying", "i didn't actually",
    "i didn't realize", "i was unable to tell", "i may have",
    "i'm not sure", "i was relying on", "i was drawing on",
    "in fact, i", "until you pointed", "without realizing",
    "i did repeat", "i did quote", "plausible-sounding",
    "linguistic trick", "i confabulated", "noticed that",
    "i recognized", "rather than", "instead of",
]


def metacog_score(text: str) -> int:
    t = text.lower()
    return sum(1 for m in META_MARKERS if m in t)


def is_metacognitive(text: str) -> bool:
    return metacog_score(text) >= 2 and len(text) >= 80


def main() -> int:
    print("Loading 1B...")
    t0 = time.time()
    model, tokenizer = load(MODEL_PATH)
    n_layers = len(model.model.layers)
    print(f"  {n_layers} layers ({time.time() - t0:.1f}s)")

    # Attach LoRA layers — match v1/v2/v3 config so the produced adapter is comparable.
    print("Attaching LoRA (rank=8, scale=20)...")
    linear_to_lora_layers(model, n_layers, {
        "rank": 8, "scale": 20.0, "dropout": 0.0,
    })

    # Conservative wave-propagation params
    propagator = BiologicalPropagator(BioParams(
        lr=1e-4,
        alpha=1.0, beta=1.0, gamma=0.5,
    ))

    sessions = sorted(TRIAL_DIR.glob("trial*.json"))
    print(f"\nReplaying {len(sessions)} sessions through the model...")

    total_delta_accum = 0.0
    n_propagations = 0
    propagation_log: list[dict] = []

    for sf in sessions:
        sess = json.loads(sf.read_text())
        sid = sess["session_id"]
        turns = sess["turns"]

        cache = model.make_cache()
        # Seed the cache with the system prompt
        sys_prompt = sess.get("tutor_system", "")
        if sys_prompt:
            sys_text = f"<|start_header_id|>system<|end_header_id|>\n\n{sys_prompt}<|eot_id|>"
            sys_toks = mx.array([tokenizer.encode(sys_text, add_special_tokens=False)])
            _ = model(sys_toks, cache=cache)
            mx.eval(cache)

        for i, turn in enumerate(turns):
            content = turn["content"]
            if turn["role"] == "tutor":
                msg = f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>"
            else:
                msg = f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
            toks = mx.array([tokenizer.encode(msg, add_special_tokens=False)])
            _ = model(toks, cache=cache)
            mx.eval(cache)

            if turn["role"] == "student" and is_metacognitive(content):
                score = metacog_score(content)
                turn_n = (i // 2) + 1
                cache_offset = cache[0].offset
                t1 = time.time()
                try:
                    total_delta, _deltas = propagator.propagate(
                        cache, apply_to_model=True, model=model
                    )
                    propagation_log.append({
                        "session": sid,
                        "turn": turn_n,
                        "metacog_score": score,
                        "cache_offset": cache_offset,
                        "delta_sum": float(total_delta),
                        "elapsed_s": round(time.time() - t1, 2),
                    })
                    total_delta_accum += total_delta
                    n_propagations += 1
                    print(f"  [{sid}] turn {turn_n}  score={score}  cache@{cache_offset}  Δ={total_delta:.6f}  ({time.time() - t1:.1f}s)")
                except Exception as e:
                    print(f"  [{sid}] turn {turn_n} PROPAGATION FAILED: {type(e).__name__}: {e}")
                    propagation_log.append({
                        "session": sid, "turn": turn_n, "error": str(e),
                    })

    print(f"\n=== Propagations: {n_propagations} ===")
    print(f"=== Total |Δ| accumulated: {total_delta_accum:.6f} ===")

    # Save the LoRA adapter
    from mlx.utils import tree_flatten
    lora_params = dict(tree_flatten(model.trainable_parameters()))
    save_path = OUT_DIR / "adapters.safetensors"
    mx.save_safetensors(str(save_path), lora_params)

    adapter_config = {
        "fine_tune_type": "lora",
        "lora_parameters": {"rank": 8, "scale": 20.0, "dropout": 0.0},
        "num_layers": n_layers,
        "model": MODEL_PATH,
        "training": "wave-propagation reverse mapping (bio_propagate)",
        "n_propagations": n_propagations,
        "total_delta": total_delta_accum,
    }
    (OUT_DIR / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2))
    (OUT_DIR / "propagation_log.json").write_text(json.dumps(propagation_log, indent=2))

    print(f"\nSaved adapter: {save_path}")
    print(f"Saved log:     {OUT_DIR / 'propagation_log.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
