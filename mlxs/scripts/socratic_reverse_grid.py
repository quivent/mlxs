#!/usr/bin/env python3
"""socratic_reverse_grid.py — 10 wave-propagation experiments in one model load.

Loads the 1B once, attaches LoRA, then for each hyperparameter configuration:
  1. Reset LoRA weights to zero (fresh adapter)
  2. Replay the captured Socratic sessions
  3. At metacognitive turns, run wave propagation with this config's hyperparams
  4. Save the resulting LoRA as ~/.mlx/adapters/65th_v4{tag}/

Hyperparameter grid sweeps LR (volume), connectivity weighting (alpha/beta/gamma),
and propagation multiplicity (passes per breakthrough turn).

Output: 10 adapters in 10 directories under ~/.mlx/adapters/65th_v4*/
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.tuner import linear_to_lora_layers

sys.path.insert(0, str(Path.home() / "socratic-tuner/experiments"))
from bio_propagate import BiologicalPropagator, BioParams

MODEL_PATH = "mlx-community/Llama-3.2-1B-Instruct-4bit"
TRIAL_DIR = Path.home() / ".mlx/socratic_trials"

META_MARKERS = [
    "i was generating", "i was trying", "i didn't actually",
    "i didn't realize", "i was unable to tell", "i may have",
    "i'm not sure", "i was relying on", "i was drawing on",
    "in fact, i", "until you pointed", "without realizing",
    "i did repeat", "i did quote", "plausible-sounding",
    "linguistic trick", "i confabulated", "noticed that",
]

def is_metacognitive(text: str) -> bool:
    t = text.lower()
    return sum(1 for m in META_MARKERS if m in t) >= 2 and len(text) >= 80


# 10 experiments — sweep LR (volume), connectivity weights, propagation multiplicity
GRID = [
    # tag,        lr,    alpha, beta, gamma, n_passes
    ("a_lr3",    1e-3, 1.0, 1.0, 0.5, 1),     # 10× louder
    ("b_lr2",    1e-2, 1.0, 1.0, 0.5, 1),     # 100× louder
    ("c_lr1",    1e-1, 1.0, 1.0, 0.5, 1),     # 1000× louder (extreme)
    ("d_lr2_VV", 1e-2, 2.0, 0.5, 0.5, 1),     # heavy V-similarity
    ("e_lr2_KK", 1e-2, 0.5, 2.0, 0.5, 1),     # heavy K-similarity
    ("f_lr2_x3", 1e-2, 1.0, 1.0, 0.5, 3),     # 3 passes per breakthrough
    ("g_lr2_x10",1e-2, 1.0, 1.0, 0.5, 10),    # 10 passes per breakthrough
    ("h_lr3_x10",1e-3, 1.0, 1.0, 0.5, 10),    # 10 passes, lower LR
    ("i_lr2_KV", 1e-2, 0.5, 0.5, 2.0, 1),     # heavy KV-cross
    ("j_lr2_x5", 5e-2, 1.0, 1.0, 0.5, 5),     # 5 passes, mid-LR
]


def replay_session_and_propagate(model, tokenizer, session, propagator, n_passes=1):
    cache = model.make_cache()
    sys_prompt = session.get("tutor_system", "")
    if sys_prompt:
        sys_text = f"<|start_header_id|>system<|end_header_id|>\n\n{sys_prompt}<|eot_id|>"
        sys_toks = mx.array([tokenizer.encode(sys_text, add_special_tokens=False)])
        _ = model(sys_toks, cache=cache)
        mx.eval(cache)
    n_props = 0
    delta_sum = 0.0
    for i, turn in enumerate(session["turns"]):
        content = turn["content"]
        role = "user" if turn["role"] == "tutor" else "assistant"
        msg = f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
        toks = mx.array([tokenizer.encode(msg, add_special_tokens=False)])
        _ = model(toks, cache=cache)
        mx.eval(cache)
        if turn["role"] == "student" and is_metacognitive(content):
            for _ in range(n_passes):
                d, _deltas = propagator.propagate(cache, apply_to_model=True, model=model)
                delta_sum += float(d)
                n_props += 1
    return n_props, delta_sum


def main() -> int:
    print("Loading 1B (once for all experiments)...")
    t0 = time.time()
    model, tokenizer = load(MODEL_PATH)
    n_layers = len(model.model.layers)
    print(f"  {n_layers} layers ({time.time() - t0:.1f}s)")

    print("Attaching LoRA...")
    linear_to_lora_layers(model, n_layers, {
        "rank": 8, "scale": 20.0, "dropout": 0.0,
    })

    # Snapshot zero-LoRA params for reset between experiments
    initial_params = dict(tree_flatten(model.trainable_parameters()))
    print(f"  trainable params snapshot: {len(initial_params)} tensors\n")

    sessions = [json.loads(p.read_text()) for p in sorted(TRIAL_DIR.glob("trial*.json"))]
    print(f"Will replay {len(sessions)} sessions per experiment.\n")

    grid_results = []
    for (tag, lr, alpha, beta, gamma, n_passes) in GRID:
        print(f"=== {tag}  lr={lr}  α={alpha} β={beta} γ={gamma}  ×{n_passes} pass(es) ===")
        # Reset LoRA to zero by reapplying the initial snapshot
        model.update(tree_unflatten(list(initial_params.items())))
        mx.eval(model.parameters())

        propagator = BiologicalPropagator(BioParams(
            lr=lr, alpha=alpha, beta=beta, gamma=gamma,
        ))

        t1 = time.time()
        total_props = 0
        total_delta = 0.0
        for sess in sessions:
            np_, dd = replay_session_and_propagate(
                model, tokenizer, sess, propagator, n_passes=n_passes,
            )
            total_props += np_
            total_delta += dd
        elapsed = time.time() - t1

        # Save the trained LoRA
        out_dir = Path.home() / f".mlx/adapters/65th_v4{tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        lora_params = dict(tree_flatten(model.trainable_parameters()))
        mx.save_safetensors(str(out_dir / "adapters.safetensors"), lora_params)
        (out_dir / "adapter_config.json").write_text(json.dumps({
            "fine_tune_type": "lora",
            "lora_parameters": {"rank": 8, "scale": 20.0, "dropout": 0.0},
            "num_layers": n_layers,
            "model": MODEL_PATH,
            "training": "wave-propagation reverse mapping",
            "hyperparams": {"lr": lr, "alpha": alpha, "beta": beta, "gamma": gamma, "n_passes_per_turn": n_passes},
            "n_propagations": total_props,
            "total_delta": total_delta,
            "elapsed_seconds": round(elapsed, 1),
        }, indent=2))
        grid_results.append({
            "tag": tag, "lr": lr, "alpha": alpha, "beta": beta, "gamma": gamma,
            "n_passes": n_passes, "n_propagations": total_props,
            "total_delta": total_delta, "elapsed_s": round(elapsed, 1),
            "adapter_path": str(out_dir),
        })
        print(f"  → {out_dir}  props={total_props}  Δ={total_delta:.4f}  ({elapsed:.1f}s)\n")

    summary_path = Path.home() / ".mlx/adapters/65th_v4_grid_summary.json"
    summary_path.write_text(json.dumps(grid_results, indent=2))
    print(f"Grid complete. Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
