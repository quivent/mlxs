"""Train Tier 1 speed drafter — SFT-distill Llama-3.2-1B on 70B's outputs.

Reads completions.jsonl (the 70B's responses to prompts), reformats as chat-
template SFT pairs, splits 85/15 train/valid, writes mlx_lm-compatible
JSONL, generates the YAML config, and runs LoRA training.

Goal: 1B drafter's distribution aligns with 70B → higher draft acceptance
in spec-decode, faster overall inference.
"""
from __future__ import annotations
import json, random, subprocess, sys
from pathlib import Path

DATA_DIR = Path.home() / ".mlx" / "datasets" / "tier1_speed_v1"
COMPLETIONS = DATA_DIR / "completions.jsonl"
ADAPTER_DIR = Path.home() / ".mlx" / "adapters" / "tier1_speed_v1"

random.seed(42)


def main():
    if not COMPLETIONS.exists():
        print(f"ERROR: no completions at {COMPLETIONS}", file=sys.stderr)
        sys.exit(1)

    recs = [json.loads(l) for l in COMPLETIONS.read_text().splitlines() if l.strip()]
    print(f"loaded {len(recs)} completions", flush=True)

    # Reformat as chat-template SFT records (no system prompt — match how 70B was queried).
    sft = []
    for r in recs:
        completion = r["completion"].rstrip()
        if not completion.endswith("<|eot_id|>"):
            completion += "<|eot_id|>"
        sft.append({"messages": [
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": completion},
        ]})

    random.shuffle(sft)
    split = int(len(sft) * 0.85)
    train, valid = sft[:split], sft[split:]
    print(f"split: {len(train)} train, {len(valid)} valid", flush=True)

    (DATA_DIR / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in train) + "\n"
    )
    (DATA_DIR / "valid.jsonl").write_text(
        "\n".join(json.dumps(r) for r in valid) + "\n"
    )

    # Speed drafter: rank 32, 16 layers, more iterations than v13 because more data.
    iters = max(200, len(train) * 3)
    config = (
        f"adapter_path: {ADAPTER_DIR}\n"
        f"batch_size: 1\n"
        f"data: {DATA_DIR}\n"
        f"fine_tune_type: lora\n"
        f"iters: {iters}\n"
        f"learning_rate: 2.0e-05\n"
        f"lora_parameters:\n"
        f"  dropout: 0.0\n"
        f"  rank: 32\n"
        f"  scale: 20.0\n"
        f"max_seq_length: 2048\n"
        f"model: mlx-community/Llama-3.2-1B-Instruct-4bit\n"
        f"num_layers: 16\n"
        f"save_every: 50\n"
        f"seed: 42\n"
        f"steps_per_eval: 50\n"
        f"train: true\n"
        f"val_batches: 4\n"
    )
    config_path = DATA_DIR / "tier1_config.yaml"
    config_path.write_text(config)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    print(f"config written: {config_path}, iters={iters}", flush=True)
    print(f"\n=== Starting training ===", flush=True)

    subprocess.run(
        ["python3", "-m", "mlx_lm", "lora", "--config", str(config_path)],
        check=True,
    )

    # Fuse to fp16 standalone for use as a draft model.
    fuse_dest = Path.home() / ".mlx" / "models" / "tier1-speed-v1-fp16"
    print(f"\n=== Fusing to {fuse_dest} ===", flush=True)
    subprocess.run([
        "python3", "-m", "mlx_lm", "fuse",
        "--model", "mlx-community/Llama-3.2-1B-Instruct-4bit",
        "--adapter-path", str(ADAPTER_DIR),
        "--save-path", str(fuse_dest),
        "--dequantize",
    ], check=True)
    print(f"\nDone. Speed drafter at: {fuse_dest}", flush=True)


if __name__ == "__main__":
    main()
