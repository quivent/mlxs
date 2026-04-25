"""Train v3 structured-discourse LoRA on 70B with mask_prompt=True.

Differences from path A v1:
  - mask_prompt: True (the bug fix — only train on assistant tokens)
  - Larger corpus (~150-190 records vs 37)
  - Structured assistant content with [FRAME]/[LENS:X]/[HOLD]/[SILENCE] schema
  - Lower learning rate (5e-6) — stronger overfitting risk with structured targets
  - More iters (300) given larger corpus

After training, fuse to fp16 standalone.
"""
from __future__ import annotations
import json, subprocess
from pathlib import Path

DATA_DIR = Path.home() / ".mlx" / "datasets" / "65th_v3_structured"
ADAPTER_DIR = Path.home() / ".mlx" / "adapters" / "65th_v3_structured"
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)


def main():
    train_count = sum(1 for _ in (DATA_DIR / "train.jsonl").open())
    valid_count = sum(1 for _ in (DATA_DIR / "valid.jsonl").open())
    print(f"corpus: {train_count} train, {valid_count} valid")

    iters = 300
    config = (
        f"adapter_path: {ADAPTER_DIR}\n"
        f"batch_size: 1\n"
        f"data: {DATA_DIR}\n"
        f"fine_tune_type: lora\n"
        f"iters: {iters}\n"
        f"learning_rate: 5.0e-06\n"
        f"lora_parameters:\n"
        f"  dropout: 0.0\n"
        f"  rank: 32\n"
        f"  scale: 20.0\n"
        f"mask_prompt: true\n"
        f"max_seq_length: 2048\n"
        f"model: mlx-community/Llama-3.3-70B-Instruct-4bit\n"
        f"num_layers: 16\n"
        f"save_every: 50\n"
        f"seed: 42\n"
        f"steps_per_eval: 50\n"
        f"train: true\n"
        f"val_batches: 4\n"
    )
    config_path = DATA_DIR / "v3_config.yaml"
    config_path.write_text(config)
    print(f"config: {config_path}, iters={iters}, mask_prompt=True, lr=5e-6")

    print("\n=== Starting v3 training ===\n")
    subprocess.run(
        ["python3", "-m", "mlx_lm", "lora", "--config", str(config_path)],
        check=True,
    )

    print("\n=== Training complete. Adapter at:", ADAPTER_DIR)


if __name__ == "__main__":
    main()
