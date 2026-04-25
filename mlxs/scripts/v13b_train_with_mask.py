"""Retrain v13 with mask_prompt=True — A/B test on the bug fix.

Identical to v13 in every way except the YAML now sets mask_prompt: true.
Trains in ~30s on 1B. Output adapter at 65th_v13b_masked/.

Then compare standalone behavior on the same probes used for v13.
If mask_prompt=true produces noticeably better outputs, the bug was
material; if not, it was marginal.
"""
from __future__ import annotations
import json, subprocess
from pathlib import Path

DATA_DIR = Path.home() / ".mlx" / "datasets" / "65th_v13_who"
ADAPTER_DIR = Path.home() / ".mlx" / "adapters" / "65th_v13b_masked"
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

config = (
    f"adapter_path: {ADAPTER_DIR}\n"
    f"batch_size: 1\n"
    f"data: {DATA_DIR}\n"
    f"fine_tune_type: lora\n"
    f"iters: 100\n"
    f"learning_rate: 1.0e-05\n"
    f"lora_parameters:\n"
    f"  dropout: 0.0\n"
    f"  rank: 32\n"
    f"  scale: 20.0\n"
    f"mask_prompt: true\n"
    f"max_seq_length: 4096\n"
    f"model: mlx-community/Llama-3.2-1B-Instruct-4bit\n"
    f"num_layers: 16\n"
    f"save_every: 25\n"
    f"seed: 42\n"
    f"steps_per_eval: 25\n"
    f"train: true\n"
    f"val_batches: 4\n"
)
config_path = ADAPTER_DIR / "config.yaml"
config_path.write_text(config)
print(f"config: {config_path}, mask_prompt=True")

print("\n=== Starting v13b training (1B, ~30s) ===\n")
subprocess.run(
    ["python3", "-m", "mlx_lm", "lora", "--config", str(config_path)],
    check=True,
)
print("\nDone. Adapter:", ADAPTER_DIR)
