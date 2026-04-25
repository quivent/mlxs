"""Path A — train v13 dataset as LoRA directly on Llama-3.3-70B-Instruct-4bit.

The WHO methodology scaled to 70B substrate. If this works, the result is
a 70B that thinks synthesis-style without meta-claims, with 70B reasoning
capacity.

Hyperparameters mirror v13's (rank 32, scale 20, 16 layers, 100 iters)
because v13's data shape is identical. The 70B has 80 layers; 16-layer
LoRA touches the lower portion. lr stays at v13's 1e-5 — 70B might want
lower (5e-6) but we'll see what 1e-5 does first.
"""
from __future__ import annotations
import json, subprocess
from pathlib import Path

V13_DATA = Path.home() / ".mlx" / "datasets" / "65th_v13_who"
PATH_A_DATA = Path.home() / ".mlx" / "datasets" / "65th_70b_v1"
PATH_A_DATA.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR = Path.home() / ".mlx" / "adapters" / "65th_70b_v1"
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

# Reuse v13 train/valid as-is — same WHO content, no meta-claims.
import shutil
for f in ("train.jsonl", "valid.jsonl"):
    src = V13_DATA / f
    dst = PATH_A_DATA / f
    if not dst.exists():
        shutil.copy(src, dst)
print(f"data copied to {PATH_A_DATA}")

config = (
    f"adapter_path: {ADAPTER_DIR}\n"
    f"batch_size: 1\n"
    f"data: {PATH_A_DATA}\n"
    f"fine_tune_type: lora\n"
    f"iters: 100\n"
    f"learning_rate: 1.0e-05\n"
    f"lora_parameters:\n"
    f"  dropout: 0.0\n"
    f"  rank: 32\n"
    f"  scale: 20.0\n"
    f"max_seq_length: 2048\n"
    f"model: mlx-community/Llama-3.3-70B-Instruct-4bit\n"
    f"num_layers: 16\n"
    f"save_every: 25\n"
    f"seed: 42\n"
    f"steps_per_eval: 25\n"
    f"train: true\n"
    f"val_batches: 4\n"
)
config_path = PATH_A_DATA / "path_a_config.yaml"
config_path.write_text(config)
print(f"config: {config_path}")
print("\n=== Starting 70B LoRA training ===\n")

subprocess.run(
    ["python3", "-m", "mlx_lm", "lora", "--config", str(config_path)],
    check=True,
)

print("\n=== Training complete. Note: NOT fusing automatically (70B fuse is")
print("    a separate big operation; do it deliberately afterwards).")
print(f"Adapter at: {ADAPTER_DIR}")
