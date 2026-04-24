"""
Extract MTP weights from Qwen3.5-27B HF model, quantize to 4-bit,
and save as a standalone safetensors file for use with fused_gdn.py.
"""

import argparse
import mlx.core as mx
import json
import os
from pathlib import Path


def extract_mtp_weights(hf_cache: str, output: str):
    snap_dir = Path(hf_cache) / os.listdir(hf_cache)[0]
    idx_path = snap_dir / "model.safetensors.index.json"

    with open(idx_path) as f:
        idx = json.load(f)

    # Find which shards have MTP weights
    mtp_map = {k: v for k, v in idx["weight_map"].items() if "mtp" in k}
    shards_needed = set(mtp_map.values())

    print(f"Extracting {len(mtp_map)} MTP tensors from {len(shards_needed)} shards")

    # Load MTP tensors from safetensors
    mtp_weights = {}
    for shard_name in sorted(shards_needed):
        shard_path = snap_dir / shard_name
        if not shard_path.exists():
            print(f"  ERROR: {shard_path} not found")
            return

        print(f"  Loading {shard_name}...")
        from safetensors import safe_open
        with safe_open(str(shard_path), framework="numpy") as f:
            for key in f.keys():
                if key in mtp_map:
                    import numpy as np
                    arr = f.get_tensor(key)
                    mtp_weights[key] = mx.array(arr)
                    print(f"    {key}: {arr.shape} {arr.dtype}")

    print(f"\nExtracted {len(mtp_weights)} tensors")

    # Apply the norm weight shift (+1.0) that Qwen3.5 MLX sanitize does
    # when MTP weights are present
    norm_keys = (
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".norm.weight",
        ".pre_fc_norm_embedding.weight",
        ".pre_fc_norm_hidden.weight",
    )
    for k, v in mtp_weights.items():
        if any(k.endswith(sfx) for sfx in norm_keys):
            if v.ndim == 1:
                mtp_weights[k] = v + 1.0
                print(f"  Shifted norm: {k}")

    # Quantize large weight matrices to 4-bit
    quantized = {}
    for k, v in mtp_weights.items():
        if v.ndim == 2 and v.size > 1024:
            # Quantize
            v_float = v.astype(mx.float32)
            qw, qs, qb = mx.quantize(v_float, group_size=64, bits=4)
            mx.eval(qw, qs, qb)
            quantized[k] = qw
            quantized[k.replace(".weight", ".scales")] = qs
            quantized[k.replace(".weight", ".biases")] = qb
            orig_mb = v.nbytes / 1e6
            q_mb = (qw.nbytes + qs.nbytes + qb.nbytes) / 1e6
            print(f"  Quantized {k}: {orig_mb:.1f} MB -> {q_mb:.1f} MB")
        else:
            # Keep as bfloat16
            quantized[k] = v.astype(mx.bfloat16)
            mx.eval(quantized[k])

    # Save
    mx.save_safetensors(output, quantized)
    total_mb = sum(v.nbytes for v in quantized.values()) / 1e6
    print(f"\nSaved {len(quantized)} tensors to {output} ({total_mb:.1f} MB)")


def main():
    default_hf_cache = os.environ.get(
        "HF_MTP_CACHE",
        os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-27B/snapshots"),
    )
    default_output = os.environ.get(
        "MTP_WEIGHTS_OUTPUT",
        os.path.expanduser("~/mlx-fork/mtp_weights.safetensors"),
    )

    parser = argparse.ArgumentParser(description="Extract and quantize MTP weights from Qwen3.5-27B")
    parser.add_argument("--hf-cache", default=default_hf_cache,
                        help="Path to HuggingFace snapshot directory (default: $HF_MTP_CACHE or ~/.cache/huggingface/hub/models--Qwen--Qwen3.5-27B/snapshots)")
    parser.add_argument("--output", default=default_output,
                        help="Output safetensors path (default: $MTP_WEIGHTS_OUTPUT or ~/mlx-fork/mtp_weights.safetensors)")
    args = parser.parse_args()

    extract_mtp_weights(args.hf_cache, args.output)


if __name__ == "__main__":
    main()
