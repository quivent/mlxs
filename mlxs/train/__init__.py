"""mlxs.train — live per-turn fine-tuning suite.

`mlx train live` opens an interactive loop where each prompt becomes a
training step: generate, collect signals, choose a (non-standard) update
method, see the per-LoRA-layer Δ, snapshot the safetensors. The methods
live in `mlxs.train.methods/` and are pluggable.

This package owns the model in-process — wave-propagation needs the live
KV cache, which an HTTP server cannot ship. One model load at startup;
every turn reuses it.
"""
