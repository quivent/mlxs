"""mlx_mtp — Qwen3.5-27B MTP speculative decoding on Apple Silicon.

Subpackages:
    kernels      Fused Metal kernels (GDN + MTP head + triple-vec)
    speculative  Rollback protocol, generation loops, adaptive controllers
    server       OpenAI-compatible HTTP server + REPL
    tools        Weight extraction + internals signal callbacks
    bench        Benchmark harnesses (v5, v7, profile, adaptive)
"""

__version__ = "0.1.0"
