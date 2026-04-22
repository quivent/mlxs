"""Fused Metal kernels for Qwen3.5-27B decode.

gdn: GatedDeltaNet fused conv1d+silu, fused GDN step, V5 monolithic compile,
     V7 GPU-resident autoregressive loop, MTP head + adaptive generation.
triple_kernel/triple_patch: experimental triple-vector quantized matmul.
"""

from .gdn import (
    MTPHead,
    fused_conv1d_silu,
    fused_gdn_call_v2,
    fused_gdn_step,
    gpu_generate,
    load_mtp,
    mtp_generate,
    mtp_generate_adaptive,
    mtp_generate_gated,
    mtp_generate_v2,
    mtp_generate_v5,
    patch_model,
    unpatch_model,
)
from .triple_kernel import quantized_matmul_v3, triple_vec_qmm
from .triple_patch import (
    disable_patch as disable_triple_patch,
    enable_patch as enable_triple_patch,
    get_stats as get_triple_stats,
    is_patched as is_triple_patched,
    reset_stats as reset_triple_stats,
)

__all__ = [
    "MTPHead",
    "fused_conv1d_silu",
    "fused_gdn_call_v2",
    "fused_gdn_step",
    "gpu_generate",
    "load_mtp",
    "mtp_generate",
    "mtp_generate_adaptive",
    "mtp_generate_gated",
    "mtp_generate_v2",
    "mtp_generate_v5",
    "patch_model",
    "unpatch_model",
    "quantized_matmul_v3",
    "triple_vec_qmm",
    "enable_triple_patch",
    "disable_triple_patch",
    "get_triple_stats",
    "is_triple_patched",
    "reset_triple_stats",
]
