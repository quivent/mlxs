"""
Triple-Vector Quantized MatMul kernel for 4-bit gs=64 weights on Apple M4 Max.

Produces 3 independent outputs from one weight-tile read. Microbenchmarked at
~1.04x M=1 cost (vs ~3.0x for naive three separate calls). Uses
``mx.fast.metal_kernel``.

This module is the Phase 0 packaging of the V=3 variant from
``triple_quad_vector_prototype.py``. Only V=3 is exported; V=2/V=4/V=6 are
intentionally omitted.

Constraints (any violation -> fall back to ``mx.quantized_matmul``):
    - bits = 4
    - group_size = 64
    - K must be divisible by 512
    - N must be divisible by 8

Public API
----------
``quantized_matmul_v3(x, w, scales, biases, *, transpose=True, group_size=64, bits=4)``
    Drop-in replacement for ``mx.quantized_matmul`` that dispatches to the V=3
    kernel when ``x.shape[-2] == 3`` and constraints are satisfied. For S=1, S=2,
    or any constraint violation it falls back to stock.

``triple_vec_qmm(xs, w, scales, biases, *, N, K)``
    Low-level API: takes a list of exactly 3 input vectors of shape ``(1, K)``
    and returns a list of 3 outputs of shape ``(1, N)``.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import mlx.core as mx


# ---------------------------------------------------------------------------
# Kernel source — V=3 only, extracted from triple_quad_vector_prototype.py.
# Identical bytes to the prototype's _HEADER and _make_body(3) so the compiled
# kernel binary matches.
# ---------------------------------------------------------------------------

_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

constant constexpr int BITS              = 4;
constant constexpr int GROUP_SIZE        = 64;
constant constexpr int PACK_FACTOR       = 8;
constant constexpr int BYTES_PER_PACK    = 4;
constant constexpr int PACKS_PER_THREAD  = 2;
constant constexpr int NUM_SIMDGROUPS    = 2;
constant constexpr int RESULTS_PER_SIMD  = 4;
constant constexpr int VALUES_PER_THREAD = 16;
constant constexpr int SIMD_SZ           = 32;
constant constexpr int BLOCK_SZ          = 512;
constant constexpr int SCALE_STEP        = 4;

inline float load_x16(const device half* x, thread float* xt) {
    float s = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; i += 4) {
        float a = (float)x[i], b = (float)x[i+1], c = (float)x[i+2], d = (float)x[i+3];
        s += a + b + c + d;
        xt[i]   = a;
        xt[i+1] = b / 16.0f;
        xt[i+2] = c / 256.0f;
        xt[i+3] = d / 4096.0f;
    }
    return s;
}

inline float qdot16(const device uint8_t* w, const thread float* xt, float scale, float bias, float sum) {
    const device uint16_t* ws = (const device uint16_t*)w;
    float accum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
        uint16_t v = ws[i];
        accum += xt[4*i+0] * (float)(v & 0x000f);
        accum += xt[4*i+1] * (float)(v & 0x00f0);
        accum += xt[4*i+2] * (float)(v & 0x0f00);
        accum += xt[4*i+3] * (float)(v & 0xf000);
    }
    return scale * accum + sum * bias;
}
"""


# Bfloat16 variant of the header. Identical logic, replaces `half` with
# `bfloat` in the three device-pointer signatures. Requires MSL 3.1+ /
# macOS 14+. M4 Max on current macOS supports it.
_HEADER_BF16 = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

constant constexpr int BITS              = 4;
constant constexpr int GROUP_SIZE        = 64;
constant constexpr int PACK_FACTOR       = 8;
constant constexpr int BYTES_PER_PACK    = 4;
constant constexpr int PACKS_PER_THREAD  = 2;
constant constexpr int NUM_SIMDGROUPS    = 2;
constant constexpr int RESULTS_PER_SIMD  = 4;
constant constexpr int VALUES_PER_THREAD = 16;
constant constexpr int SIMD_SZ           = 32;
constant constexpr int BLOCK_SZ          = 512;
constant constexpr int SCALE_STEP        = 4;

inline float load_x16_bf(const device bfloat* x, thread float* xt) {
    float s = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; i += 4) {
        float a = (float)x[i], b = (float)x[i+1], c = (float)x[i+2], d = (float)x[i+3];
        s += a + b + c + d;
        xt[i]   = a;
        xt[i+1] = b / 16.0f;
        xt[i+2] = c / 256.0f;
        xt[i+3] = d / 4096.0f;
    }
    return s;
}

inline float qdot16_bf(const device uint8_t* w, const thread float* xt, float scale, float bias, float sum) {
    const device uint16_t* ws = (const device uint16_t*)w;
    float accum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
        uint16_t v = ws[i];
        accum += xt[4*i+0] * (float)(v & 0x000f);
        accum += xt[4*i+1] * (float)(v & 0x00f0);
        accum += xt[4*i+2] * (float)(v & 0x0f00);
        accum += xt[4*i+3] * (float)(v & 0xf000);
    }
    return scale * accum + sum * bias;
}
"""


def _make_body_v3() -> str:
    V = 3
    decls_xt = "\n    ".join(f"thread float xt{i}[16];" for i in range(V))
    decls_r = "\n    ".join(f"thread float r{i}[4] = {{0,0,0,0}};" for i in range(V))
    decls_xp = "\n    ".join(
        f"const device half* xp{i} = x_{i} + simd_lid * VALUES_PER_THREAD;" for i in range(V)
    )
    loads = "\n        ".join(f"float sum{i} = load_x16(xp{i}, xt{i});" for i in range(V))
    dots = "\n            ".join(
        f"r{i}[row] += qdot16(wl, xt{i}, s, b, sum{i});" for i in range(V)
    )
    advances = "\n        ".join(f"xp{i} += BLOCK_SZ;" for i in range(V))
    reduces = "\n        ".join(f"float v{i} = simd_sum(r{i}[row]);" for i in range(V))
    stores = "\n            ".join(f"y_{i}[out_row + row] = (half)v{i};" for i in range(V))

    return f"""
    uint3 tid       = threadgroup_position_in_grid;
    uint  simd_gid  = simdgroup_index_in_threadgroup;
    uint  simd_lid  = thread_index_in_simdgroup;

    int in_vec_size  = K_;
    int out_vec_size = N_;

    const device uint8_t* ws = (const device uint8_t*)w;

    {decls_xt}
    {decls_r}

    int in_vec_size_w = in_vec_size * BYTES_PER_PACK / PACK_FACTOR;
    int in_vec_size_g = in_vec_size / GROUP_SIZE;
    int out_row = tid.y * (NUM_SIMDGROUPS * RESULTS_PER_SIMD)
                + simd_gid * RESULTS_PER_SIMD;

    const device uint8_t* ws_p = ws + out_row * in_vec_size_w
                                    + simd_lid * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device half* sc_p = scales + out_row * in_vec_size_g + simd_lid / SCALE_STEP;
    const device half* bi_p = biases + out_row * in_vec_size_g + simd_lid / SCALE_STEP;
    {decls_xp}

    for (int k = 0; k < in_vec_size; k += BLOCK_SZ) {{
        {loads}

        #pragma clang loop unroll(full)
        for (int row = 0; row < 4; row++) {{
            const device uint8_t* wl = ws_p + row * in_vec_size_w;
            float s = (float)sc_p[row * in_vec_size_g];
            float b = (float)bi_p[row * in_vec_size_g];
            {dots}
        }}

        ws_p += BLOCK_SZ * BYTES_PER_PACK / PACK_FACTOR;
        sc_p += BLOCK_SZ / GROUP_SIZE;
        bi_p += BLOCK_SZ / GROUP_SIZE;
        {advances}
    }}

    #pragma clang loop unroll(full)
    for (int row = 0; row < 4; row++) {{
        {reduces}
        if (simd_lid == 0 && (out_row + row) < out_vec_size) {{
            {stores}
        }}
    }}
"""


_V3_KERNEL = mx.fast.metal_kernel(
    name="qmv_fast_v3_b4_g64",
    input_names=["w", "scales", "biases", "x_0", "x_1", "x_2"],
    output_names=["y_0", "y_1", "y_2"],
    header=_HEADER,
    source=_make_body_v3(),
    ensure_row_contiguous=True,
)


def _make_body_v3_bf16() -> str:
    """Bfloat16 variant of the V=3 kernel body.

    Differences from _make_body_v3:
        - Device pointers use ``bfloat`` instead of ``half``.
        - Calls ``load_x16_bf`` / ``qdot16_bf`` (the bfloat-typed header
          helpers).
        - Stores cast float accum to ``bfloat`` instead of ``half``.
    Internal accumulation stays in ``float`` — identical to the fp16 path.
    """
    V = 3
    decls_xt = "\n    ".join(f"thread float xt{i}[16];" for i in range(V))
    decls_r = "\n    ".join(f"thread float r{i}[4] = {{0,0,0,0}};" for i in range(V))
    decls_xp = "\n    ".join(
        f"const device bfloat* xp{i} = x_{i} + simd_lid * VALUES_PER_THREAD;" for i in range(V)
    )
    loads = "\n        ".join(f"float sum{i} = load_x16_bf(xp{i}, xt{i});" for i in range(V))
    dots = "\n            ".join(
        f"r{i}[row] += qdot16_bf(wl, xt{i}, s, b, sum{i});" for i in range(V)
    )
    advances = "\n        ".join(f"xp{i} += BLOCK_SZ;" for i in range(V))
    reduces = "\n        ".join(f"float v{i} = simd_sum(r{i}[row]);" for i in range(V))
    stores = "\n            ".join(f"y_{i}[out_row + row] = (bfloat)v{i};" for i in range(V))

    return f"""
    uint3 tid       = threadgroup_position_in_grid;
    uint  simd_gid  = simdgroup_index_in_threadgroup;
    uint  simd_lid  = thread_index_in_simdgroup;

    int in_vec_size  = K_;
    int out_vec_size = N_;

    const device uint8_t* ws = (const device uint8_t*)w;

    {decls_xt}
    {decls_r}

    int in_vec_size_w = in_vec_size * BYTES_PER_PACK / PACK_FACTOR;
    int in_vec_size_g = in_vec_size / GROUP_SIZE;
    int out_row = tid.y * (NUM_SIMDGROUPS * RESULTS_PER_SIMD)
                + simd_gid * RESULTS_PER_SIMD;

    const device uint8_t* ws_p = ws + out_row * in_vec_size_w
                                    + simd_lid * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device bfloat* sc_p = scales + out_row * in_vec_size_g + simd_lid / SCALE_STEP;
    const device bfloat* bi_p = biases + out_row * in_vec_size_g + simd_lid / SCALE_STEP;
    {decls_xp}

    for (int k = 0; k < in_vec_size; k += BLOCK_SZ) {{
        {loads}

        #pragma clang loop unroll(full)
        for (int row = 0; row < 4; row++) {{
            const device uint8_t* wl = ws_p + row * in_vec_size_w;
            float s = (float)sc_p[row * in_vec_size_g];
            float b = (float)bi_p[row * in_vec_size_g];
            {dots}
        }}

        ws_p += BLOCK_SZ * BYTES_PER_PACK / PACK_FACTOR;
        sc_p += BLOCK_SZ / GROUP_SIZE;
        bi_p += BLOCK_SZ / GROUP_SIZE;
        {advances}
    }}

    #pragma clang loop unroll(full)
    for (int row = 0; row < 4; row++) {{
        {reduces}
        if (simd_lid == 0 && (out_row + row) < out_vec_size) {{
            {stores}
        }}
    }}
"""


_V3_KERNEL_BF16 = mx.fast.metal_kernel(
    name="qmv_fast_v3_b4_g64_bf16",
    input_names=["w", "scales", "biases", "x_0", "x_1", "x_2"],
    output_names=["y_0", "y_1", "y_2"],
    header=_HEADER_BF16,
    source=_make_body_v3_bf16(),
    ensure_row_contiguous=True,
)


# ---------------------------------------------------------------------------
# Low-level API
# ---------------------------------------------------------------------------

def triple_vec_qmm(
    xs: Sequence[mx.array],
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    N: int,
    K: int,
) -> List[mx.array]:
    """Run the V=3 custom kernel on three independent input vectors.

    Args:
        xs: sequence of exactly 3 arrays of shape ``(1, K)`` and the same dtype.
        w, scales, biases: quantized weight tensors in transpose=True layout
            (``w.shape = (N, K*bits/32)``, ``scales/biases.shape = (N, K/gs)``).
        N: output dim (rows of w).
        K: input dim.

    Returns:
        List of 3 outputs, each shape ``(1, N)``.
    """
    assert len(xs) == 3, f"triple_vec_qmm requires exactly 3 inputs, got {len(xs)}"
    assert K % 512 == 0, f"K must be divisible by 512, got {K}"
    assert N % 8 == 0, f"N must be divisible by 8, got {N}"
    bn = 8
    n_tg_y = (N + bn - 1) // bn
    grid = (32, 2 * n_tg_y, 1)
    tg = (32, 2, 1)

    # Pick the kernel that matches the input dtype. fp16 and bf16 have
    # parallel kernel registrations; their scales/biases must match the
    # corresponding input dtype. Anything else is a caller error.
    x_dtype = xs[0].dtype
    if x_dtype == mx.bfloat16:
        assert scales.dtype == mx.bfloat16, \
            f"bf16 V=3: scales must be bfloat16, got {scales.dtype}"
        assert biases.dtype == mx.bfloat16, \
            f"bf16 V=3: biases must be bfloat16, got {biases.dtype}"
        kernel = _V3_KERNEL_BF16
    elif x_dtype == mx.float16:
        assert scales.dtype == mx.float16, \
            f"fp16 V=3: scales must be float16, got {scales.dtype}"
        assert biases.dtype == mx.float16, \
            f"fp16 V=3: biases must be float16, got {biases.dtype}"
        kernel = _V3_KERNEL
    else:
        raise AssertionError(
            f"V=3 kernel only supports fp16 and bf16 inputs, got {x_dtype}"
        )

    out = kernel(
        inputs=[w, scales, biases, xs[0], xs[1], xs[2]],
        template=[("K_", K), ("N_", N)],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(1, N), (1, N), (1, N)],
        output_dtypes=[x_dtype, x_dtype, x_dtype],
    )
    return out


# ---------------------------------------------------------------------------
# High-level dispatcher
# ---------------------------------------------------------------------------

def _can_use_v3(x_shape, w_shape, group_size: int, bits: int) -> bool:
    if bits != 4 or group_size != 64:
        return False
    if len(x_shape) < 2:
        return False
    K = x_shape[-1]
    if K % 512 != 0:
        return False
    N = w_shape[0]
    if N % 8 != 0:
        return False
    return True


def quantized_matmul_v3(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: Optional[mx.array] = None,
    *,
    transpose: bool = True,
    group_size: int = 64,
    bits: int = 4,
) -> mx.array:
    """Drop-in replacement for ``mx.quantized_matmul`` that uses V=3 at S=3.

    Behavior:
        - x has shape ``[..., S, K]`` (typically ``[B, S, K]``).
        - For S=3 with bits=4, gs=64, K%512==0, N%8==0, transpose=True, biases
          present: dispatch to the V=3 custom kernel.
        - Otherwise: fall back to ``mx.quantized_matmul``.

    Returns:
        Output of shape ``[..., S, N]``.
    """
    # Constraint short-circuits — fall back to stock for anything we don't
    # handle. Do NOT silently produce wrong results.
    if not transpose:
        return mx.quantized_matmul(x, w, scales, biases, transpose=transpose,
                                   group_size=group_size, bits=bits)
    if biases is None:
        return mx.quantized_matmul(x, w, scales, biases, transpose=transpose,
                                   group_size=group_size, bits=bits)
    if x.ndim < 2:
        return mx.quantized_matmul(x, w, scales, biases, transpose=transpose,
                                   group_size=group_size, bits=bits)
    S = x.shape[-2]
    if S != 3:
        # S=1 / S=2 / S>=4 → stock. (Phase 0: V=2 not exported.)
        return mx.quantized_matmul(x, w, scales, biases, transpose=transpose,
                                   group_size=group_size, bits=bits)
    if not _can_use_v3(x.shape, w.shape, group_size, bits):
        return mx.quantized_matmul(x, w, scales, biases, transpose=transpose,
                                   group_size=group_size, bits=bits)

    K = x.shape[-1]
    N = w.shape[0]

    # Flatten leading dims so x is [B', 3, K]; we expect B' == 1 in practice
    # but handle the general single-batch case by reshaping.
    leading = x.shape[:-2]
    nlead = 1
    for d in leading:
        nlead *= d
    if nlead != 1:
        # Multi-batch not supported by the V=3 kernel as written; fall back.
        return mx.quantized_matmul(x, w, scales, biases, transpose=transpose,
                                   group_size=group_size, bits=bits)

    x_flat = x.reshape(3, K)
    x0 = x_flat[0:1]   # (1, K)
    x1 = x_flat[1:2]
    x2 = x_flat[2:3]

    y0, y1, y2 = triple_vec_qmm([x0, x1, x2], w, scales, biases, N=N, K=K)
    # (1,N) each → (3,N) → original leading shape + (3,N)
    out = mx.stack([y0.reshape(N), y1.reshape(N), y2.reshape(N)], axis=0)
    out = out.reshape(*leading, 3, N)
    return out


__all__ = ["triple_vec_qmm", "quantized_matmul_v3"]
