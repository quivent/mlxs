"""
Phase 1 monkey-patch for ``nn.QuantizedLinear.__call__``.

When enabled, intercepts forward passes whose input has ``shape[-2] == 3`` and
which satisfy the V=3 kernel constraints (4-bit, group_size=64), routing them
through ``triple_vec_kernel.quantized_matmul_v3``. Everything else falls
through to the stock ``QuantizedLinear.__call__``.

This is opt-in. Call ``enable_patch()`` to activate, ``disable_patch()`` to
restore the stock behavior. Diagnostic counters are exposed via ``get_stats()``
so you can verify whether the patch fired and at which shapes.

Phase 1 goal: prove the mechanism does not corrupt output. Speed is irrelevant
here. Correctness is the only exit criterion.
"""

from __future__ import annotations

import mlx.nn as nn

from mlx_mtp.kernels.triple_kernel import quantized_matmul_v3

_original_call = None
_patched = False

_stats = {
    "intercepted": 0,
    "fallthrough": 0,
    "by_shape": {},  # shape tuple -> count when intercepted
}


def reset_stats() -> None:
    global _stats
    _stats = {"intercepted": 0, "fallthrough": 0, "by_shape": {}}


def get_stats() -> dict:
    # Return a shallow copy so callers can't mutate internal state.
    return {
        "intercepted": _stats["intercepted"],
        "fallthrough": _stats["fallthrough"],
        "by_shape": dict(_stats["by_shape"]),
    }


def is_patched() -> bool:
    return _patched


def enable_patch() -> None:
    global _original_call, _patched
    if _patched:
        return
    _original_call = nn.QuantizedLinear.__call__

    def patched_call(self, x):
        # Only attempt interception when:
        #   - input has at least 2 dims
        #   - sequence axis (shape[-2]) is exactly 3 (Phase 0 only exports V=3)
        #   - 4-bit / group_size=64 (kernel constraints)
        #   - mode == "affine" (default; other modes route through different paths)
        #   - biases tensor is present (kernel requires it)
        try:
            mode_ok = getattr(self, "mode", "affine") == "affine"
            shape_ok = (
                x.ndim >= 2
                and x.shape[-2] == 3
                and self.bits == 4
                and self.group_size == 64
                and mode_ok
                and self.get("biases") is not None
            )
            # The Phase 0 kernel hardcodes half-precision (`half`) for x,
            # scales, biases, and output. Accept float16 natively; for
            # bfloat16 (Qwen3.5-27B main model) cast inputs to float16 at
            # the boundary and cast the result back. float32 is not
            # supported by the kernel — fall through.
            import mlx.core as _mx
            if shape_ok:
                sdtype = self["scales"].dtype
                if sdtype not in (_mx.float16, _mx.bfloat16):
                    shape_ok = False
        except Exception:
            shape_ok = False

        if shape_ok:
            orig_dtype = x.dtype
            # Dispatch strategy:
            # - bf16 scales + bf16 x: native bf16 V=3 kernel, ZERO casts,
            #   bit-identical to stock mx.quantized_matmul output. This is the
            #   correctness + shippability fix.
            # - fp16 scales + fp16 x: native fp16 V=3 kernel, also zero casts.
            # - fp16 scales + bf16/fp32 x (MTP head fed by main-model
            #   activations): cast x to fp16, run fp16 kernel, cast back.
            # - bf16 scales + fp16/fp32 x: cast x to bf16, run bf16 kernel,
            #   cast back. Rare but well-defined.
            # - Anything involving fp32 scales: fall through (kernel doesn't
            #   support fp32 scales and the cast cost is not worth it).
            if sdtype == _mx.bfloat16:
                x_k = x if x.dtype == _mx.bfloat16 else x.astype(_mx.bfloat16)
                scales_k = self["scales"]
                biases_k = self.get("biases")
            else:  # fp16 scales
                x_k = x if x.dtype == _mx.float16 else x.astype(_mx.float16)
                scales_k = self["scales"]
                biases_k = self.get("biases")

            out = quantized_matmul_v3(
                x_k,
                self["weight"],
                scales_k,
                biases_k,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
            if out.dtype != orig_dtype:
                out = out.astype(orig_dtype)
            if "bias" in self:
                out = out + self["bias"]
            _stats["intercepted"] += 1
            key = tuple(x.shape)
            _stats["by_shape"][key] = _stats["by_shape"].get(key, 0) + 1
            return out

        _stats["fallthrough"] += 1
        return _original_call(self, x)

    nn.QuantizedLinear.__call__ = patched_call
    _patched = True


def disable_patch() -> None:
    global _original_call, _patched
    if not _patched:
        return
    nn.QuantizedLinear.__call__ = _original_call
    _original_call = None
    _patched = False


__all__ = [
    "enable_patch",
    "disable_patch",
    "is_patched",
    "get_stats",
    "reset_stats",
]
