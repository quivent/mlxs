"""Hooks helpers — pure-function tests (no model)."""
from __future__ import annotations

import unittest


class HookHelperTests(unittest.TestCase):
    def test_stats_of_shape(self) -> None:
        import mlx.core as mx
        from mlxs.train.hooks import _stats_of
        h = mx.array([[1.0, -2.0, 3.0], [-1.0, 2.0, -3.0]])
        ma, mx_, sd, nm = _stats_of(h)
        self.assertGreater(ma, 0)
        self.assertGreaterEqual(mx_, 3.0)
        self.assertGreater(nm, 0)

    def test_layer_capture_dataclass(self) -> None:
        from mlxs.train.hooks import LayerCapture
        c = LayerCapture(layer_idx=5)
        self.assertEqual(c.layer_idx, 5)
        self.assertEqual(c.residual_mean_abs, 0.0)
        self.assertIsNone(c.kl_to_final)


class CausalMaskTests(unittest.TestCase):
    def test_short_seq_returns_none(self) -> None:
        import mlx.core as mx
        from mlxs.train.hooks import _causal_mask
        out = _causal_mask(1, mx.float32)
        self.assertIsNone(out)

    def test_longer_seq_returns_mask(self) -> None:
        import mlx.core as mx
        from mlxs.train.hooks import _causal_mask
        out = _causal_mask(4, mx.float32)
        self.assertEqual(out.shape, (4, 4))


class EncodeChatTests(unittest.TestCase):
    """Smoke-test: can we call encode_chat? (Skip if mlx_lm not loaded.)"""
    def test_signature_callable(self) -> None:
        from mlxs.train.hooks import encode_chat
        self.assertTrue(callable(encode_chat))
