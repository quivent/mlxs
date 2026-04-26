"""Signals, deltas, plot helpers — pure-function tests."""
from __future__ import annotations

import unittest


class MetacogScoreTests(unittest.TestCase):
    def setUp(self) -> None:
        from mlxs.train.signals import metacog_score, META_MARKERS
        self.score = metacog_score
        self.markers = META_MARKERS

    def test_zero_on_empty(self) -> None:
        n, hits = self.score("")
        self.assertEqual(n, 0)
        self.assertEqual(hits, [])

    def test_zero_on_clean(self) -> None:
        n, hits = self.score("The capital of Japan is Tokyo.")
        self.assertEqual(n, 0)

    def test_picks_up_markers_case_insensitive(self) -> None:
        text = "I was generating text — In fact, I was relying on a plausible-sounding pattern."
        n, hits = self.score(text)
        self.assertGreaterEqual(n, 3)
        self.assertIn("i was generating", hits)

    def test_at_least_15_markers_defined(self) -> None:
        self.assertGreaterEqual(len(self.markers), 15)


class PlotTests(unittest.TestCase):
    def test_sparkline_empty(self) -> None:
        from mlxs.train.plot import sparkline
        self.assertEqual(sparkline([]), "")

    def test_sparkline_zeros(self) -> None:
        from mlxs.train.plot import sparkline
        s = sparkline([0.0, 0.0, 0.0])
        self.assertEqual(len(s), 3)

    def test_sparkline_log_scale_spans_orders_of_magnitude(self) -> None:
        from mlxs.train.plot import sparkline
        s = sparkline([1e-5, 1e-3, 1e-1], log=True)
        # First and last should be different bars (different log buckets)
        self.assertEqual(len(s), 3)
        self.assertNotEqual(s[0], s[-1])

    def test_bar_track_widths(self) -> None:
        from mlxs.train.plot import bar_track
        full = bar_track(1.0, 1.0, width=10)
        empty = bar_track(0.0, 1.0, width=10)
        half = bar_track(0.5, 1.0, width=10)
        self.assertEqual(full.count("▮"), 10)
        self.assertEqual(empty.count("▮"), 0)
        self.assertEqual(half.count("▮"), 5)

    def test_histogram_renders(self) -> None:
        from mlxs.train.plot import histogram
        out = histogram([0.0, 1e-3, 5e-4], layer_indices=[0, 1, 2])
        self.assertIn("L00", out)
        self.assertIn("L02", out)


class DeltaTests(unittest.TestCase):
    def test_per_layer_delta_zero_when_unchanged(self) -> None:
        import mlx.core as mx
        from mlxs.train.deltas import per_layer_delta
        before = {
            "model.layers.0.self_attn.q_proj.lora_a": mx.array([1.0, 2.0]),
            "model.layers.0.self_attn.q_proj.lora_b": mx.array([3.0, 4.0]),
        }
        after = {k: mx.array(v) for k, v in before.items()}  # copy
        per = per_layer_delta(before, after, [0])
        self.assertEqual(per, [0.0])

    def test_per_layer_delta_picks_up_change(self) -> None:
        import mlx.core as mx
        from mlxs.train.deltas import per_layer_delta
        before = {
            "model.layers.5.self_attn.q_proj.lora_a": mx.array([1.0]),
        }
        after = {
            "model.layers.5.self_attn.q_proj.lora_a": mx.array([2.0]),
        }
        per = per_layer_delta(before, after, [0, 5, 10])
        self.assertEqual(per[0], 0.0)   # not in `before`
        self.assertEqual(per[1], 1.0)   # the change
        self.assertEqual(per[2], 0.0)

    def test_render_table_includes_layer_indices(self) -> None:
        from mlxs.train.deltas import render_delta_table
        out = render_delta_table([0, 7, 15], [0.0, 1e-4, 2e-4])
        self.assertIn("L00", out)
        self.assertIn("L07", out)
        self.assertIn("L15", out)

    def test_render_table_handles_all_zero(self) -> None:
        from mlxs.train.deltas import render_delta_table
        out = render_delta_table([0, 1], [0.0, 0.0])
        self.assertIn("L00", out)
        self.assertIn("L01", out)
