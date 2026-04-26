"""Tests for the five advanced tools: evaluate-mind, merge, cycle, serve, watch."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


# ─── evaluate-mind ────────────────────────────────────────────────────────

class EvaluateTests(unittest.TestCase):
    def test_jaccard_basic(self) -> None:
        from mlxs.train.evaluate import jaccard
        self.assertEqual(jaccard(set(), set()), 0.0)
        self.assertEqual(jaccard({"a"}, {"a"}), 1.0)
        self.assertAlmostEqual(jaccard({"a", "b"}, {"a", "c"}), 1 / 3)

    def test_bigrams(self) -> None:
        from mlxs.train.evaluate import _bigrams
        bg = _bigrams("the loop closes the loop")
        self.assertIn("the loop", bg)
        self.assertIn("loop closes", bg)

    def test_score_responses_empty(self) -> None:
        from mlxs.train.evaluate import score_responses
        out = score_responses([], {"x"})
        self.assertEqual(out["n"], 0)
        self.assertEqual(out["mean"], 0.0)

    def test_score_responses_normal(self) -> None:
        from mlxs.train.evaluate import score_responses, _bigrams
        target = _bigrams("strange loop closes the strange loop")
        responses = [
            "the strange loop closes",       # close to target
            "irrelevant response",           # far
        ]
        out = score_responses(responses, target)
        self.assertEqual(out["n"], 2)
        self.assertGreater(out["max"], out["min"])

    def test_help_returns_zero(self) -> None:
        from mlxs.train.evaluate import _cmd_train_evaluate
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_evaluate(["--help"]), 0)


# ─── merge ────────────────────────────────────────────────────────────────

class MergeTests(unittest.TestCase):
    def setUp(self) -> None:
        import mlx.core as mx
        self.mx = mx

    def test_merge_mean_two(self) -> None:
        from mlxs.train.merge import merge_mean
        a = {"k": self.mx.array([2.0, 4.0])}
        b = {"k": self.mx.array([0.0, 0.0])}
        out = merge_mean([a, b])
        # mean of (2, 0) and (4, 0)
        self.assertEqual(float(out["k"][0]), 1.0)
        self.assertEqual(float(out["k"][1]), 2.0)

    def test_merge_weighted_normalizes(self) -> None:
        from mlxs.train.merge import merge_weighted
        a = {"k": self.mx.array([10.0])}
        b = {"k": self.mx.array([0.0])}
        out = merge_weighted([a, b], [3.0, 1.0])
        # 0.75 * 10 + 0.25 * 0 = 7.5
        self.assertAlmostEqual(float(out["k"][0]), 7.5)

    def test_merge_difference(self) -> None:
        from mlxs.train.merge import merge_difference
        a = {"k": self.mx.array([5.0, 5.0])}
        b = {"k": self.mx.array([2.0, 4.0])}
        out = merge_difference(a, b)
        self.assertEqual(float(out["k"][0]), 3.0)
        self.assertEqual(float(out["k"][1]), 1.0)

    def test_merge_interpolate_endpoints(self) -> None:
        from mlxs.train.merge import merge_interpolate
        a = {"k": self.mx.array([10.0])}
        b = {"k": self.mx.array([0.0])}
        # alpha=0 → all A
        out0 = merge_interpolate(a, b, 0.0)
        self.assertAlmostEqual(float(out0["k"][0]), 10.0)
        # alpha=1 → all B
        out1 = merge_interpolate(a, b, 1.0)
        self.assertAlmostEqual(float(out1["k"][0]), 0.0)
        # alpha=0.5 → mean
        out_half = merge_interpolate(a, b, 0.5)
        self.assertAlmostEqual(float(out_half["k"][0]), 5.0)

    def test_shape_mismatch_raises(self) -> None:
        from mlxs.train.merge import merge_mean
        a = {"k": self.mx.array([1.0])}
        b = {"k": self.mx.array([1.0, 2.0])}
        with self.assertRaises(ValueError):
            merge_mean([a, b])

    def test_help_returns_zero(self) -> None:
        from mlxs.train.merge import _cmd_train_merge
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_merge(["--help"]), 0)


# ─── cycle ────────────────────────────────────────────────────────────────

class CycleTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.cycle import _cmd_train_cycle
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_cycle(["--help"]), 0)

    def test_no_args_errors_cleanly(self) -> None:
        from mlxs.train.cycle import _cmd_train_cycle
        with contextlib.redirect_stdout(io.StringIO()):
            with contextlib.redirect_stderr(io.StringIO()):
                rc = _cmd_train_cycle([])
        # Should fail without crashing
        self.assertNotEqual(rc, 0)


# ─── serve ────────────────────────────────────────────────────────────────

class ServeTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.serve import _cmd_train_serve
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_serve(["--help"]), 0)

    def test_print_mode_does_not_exec(self) -> None:
        # `--print` should NOT call os.execvp; it just shows the command.
        from mlxs.train import serve as serve_mod
        with tempfile.TemporaryDirectory() as td:
            # Make a fake adapter file the resolver will find by path.
            sf = Path(td) / "adapter.safetensors"
            sf.write_bytes(b"fake")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = serve_mod._cmd_train_serve([str(sf), "--print"])
        self.assertEqual(rc, 0)


# ─── watch ────────────────────────────────────────────────────────────────

class WatchTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.watch import _cmd_train_watch
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_watch(["--help"]), 0)

    def test_score_turn_filters_by_threshold(self) -> None:
        from mlxs.train.watch import score_turn
        # Bare response, no markers — should not qualify
        ok, info = score_turn({"prompt": "?", "response": "A short answer."},
                              marker_threshold=2, min_chars=10)
        self.assertFalse(ok)
        # Response with multiple metacog markers and ≥120 chars
        rich = "I was generating tokens without checking. In fact, I was relying on a plausible-sounding pattern. I noticed that the loop was closing in on itself."
        ok, info = score_turn({"prompt": "?", "response": rich},
                              marker_threshold=2, min_chars=120)
        self.assertTrue(ok)
        self.assertGreaterEqual(info["metacog_n"], 2)

    def test_read_turns_jsonl(self) -> None:
        from mlxs.train.watch import read_turns
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "turns.jsonl"
            p.write_text(
                json.dumps({"prompt": "Q1", "response": "A1"}) + "\n"
                + json.dumps({"prompt": "Q2", "response": "A2"}) + "\n"
            )
            out = read_turns(p)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["prompt"], "Q1")

    def test_read_turns_session_json(self) -> None:
        from mlxs.train.watch import read_turns
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "session.json"
            p.write_text(json.dumps({"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "bye"},
                {"role": "assistant", "content": "see you"},
            ]}))
            out = read_turns(p)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["prompt"], "hi")
        self.assertEqual(out[1]["response"], "see you")

    def test_show_mode_does_not_write_queue(self) -> None:
        from mlxs.train.watch import _cmd_train_watch
        with tempfile.TemporaryDirectory() as td:
            session = Path(td) / "session.jsonl"
            rich = "I was generating tokens. In fact, I was relying on a plausible-sounding heuristic. " * 5
            session.write_text(
                json.dumps({"prompt": "?", "response": rich}) + "\n"
                + json.dumps({"prompt": "?", "response": "short."}) + "\n"
            )
            queue = Path(td) / "queue.jsonl"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = _cmd_train_watch([str(session), "--queue", str(queue), "--show"])
            self.assertEqual(rc, 0)
            self.assertFalse(queue.exists())  # --show suppresses write
