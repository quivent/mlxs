"""Tests for teach-me, eval_modes, and propagate."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


# ─── teach-me ─────────────────────────────────────────────────────────────

class TeachTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.teach import _cmd_train_teach
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_teach(["--help"]), 0)

    def test_no_curriculum_errors_cleanly(self) -> None:
        from mlxs.train.teach import _cmd_train_teach
        from mlxs.train import learnings
        # Patch history path to a known-empty file.
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "history.jsonl"
            with patch.object(learnings, "_HISTORY_PATH", empty):
                with contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    rc = _cmd_train_teach([])
        self.assertNotEqual(rc, 0)

    def test_commentary_matches(self) -> None:
        from mlxs.train.teach import _commentary_per_choice
        msg = _commentary_per_choice("wave", "wave", 0.5, "kept")
        self.assertIn("same call", msg)
        msg = _commentary_per_choice("wave", "gradient_lora", 0.4, "kept")
        self.assertIn("gradient_lora", msg)

    def test_aggregate_report_renders(self) -> None:
        from mlxs.train.teach import _aggregate_report
        rounds = [
            {"user": "wave", "actual": "wave", "reward": 0.3, "action": "kept", "metacog_n": 2},
            {"user": "wave", "actual": "gradient_lora", "reward": 0.5, "action": "kept", "metacog_n": 3},
            {"user": "gradient_lora", "actual": "gradient_lora", "reward": 0.1, "action": "kept", "metacog_n": 1},
        ]
        report = _aggregate_report(rounds)
        self.assertIn("TEACH-ME REPORT", report)
        self.assertIn("Where you and the bandit diverged", report)
        self.assertIn("accuracy", report.lower())

    def test_pedagogy_finds_high_metacog_pattern(self) -> None:
        from mlxs.train.teach import _pedagogy
        rounds = [
            {"user": "?", "actual": "wave", "reward": 0.3, "action": "kept", "metacog_n": 3},
            {"user": "?", "actual": "wave", "reward": 0.4, "action": "kept", "metacog_n": 4},
            {"user": "?", "actual": "wave", "reward": 0.2, "action": "kept", "metacog_n": 2},
            {"user": "?", "actual": "gradient_lora", "reward": 0.1, "action": "kept", "metacog_n": 0},
        ]
        out = _pedagogy(rounds)
        self.assertTrue(any("high-metacog" in p for p in out))


# ─── eval_modes ───────────────────────────────────────────────────────────

class EvalModeTests(unittest.TestCase):
    def test_bigram_score_basic(self) -> None:
        from mlxs.train.eval_modes import bigram_score
        self.assertGreater(
            bigram_score("the strange loop", "a strange loop closes"),
            0.0,
        )
        self.assertEqual(bigram_score("", "x y z"), 0.0)

    def test_marker_score_responds_to_synthesis_words(self) -> None:
        from mlxs.train.eval_modes import marker_score
        plain = marker_score("Hello, how are you today?")
        rich = marker_score("This is a strange loop in a tangled hierarchy.")
        self.assertGreater(rich, plain)

    def test_score_many_modes(self) -> None:
        from mlxs.train.eval_modes import score_many
        out = score_many(["the strange loop", "boring sentence"],
                          "the strange loop closes",
                          mode="bigram")
        self.assertEqual(out["n"], 2)
        self.assertEqual(out["mode"], "bigram")
        self.assertGreater(out["max"], out["min"])

    def test_score_many_marker_mode(self) -> None:
        from mlxs.train.eval_modes import score_many
        out = score_many(["plain", "the strange loop hofstadter"],
                          target_text="",
                          mode="marker")
        self.assertGreater(out["max"], out["min"])

    def test_score_many_unknown_mode_raises(self) -> None:
        from mlxs.train.eval_modes import score_many
        with self.assertRaises(ValueError):
            score_many(["x"], "y", mode="totally-made-up")

    def test_jaccard_extremes(self) -> None:
        from mlxs.train.eval_modes import jaccard
        self.assertEqual(jaccard(set(), set()), 0.0)
        self.assertEqual(jaccard({"a"}, {"a"}), 1.0)
        self.assertAlmostEqual(jaccard({"a", "b", "c"}, {"a"}), 1 / 3)


# ─── propagate method ─────────────────────────────────────────────────────

class PropagateMethodTests(unittest.TestCase):
    def test_method_registered(self) -> None:
        from mlxs.train.methods import has_method, get_method
        self.assertTrue(has_method("propagate"))
        m = get_method("propagate")
        self.assertEqual(m.name, "propagate")
        self.assertEqual(m.status, "working")

    def test_default_hyperparams(self) -> None:
        from mlxs.train.methods import get_method
        m = get_method("propagate")
        self.assertEqual(m.hp["granularity"], "layer")
        self.assertEqual(m.hp["source"], "v")
        self.assertEqual(m.hp["apply_mode"], "weight_aligned")

    def test_hp_validation_unknown_granularity(self) -> None:
        # Without a real session, we can still verify the early validation
        # branch returns a non-applied result with a reason.
        from mlxs.train.methods.propagate import PropagateMethod
        m = PropagateMethod()
        m.hp["granularity"] = "made-up"

        class _FakeSignals:
            cache = ["x"]
        result = m.apply(session=None, signals=_FakeSignals())
        self.assertFalse(result["applied"])
        self.assertIn("granularity", result["skipped_reason"])

    def test_hp_validation_unknown_source(self) -> None:
        from mlxs.train.methods.propagate import PropagateMethod
        m = PropagateMethod()
        m.hp["source"] = "xyz"

        class _FakeSignals:
            cache = ["x"]
        result = m.apply(session=None, signals=_FakeSignals())
        self.assertFalse(result["applied"])
        self.assertIn("source", result["skipped_reason"])

    def test_no_cache_skipped(self) -> None:
        from mlxs.train.methods.propagate import PropagateMethod
        m = PropagateMethod()

        class _FakeSignals:
            cache = None
        result = m.apply(session=None, signals=_FakeSignals())
        self.assertFalse(result["applied"])
        self.assertIn("no cache", result["skipped_reason"])

    def test_alias_pr_resolves(self) -> None:
        from mlxs.train.methods import has_method, get_method
        self.assertTrue(has_method("pr"))
        self.assertEqual(get_method("pr").name, "propagate")
