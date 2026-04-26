"""Tests for the five extension features."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch


# ─── Judge eval ───────────────────────────────────────────────────────────

class JudgeEvalTests(unittest.TestCase):
    def test_parse_first_integer_basic(self) -> None:
        from mlxs.train.eval_modes import _parse_first_integer
        self.assertEqual(_parse_first_integer("Rating: 7"), 7)
        self.assertEqual(_parse_first_integer("10\nbecause it..."), 10)
        self.assertIsNone(_parse_first_integer("no number here"))
        # "100" has no word-bounded 0..10 substring → rejected
        self.assertIsNone(_parse_first_integer("100"))
        # Phrasing the model might emit
        self.assertEqual(_parse_first_integer("I'd say 8 out of 10."), 8)

    def test_judge_score_no_inputs_returns_zero(self) -> None:
        from mlxs.train.eval_modes import judge_score
        self.assertEqual(judge_score("", "y", model=None, tokenizer=None), 0.0)
        self.assertEqual(judge_score("x", "", model=None, tokenizer=None), 0.0)

    def test_score_many_judge_requires_model(self) -> None:
        from mlxs.train.eval_modes import score_many
        with self.assertRaises(RuntimeError):
            score_many(["x"], "target", mode="judge")

    def test_available_modes_includes_judge(self) -> None:
        from mlxs.train.eval_modes import AVAILABLE_MODES
        self.assertIn("judge", AVAILABLE_MODES)


# ─── Cross-target warm-start ──────────────────────────────────────────────

class CrossTargetWarmStartTests(unittest.TestCase):
    def setUp(self) -> None:
        from mlxs.train import learnings
        self.learnings = learnings
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-warm-")
        self.root = Path(self._td.name)
        self._patches = [
            patch.object(learnings, "_AUTO_ROOT", self.root),
            patch.object(learnings, "_HISTORY_PATH", self.root / "history.jsonl"),
            patch.object(learnings, "_ARMS_PATH", self.root / "arms.json"),
            patch.object(learnings, "_LEARNINGS_PATH", self.root / "learnings.md"),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        self._td.cleanup()

    def test_blend_uses_other_targets(self) -> None:
        # Three turns on alpha (gradient_lora, mean reward 0.4)
        for r in [0.3, 0.4, 0.5]:
            self.learnings.append_history({
                "target": "alpha", "method": "gradient_lora",
                "reward": r, "action": "kept",
            })
        # Five turns on beta with wave (mean reward 0.2)
        for r in [0.2, 0.2, 0.2, 0.2, 0.2]:
            self.learnings.append_history({
                "target": "beta", "method": "wave",
                "reward": r, "action": "kept",
            })

        # Strict: only alpha's gradient_lora — wave isn't there
        strict = self.learnings.warm_start_for("alpha", blend_general=False)
        self.assertIn("gradient_lora", strict)
        self.assertNotIn("wave", strict)

        # Blended: wave appears (with discounted weight)
        blended = self.learnings.warm_start_for("alpha", blend_general=True,
                                                general_weight=0.5)
        self.assertIn("wave", blended)
        # gradient_lora's stats stay the same (no other target had it)
        self.assertEqual(blended["gradient_lora"][0], 3)
        # wave's effective n should be ~ 5 × 0.5 = 2 or 3 (rounded)
        self.assertGreater(blended["wave"][0], 0)

    def test_strict_helper_matches_old_behavior(self) -> None:
        for r in [0.5, 0.5]:
            self.learnings.append_history({
                "target": "x", "method": "gradient_lora", "reward": r, "action": "kept",
            })
        for r in [0.1]:
            self.learnings.append_history({
                "target": "y", "method": "wave", "reward": r, "action": "kept",
            })
        strict = self.learnings.warm_start_strict("x")
        self.assertIn("gradient_lora", strict)
        self.assertNotIn("wave", strict)


# ─── teach-me --explain ────────────────────────────────────────────────────

class ExplainMethodTests(unittest.TestCase):
    def setUp(self) -> None:
        from mlxs.train import learnings
        self.learnings = learnings
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-explain-")
        self.root = Path(self._td.name)
        self._patches = [
            patch.object(learnings, "_AUTO_ROOT", self.root),
            patch.object(learnings, "_HISTORY_PATH", self.root / "history.jsonl"),
            patch.object(learnings, "_ARMS_PATH", self.root / "arms.json"),
            patch.object(learnings, "_LEARNINGS_PATH", self.root / "learnings.md"),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        self._td.cleanup()

    def test_unknown_method_errors(self) -> None:
        from mlxs.train.teach import _cmd_train_explain_method
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            rc = _cmd_train_explain_method("totally_made_up_method_xyz")
        self.assertNotEqual(rc, 0)

    def test_no_history_for_method_errors(self) -> None:
        from mlxs.train.teach import _cmd_train_explain_method
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            rc = _cmd_train_explain_method("wave")
        self.assertNotEqual(rc, 0)

    def test_with_history_renders(self) -> None:
        for i in range(3):
            self.learnings.append_history({
                "target": "alpha", "method": "wave",
                "prompt": f"prompt {i}", "metacog_n": 2,
                "total_delta": 1e-3,
                "reward": 0.3, "action": "kept",
                "hp": {"lr": 1e-4, "alpha": 1.0, "beta": 1.0},
            })
        from mlxs.train.teach import _cmd_train_explain_method
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_explain_method("wave")
        self.assertEqual(rc, 0)


# ─── Propagate grid CLI ──────────────────────────────────────────────────

class PropagateGridTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.propagate_grid import _cmd_train_propagate_grid
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_propagate_grid(["--help"]), 0)

    def test_unknown_options_errors(self) -> None:
        from mlxs.train.propagate_grid import _cmd_train_propagate_grid
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            rc = _cmd_train_propagate_grid(["--granularities", "made-up"])
        self.assertNotEqual(rc, 0)


# ─── Pipeline ─────────────────────────────────────────────────────────────

class PipelineTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.pipeline import _cmd_train_pipeline
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_pipeline(["--help"]), 0)

    def test_no_session_errors(self) -> None:
        from mlxs.train.pipeline import _cmd_train_pipeline
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            rc = _cmd_train_pipeline(["--target", "x"])
        self.assertNotEqual(rc, 0)

    def test_no_target_errors(self) -> None:
        from mlxs.train.pipeline import _cmd_train_pipeline
        with tempfile.TemporaryDirectory() as td:
            session = Path(td) / "s.jsonl"
            session.write_text(
                json.dumps({"prompt": "?", "response": "x"}) + "\n")
            with contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                rc = _cmd_train_pipeline([str(session)])
            self.assertNotEqual(rc, 0)

    def test_print_mode_does_not_run_auto(self) -> None:
        from mlxs.train.pipeline import _cmd_train_pipeline
        with tempfile.TemporaryDirectory() as td:
            rich = "I was generating tokens. In fact, I was relying on a plausible-sounding heuristic. " * 5
            session = Path(td) / "s.jsonl"
            session.write_text(
                json.dumps({"prompt": "Q1", "response": rich}) + "\n"
                + json.dumps({"prompt": "Q2", "response": "short."}) + "\n"
            )
            with contextlib.redirect_stdout(io.StringIO()):
                rc = _cmd_train_pipeline([
                    str(session), "--target", "fakemind", "--print",
                    "--marker-threshold", "2",
                ])
            self.assertEqual(rc, 0)
