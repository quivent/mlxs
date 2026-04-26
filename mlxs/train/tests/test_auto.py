"""Tests for the auto / learnings layers (no live model)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch


# ─── Bandit ───────────────────────────────────────────────────────────────

class BanditTests(unittest.TestCase):
    def test_cold_start_pulls_unpulled_first(self) -> None:
        from mlxs.train.auto import Bandit
        b = Bandit(["a", "b", "c"], seed=1)
        seen = {b.pick() for _ in range(20)}
        # With ε=0.2, the unpulled-first rule guarantees we touch all 3 quickly.
        # Force pulls to register them, then verify all three got selected.
        for _ in range(15):
            arm = b.pick()
            b.update(arm, 0.0)
        self.assertEqual(set(b.stats.keys()), {"a", "b", "c"})
        for s in b.stats.values():
            self.assertGreater(s.n, 0)

    def test_greedy_picks_max_mean(self) -> None:
        from mlxs.train.auto import Bandit
        b = Bandit(["a", "b"], epsilon=0.0, seed=1)
        # Both arms pulled once
        b.update("a", 1.0)
        b.update("b", -1.0)
        # Now greedy should pick 'a'
        picks = [b.pick() for _ in range(20)]
        self.assertGreater(picks.count("a"), picks.count("b"))

    def test_warm_start_loads(self) -> None:
        from mlxs.train.auto import Bandit
        b = Bandit(["a", "b"], warm_start={"a": (5, 3.0)})
        self.assertEqual(b.stats["a"].n, 5)
        self.assertAlmostEqual(b.stats["a"].mean, 0.6)
        self.assertEqual(b.stats["b"].n, 0)

    def test_update_aggregates(self) -> None:
        from mlxs.train.auto import Bandit
        b = Bandit(["a"])
        b.update("a", 0.5)
        b.update("a", -0.3)
        self.assertEqual(b.stats["a"].n, 2)
        self.assertAlmostEqual(b.stats["a"].mean, 0.1)


# ─── Learnings ────────────────────────────────────────────────────────────

class LearningsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-learnings-")
        self.root = Path(self._td.name)
        from mlxs.train import learnings
        self.learnings = learnings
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

    def test_append_then_read(self) -> None:
        rec = {"session_id": "s1", "turn": 1, "target": "alpha",
               "method": "gradient_lora", "reward": 0.5, "action": "kept"}
        self.learnings.append_history(rec)
        self.learnings.append_history({**rec, "turn": 2, "reward": -0.1, "action": "undo"})
        out = self.learnings.read_history()
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["target"], "alpha")

    def test_warm_start_aggregates(self) -> None:
        for i, r in enumerate([0.5, 0.2, -0.1]):
            self.learnings.append_history({
                "session_id": "s1", "turn": i, "target": "alpha",
                "method": "gradient_lora", "reward": r, "action": "kept",
            })
        self.learnings.append_history({
            "session_id": "s1", "turn": 9, "target": "beta",
            "method": "gradient_lora", "reward": 0.9, "action": "kept",
        })
        # Strict mode = only exact-target rows (the old behavior).
        warm = self.learnings.warm_start_strict("alpha")
        self.assertIn("gradient_lora", warm)
        n, s = warm["gradient_lora"]
        self.assertEqual(n, 3)
        self.assertAlmostEqual(s, 0.6)
        # beta entries don't leak in
        warm_beta = self.learnings.warm_start_strict("beta")
        self.assertEqual(warm_beta["gradient_lora"], (1, 0.9))

    def test_detect_patterns_empty(self) -> None:
        patterns = self.learnings.detect_patterns([])
        self.assertGreater(len(patterns), 0)

    def test_detect_patterns_finds_winner(self) -> None:
        history = [
            {"target": "alpha", "method": "gradient_lora", "reward": 0.5, "action": "kept"},
            {"target": "alpha", "method": "gradient_lora", "reward": 0.4, "action": "kept"},
            {"target": "alpha", "method": "wave", "reward": -0.5, "action": "undo"},
            {"target": "alpha", "method": "wave", "reward": -0.3, "action": "undo"},
        ]
        patterns = self.learnings.detect_patterns(history)
        # gradient_lora should be flagged as best
        self.assertTrue(any("gradient_lora" in p for p in patterns))

    def test_detect_patterns_undo_rate_warning(self) -> None:
        history = [{"target": "x", "method": "wave", "reward": -1.0, "action": "undo"}] * 10
        history += [{"target": "x", "method": "wave", "reward": 0.1, "action": "kept"}] * 2
        patterns = self.learnings.detect_patterns(history)
        self.assertTrue(any("Undo rate" in p for p in patterns))

    def test_render_md_generates_sections(self) -> None:
        for i, m in enumerate(["gradient_lora", "wave", "mirror_descent"] * 3):
            self.learnings.append_history({
                "target": "alpha", "method": m, "reward": 0.1 * (i % 3 - 1),
                "action": "kept",
            })
        md = self.learnings.render_learnings_md()
        self.assertIn("# What I've Learned", md)
        self.assertIn("Patterns", md)
        self.assertIn("Per-method aggregate", md)
        self.assertIn("alpha", md)

    def test_reset_history(self) -> None:
        self.learnings.append_history({"target": "x", "method": "y",
                                       "reward": 0.0, "action": "kept"})
        self.assertGreater(len(self.learnings.read_history()), 0)
        self.learnings.reset_history()
        self.assertEqual(self.learnings.read_history(), [])


# ─── Auto CLI plumbing ────────────────────────────────────────────────────

class AutoCLITests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.auto import _cmd_train_auto
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_auto(["--help"]), 0)

    def test_no_target_errors_cleanly(self) -> None:
        from mlxs.train.auto import _cmd_train_auto
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            rc = _cmd_train_auto([])
        self.assertNotEqual(rc, 0)

    def test_unknown_method_in_pool_errors_cleanly(self) -> None:
        from mlxs.train.auto import _cmd_train_auto
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            rc = _cmd_train_auto(["--mind", "x", "--methods", "gradient_lora,nonexistent"])
        self.assertNotEqual(rc, 0)

    def test_learnings_flag_renders(self) -> None:
        # Should print whatever learnings.md says (even empty), without crashing.
        from mlxs.train.auto import _cmd_train_auto
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_auto(["--learnings"])
        self.assertEqual(rc, 0)


# ─── AutoConfig ───────────────────────────────────────────────────────────

class AutoConfigTests(unittest.TestCase):
    def test_dataclass_defaults(self) -> None:
        from mlxs.train.auto import AutoConfig
        cfg = AutoConfig(target_kind="mind", target="x", methods=["gradient_lora"])
        self.assertEqual(cfg.turns, 50)
        self.assertEqual(cfg.eval_every, 10)
        self.assertAlmostEqual(cfg.regression_threshold, 0.02)
