"""Tests for drive (Llama-as-driver) — pure parsers, no live server."""
from __future__ import annotations

import contextlib
import io
import unittest


class DriveParseTests(unittest.TestCase):
    def test_done_signal_recognized(self) -> None:
        from mlxs.train.drive import parse_tool_call
        argv, done = parse_tool_call("OK, finished. <done/>")
        self.assertTrue(done)
        self.assertIsNone(argv)
        # Also <stop/>
        argv, done = parse_tool_call("<stop>")
        self.assertTrue(done)

    def test_tool_block_extracted(self) -> None:
        from mlxs.train.drive import parse_tool_call
        argv, done = parse_tool_call(
            "Let me look at state.\n<tool>mlx train scan --brief</tool>"
        )
        self.assertFalse(done)
        self.assertEqual(argv, ["mlx", "train", "scan", "--brief"])

    def test_no_tool_no_done(self) -> None:
        from mlxs.train.drive import parse_tool_call
        argv, done = parse_tool_call("Just thinking out loud.")
        self.assertIsNone(argv)
        self.assertFalse(done)

    def test_validate_rejects_non_mlx_train(self) -> None:
        from mlxs.train.drive import validate_argv
        ok, _ = validate_argv(["ls", "-la"], allow_mutate=True)
        self.assertFalse(ok)
        ok, _ = validate_argv(["mlx", "serve", "qwen"], allow_mutate=True)
        self.assertFalse(ok)

    def test_validate_accepts_read_only_subcommand(self) -> None:
        from mlxs.train.drive import validate_argv
        ok, _ = validate_argv(["mlx", "train", "scan"], allow_mutate=False)
        self.assertTrue(ok)
        ok, _ = validate_argv(["mlx", "train", "mind", "--catalog"],
                              allow_mutate=False)
        self.assertTrue(ok)

    def test_validate_rejects_mutating_in_read_only_mode(self) -> None:
        from mlxs.train.drive import validate_argv
        ok, _ = validate_argv(["mlx", "train", "auto", "--mind", "x"],
                              allow_mutate=False)
        self.assertFalse(ok)
        # ...but accepts in mutate mode
        ok, _ = validate_argv(["mlx", "train", "auto", "--mind", "x"],
                              allow_mutate=True)
        self.assertTrue(ok)

    def test_help_returns_zero(self) -> None:
        from mlxs.train.drive import _cmd_train_drive
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_drive(["--help"]), 0)


class ObserveNamespaceTests(unittest.TestCase):
    def test_observe_namespace_exists(self) -> None:
        from mlxs.train import mind
        self.assertTrue(hasattr(mind, "observe"))
        for name in ("session_start", "session_end", "turn", "adapter",
                     "pattern", "hardware", "report", "reflection"):
            self.assertTrue(hasattr(mind.observe, name),
                            f"mind.observe.{name} missing")

    def test_observe_turn_proxy_works(self) -> None:
        """Both forms must exist and be callable (the proxy delegates)."""
        from mlxs.train import mind
        self.assertTrue(callable(mind.observe.turn))
        self.assertTrue(callable(mind.observe_turn))
        # Names tell us which is the underlying function.
        self.assertEqual(mind.observe_turn.__name__, "observe_turn")
