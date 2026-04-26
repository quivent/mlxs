"""Tests for the ask query router."""
from __future__ import annotations

import contextlib
import io
import unittest


class AskClassifyTests(unittest.TestCase):
    def test_best_method(self) -> None:
        from mlxs.train.ask import classify
        argv, desc = classify("best method for hofstadter")
        self.assertEqual(argv, ["train", "mind", "--best", "hofstadter"])
        self.assertIn("best", desc.lower())

    def test_running(self) -> None:
        from mlxs.train.ask import classify
        argv, _ = classify("what's running")
        self.assertEqual(argv, ["train", "aware"])
        argv, _ = classify("what is active right now")
        self.assertEqual(argv, ["train", "aware"])

    def test_hardware(self) -> None:
        from mlxs.train.ask import classify
        argv, _ = classify("hardware")
        self.assertEqual(argv[:3], ["train", "aware", "--hardware"])
        argv, _ = classify("how many GPU cores")
        self.assertEqual(argv[:3], ["train", "aware", "--hardware"])

    def test_disk(self) -> None:
        from mlxs.train.ask import classify
        argv, _ = classify("how much disk free")
        self.assertEqual(argv, ["train", "scan"])

    def test_models(self) -> None:
        from mlxs.train.ask import classify
        argv, _ = classify("what models do I have")
        self.assertEqual(argv, ["train", "mind", "--catalog"])

    def test_patterns_with_filter(self) -> None:
        from mlxs.train.ask import classify
        argv, _ = classify("patterns about wave")
        self.assertEqual(argv[:3], ["train", "mind", "--search"])
        self.assertIn("wave", argv[3])

    def test_patterns_no_filter(self) -> None:
        from mlxs.train.ask import classify
        argv, _ = classify("patterns")
        self.assertEqual(argv, ["train", "mind", "--patterns"])

    def test_history(self) -> None:
        from mlxs.train.ask import classify
        argv, _ = classify("history of einstein")
        self.assertEqual(argv[:3], ["train", "mind", "--history"])
        self.assertIn("einstein", argv)

    def test_history_unfiltered(self) -> None:
        from mlxs.train.ask import classify
        argv, _ = classify("sessions")
        self.assertEqual(argv, ["train", "mind", "--history"])

    def test_anomalies(self) -> None:
        from mlxs.train.ask import classify
        argv, _ = classify("what's broken")
        self.assertEqual(argv, ["train", "scan"])

    def test_processes(self) -> None:
        from mlxs.train.ask import classify
        argv, _ = classify("running processes")
        self.assertEqual(argv, ["train", "aware", "--processes"])

    def test_ports(self) -> None:
        from mlxs.train.ask import classify
        argv, _ = classify("listening ports")
        self.assertEqual(argv, ["train", "aware", "--ports"])

    def test_unmatched(self) -> None:
        from mlxs.train.ask import classify
        argv, desc = classify("the meaning of life is")
        self.assertIsNone(argv)
        self.assertIsNone(desc)


class AskCLITests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.ask import _cmd_train_ask
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_ask(["--help"]), 0)

    def test_no_question_shows_help(self) -> None:
        from mlxs.train.ask import _cmd_train_ask
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_ask([])
        self.assertEqual(rc, 1)

    def test_show_cmd_does_not_execute(self) -> None:
        from mlxs.train.ask import _cmd_train_ask
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_ask(["--show-cmd", "best", "method", "for", "x"])
        self.assertEqual(rc, 0)

    def test_alias_routes(self) -> None:
        # `mlx train ?` should resolve to ask
        from mlxs.cli import _TRAIN_SUB_ALIASES
        self.assertEqual(_TRAIN_SUB_ALIASES["?"], "ask")
        self.assertEqual(_TRAIN_SUB_ALIASES["ak"], "ask")
