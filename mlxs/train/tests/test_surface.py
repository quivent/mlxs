"""Tests for banner, scan, corpus."""
from __future__ import annotations

import contextlib
import io
import json
import unittest


class BannerTests(unittest.TestCase):
    def test_render_banner_returns_text(self) -> None:
        from mlxs.train._banner import render_banner, BANNER, SCHEMA_VERSION
        out = render_banner()
        self.assertIn("mlxs.train", out)
        self.assertIn("teaches", out)

    def test_groups_have_known_structure(self) -> None:
        from mlxs.train._banner import GROUPS
        # Every group is (name, color_fn, [(cmd, desc), ...])
        for name, color, cmds in GROUPS:
            self.assertIsInstance(name, str)
            self.assertTrue(callable(color))
            self.assertGreater(len(cmds), 0)
            for cmd, desc in cmds:
                self.assertIsInstance(cmd, str)
                self.assertIsInstance(desc, str)

    def test_render_help_lists_every_group(self) -> None:
        from mlxs.train._banner import render_help, GROUPS
        out = render_help()
        for gname, _color, _cmds in GROUPS:
            self.assertIn(gname, out)


class ScanTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.scan import _cmd_train_scan
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_scan(["--help"]), 0)

    def test_render_runs_without_crash(self) -> None:
        from mlxs.train.scan import render_scan
        out = render_scan()
        self.assertIn("HARDWARE", out)
        self.assertIn("REGISTRY", out)
        self.assertIn("TRAINED", out)
        self.assertIn("STORAGE", out)
        self.assertIn("LIVE", out)

    def test_json_mode(self) -> None:
        from mlxs.train.scan import _cmd_train_scan
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = _cmd_train_scan(["--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertIn("schema", data)
        self.assertIn("hardware", data)
        self.assertIn("adapters", data)


class CorpusTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.corpus import _cmd_train_corpus
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_corpus(["--help"]), 0)

    def test_collect_corpus_returns_records(self) -> None:
        from mlxs.train.corpus import collect_corpus
        records = collect_corpus()
        self.assertGreater(len(records), 20)
        for r in records:
            self.assertIn("schema", r)
            self.assertIn("group", r)
            self.assertIn("command", r)
            self.assertIn("help", r)
            self.assertIn("examples", r)

    def test_render_md_includes_groups(self) -> None:
        from mlxs.train.corpus import collect_corpus, render_md
        records = collect_corpus()
        md = render_md(records)
        self.assertIn("# mlxs.train", md)
        self.assertIn("## Training", md)
        self.assertIn("## Observation", md)

    def test_render_jsonl_each_line_parses(self) -> None:
        from mlxs.train.corpus import collect_corpus, render_jsonl
        records = collect_corpus()
        jl = render_jsonl(records)
        for line in jl.splitlines():
            obj = json.loads(line)
            self.assertIn("command", obj)
            self.assertTrue(obj["command"].startswith("mlx train "))


class HelpRouterTests(unittest.TestCase):
    """Bare `mlx train` and `mlx train help` should render the new banner."""
    def test_help_command_prints_help(self) -> None:
        from mlxs.train._banner import help_command
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = help_command([])
        self.assertEqual(rc, 0)
        self.assertIn("mlxs.train", buf.getvalue())
