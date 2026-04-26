"""Tests for short aliases, tree, docs."""
from __future__ import annotations

import contextlib
import io
import unittest


class AliasTests(unittest.TestCase):
    def test_alias_table_complete(self) -> None:
        from mlxs.cli import _TRAIN_SUB_ALIASES
        # Sample core ones
        self.assertEqual(_TRAIN_SUB_ALIASES["s"], "scan")
        self.assertEqual(_TRAIN_SUB_ALIASES["m"], "mind")
        self.assertEqual(_TRAIN_SUB_ALIASES["au"], "auto")
        self.assertEqual(_TRAIN_SUB_ALIASES["tm"], "teach-me")
        self.assertEqual(_TRAIN_SUB_ALIASES["d"], "drive")
        self.assertEqual(_TRAIN_SUB_ALIASES["dx"], "docs")
        self.assertEqual(_TRAIN_SUB_ALIASES["ts"], "tree")

    def test_alias_resolution_via_router(self) -> None:
        # Run `mlx train s --help` should resolve to scan and print scan help
        from mlxs.cli import _cmd_train_router
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = _cmd_train_router(["s", "--help"])
        self.assertEqual(rc, 0)
        self.assertIn("mlx train scan", buf.getvalue())


class TreeTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.tree import _cmd_train_tree
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_tree(["--help"]), 0)

    def test_default_renders(self) -> None:
        from mlxs.train.tree import _cmd_train_tree
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = _cmd_train_tree([])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("commands", out.lower())
        self.assertIn("Training", out)

    def test_files_view(self) -> None:
        from mlxs.train.tree import _cmd_train_tree
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = _cmd_train_tree(["--files"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("files", out.lower())

    def test_schema_view(self) -> None:
        from mlxs.train.tree import _cmd_train_tree
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = _cmd_train_tree(["--schema"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("mind schema", out.lower())


class DocsTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.docs import _cmd_train_docs
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_docs(["--help"]), 0)

    def test_render_includes_sections(self) -> None:
        from mlxs.train.docs import render_docs
        out = render_docs()
        for needed in ("# mlxs.train", "## Quickstart", "## Architecture",
                       "## Command reference", "## Short aliases",
                       "## Mind schema"):
            self.assertIn(needed, out)
