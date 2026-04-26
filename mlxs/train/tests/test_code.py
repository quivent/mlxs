"""Tests for the code agent — pure parsers + sandbox safety."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path


class ParseActionTests(unittest.TestCase):
    def test_done(self) -> None:
        from mlxs.train.code import parse_action
        verb, params, done = parse_action("ok, finished. <done/>")
        self.assertTrue(done)
        self.assertIsNone(verb)

    def test_test(self) -> None:
        from mlxs.train.code import parse_action
        verb, _, _ = parse_action("let me run them. <test/>")
        self.assertEqual(verb, "test")

    def test_revert(self) -> None:
        from mlxs.train.code import parse_action
        verb, _, _ = parse_action("oops <revert/>")
        self.assertEqual(verb, "revert")

    def test_read(self) -> None:
        from mlxs.train.code import parse_action
        verb, params, _ = parse_action("Let me see. <read>foo/bar.py</read>")
        self.assertEqual(verb, "read")
        self.assertEqual(params["path"], "foo/bar.py")

    def test_grep(self) -> None:
        from mlxs.train.code import parse_action
        verb, params, _ = parse_action("<grep>def foo mlxs/</grep>")
        self.assertEqual(verb, "grep")
        self.assertEqual(params["args"], "def foo mlxs/")

    def test_tree(self) -> None:
        from mlxs.train.code import parse_action
        verb, params, _ = parse_action("<tree>mlxs/train</tree>")
        self.assertEqual(verb, "tree")
        self.assertEqual(params["path"], "mlxs/train")

    def test_tree_empty_defaults_to_dot(self) -> None:
        from mlxs.train.code import parse_action
        verb, params, _ = parse_action("<tree></tree>")
        self.assertEqual(verb, "tree")
        self.assertEqual(params["path"], ".")

    def test_write(self) -> None:
        from mlxs.train.code import parse_action
        reply = '<write path="x.py">\nprint("hi")\n</write>'
        verb, params, _ = parse_action(reply)
        self.assertEqual(verb, "write")
        self.assertEqual(params["path"], "x.py")
        self.assertIn("print", params["content"])

    def test_edit(self) -> None:
        from mlxs.train.code import parse_action
        reply = ('<edit path="x.py">\n'
                 '  <old>def foo():</old>\n'
                 '  <new>def foo(x):</new>\n'
                 '</edit>')
        verb, params, _ = parse_action(reply)
        self.assertEqual(verb, "edit")
        self.assertEqual(params["path"], "x.py")
        self.assertEqual(params["old"], "def foo():")
        self.assertEqual(params["new"], "def foo(x):")

    def test_no_action(self) -> None:
        from mlxs.train.code import parse_action
        verb, _, done = parse_action("just thinking out loud")
        self.assertIsNone(verb)
        self.assertFalse(done)


class WorkspaceSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-code-")
        self.workspace = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_resolve_in_workspace_accepts_inside(self) -> None:
        from mlxs.train.code import _resolve_in_workspace
        out = _resolve_in_workspace("subdir/file.py", self.workspace)
        self.assertIsNotNone(out)
        self.assertTrue(str(out).startswith(str(self.workspace)))

    def test_resolve_in_workspace_rejects_escape(self) -> None:
        from mlxs.train.code import _resolve_in_workspace
        out = _resolve_in_workspace("../../etc/passwd", self.workspace)
        self.assertIsNone(out)

    def test_resolve_in_workspace_rejects_absolute(self) -> None:
        from mlxs.train.code import _resolve_in_workspace
        out = _resolve_in_workspace("/etc/passwd", self.workspace)
        # Workspace/foo with foo as absolute: /etc/passwd. Not under workspace.
        # (Path division of an absolute path replaces.)
        self.assertIsNone(out)


class BackupRingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-backup-")
        self.workspace = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_snapshot_then_revert(self) -> None:
        from mlxs.train.code import BackupRing
        f = self.workspace / "x.py"
        f.write_text("ORIGINAL\n")
        ring = BackupRing(self.workspace)
        ring.snapshot(f)
        f.write_text("MODIFIED\n")
        msg = ring.revert_last()
        self.assertIn("RESTORED", msg)
        self.assertEqual(f.read_text(), "ORIGINAL\n")

    def test_revert_new_file_deletes_it(self) -> None:
        """If the file didn't exist when snapshot()ed, revert deletes it."""
        from mlxs.train.code import BackupRing
        f = self.workspace / "new.py"
        ring = BackupRing(self.workspace)
        ring.snapshot(f)              # file does not yet exist
        f.write_text("NEW CONTENT\n")
        msg = ring.revert_last()
        self.assertIn("DELETED", msg)
        self.assertFalse(f.exists())

    def test_revert_empty_history(self) -> None:
        from mlxs.train.code import BackupRing
        ring = BackupRing(self.workspace)
        msg = ring.revert_last()
        self.assertIn("NOTHING", msg)


class ExecuteActionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-exec-")
        self.workspace = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _ring(self):
        from mlxs.train.code import BackupRing
        return BackupRing(self.workspace)

    def test_read_existing(self) -> None:
        from mlxs.train.code import execute_action
        (self.workspace / "x.py").write_text("hello")
        out, mutated = execute_action(
            "read", {"path": "x.py"},
            workspace=self.workspace, allow_shell=False, backups=self._ring(),
        )
        self.assertIn("hello", out)
        self.assertFalse(mutated)

    def test_read_outside_workspace_rejected(self) -> None:
        from mlxs.train.code import execute_action
        out, mutated = execute_action(
            "read", {"path": "../escape.py"},
            workspace=self.workspace, allow_shell=False, backups=self._ring(),
        )
        self.assertIn("REJECTED", out)
        self.assertFalse(mutated)

    def test_edit_unique_match(self) -> None:
        from mlxs.train.code import execute_action
        (self.workspace / "y.py").write_text("foo bar baz\n")
        ring = self._ring()
        out, mutated = execute_action(
            "edit", {"path": "y.py", "old": "bar", "new": "BAR"},
            workspace=self.workspace, allow_shell=False, backups=ring,
        )
        self.assertIn("EDITED", out)
        self.assertTrue(mutated)
        self.assertEqual((self.workspace / "y.py").read_text(), "foo BAR baz\n")
        # And revert restores
        ring.revert_last()
        self.assertEqual((self.workspace / "y.py").read_text(), "foo bar baz\n")

    def test_edit_not_unique_refused(self) -> None:
        from mlxs.train.code import execute_action
        (self.workspace / "z.py").write_text("foo foo foo\n")
        out, mutated = execute_action(
            "edit", {"path": "z.py", "old": "foo", "new": "X"},
            workspace=self.workspace, allow_shell=False, backups=self._ring(),
        )
        self.assertIn("NOT UNIQUE", out)
        self.assertFalse(mutated)

    def test_edit_old_missing(self) -> None:
        from mlxs.train.code import execute_action
        (self.workspace / "a.py").write_text("nothing here\n")
        out, mutated = execute_action(
            "edit", {"path": "a.py", "old": "missing", "new": "x"},
            workspace=self.workspace, allow_shell=False, backups=self._ring(),
        )
        self.assertIn("NOT FOUND", out)
        self.assertFalse(mutated)

    def test_write_creates_file(self) -> None:
        from mlxs.train.code import execute_action
        out, mutated = execute_action(
            "write", {"path": "new.py", "content": "print('hi')\n"},
            workspace=self.workspace, allow_shell=False, backups=self._ring(),
        )
        self.assertIn("WROTE", out)
        self.assertTrue(mutated)
        self.assertEqual((self.workspace / "new.py").read_text(), "print('hi')\n")

    def test_bash_disabled_by_default(self) -> None:
        from mlxs.train.code import execute_action
        out, mutated = execute_action(
            "bash", {"cmd": "echo hi"},
            workspace=self.workspace, allow_shell=False, backups=self._ring(),
        )
        self.assertIn("REJECTED", out)
        self.assertFalse(mutated)

    def test_unknown_verb(self) -> None:
        from mlxs.train.code import execute_action
        out, mutated = execute_action(
            "telekinesis", {},
            workspace=self.workspace, allow_shell=False, backups=self._ring(),
        )
        self.assertIn("UNKNOWN", out)
        self.assertFalse(mutated)


class CodeCLITests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.code import _cmd_train_code
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_code(["--help"]), 0)

    def test_no_prompt_errors(self) -> None:
        from mlxs.train.code import _cmd_train_code
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            rc = _cmd_train_code([])
        self.assertNotEqual(rc, 0)

    def test_alias_routes(self) -> None:
        from mlxs.cli import _TRAIN_SUB_ALIASES
        self.assertEqual(_TRAIN_SUB_ALIASES["wc"], "code")
        self.assertEqual(_TRAIN_SUB_ALIASES["cod"], "code")
