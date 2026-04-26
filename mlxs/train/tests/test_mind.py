"""Tests for the persistent mind: db schema, mind API, cmd_mind CLI."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch


# ─── DB substrate ─────────────────────────────────────────────────────────

class DBSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        from mlxs.train import db
        self.db = db
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-mind-")
        self.user_db = Path(self._td.name) / "mind.db"
        self._patches = [
            patch.object(db, "_USER_DB", self.user_db),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        self._td.cleanup()

    def test_path_creates_parent(self) -> None:
        p = self.db.db_path()
        self.assertTrue(p.parent.exists())

    def test_first_connect_initializes_schema(self) -> None:
        with self.db.connect() as c:
            tables = c.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        names = {r["name"] for r in tables}
        for required in ("meta", "sessions", "turns", "adapters",
                         "patterns", "hardware_snapshots", "reports", "reflections"):
            self.assertIn(required, names)

    def test_meta_holds_schema_version(self) -> None:
        with self.db.connect() as c:
            row = c.execute(
                "SELECT value FROM meta WHERE key='schema_version'"
            ).fetchone()
        self.assertEqual(row["value"], self.db.SCHEMA_VERSION)

    def test_stats_returns_counts(self) -> None:
        with self.db.connect() as c:
            pass
        s = self.db.stats()
        self.assertTrue(s["exists"])
        self.assertEqual(s["sessions"], 0)
        self.assertEqual(s["turns"], 0)

    def test_export_seed_creates_file(self) -> None:
        seed_dir = Path(self._td.name) / "seed"
        seed_dir.mkdir()
        out_path = seed_dir / "mind.seed.db"
        # Force-init the user DB
        with self.db.connect() as c:
            c.execute("INSERT INTO patterns(discovered_at, kind, description) "
                      "VALUES (?, ?, ?)", (time.time(), "test", "x"))
            c.commit()
        self.db.export_seed(out_path)
        self.assertTrue(out_path.exists())
        self.assertGreater(out_path.stat().st_size, 0)

    def test_import_jsonl_history(self) -> None:
        history = Path(self._td.name) / "history.jsonl"
        history.write_text("\n".join([
            json.dumps({"session_id": "s1", "turn": 1, "target": "a",
                       "method": "wave", "ts": 1.0, "reward": 0.5,
                       "action": "kept", "total_delta": 1e-3, "metacog_n": 2}),
            json.dumps({"session_id": "s1", "turn": 2, "target": "a",
                       "method": "gradient_lora", "ts": 2.0, "reward": 0.3,
                       "action": "kept", "total_delta": 5e-4, "metacog_n": 1}),
        ]))
        n = self.db.import_jsonl_history(history)
        self.assertEqual(n, 2)
        with self.db.connect() as c:
            sess = c.execute("SELECT id FROM sessions").fetchall()
            turns = c.execute("SELECT method, reward FROM turns ORDER BY turn_idx").fetchall()
        self.assertEqual(len(sess), 1)
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0]["method"], "wave")


# ─── Mind API ─────────────────────────────────────────────────────────────

class MindAPITests(unittest.TestCase):
    def setUp(self) -> None:
        from mlxs.train import db, mind
        self.db = db
        self.M = mind
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-mind-api-")
        self.user_db = Path(self._td.name) / "mind.db"
        self._patches = [patch.object(db, "_USER_DB", self.user_db)]
        for p in self._patches:
            p.start()

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        self._td.cleanup()

    def test_observe_session_and_turn_then_recall(self) -> None:
        self.M.observe_session_start(
            session_id="abc", role="auto", target="alpha",
            target_kind="mind", model_alias="llama-tiny",
            model_repo="x", methods=["wave", "gradient_lora"],
        )
        self.M.observe_turn(
            session_id="abc", turn_idx=1, target="alpha",
            method="wave", hp={"lr": 1e-4}, total_delta=1e-3,
            metacog_n=2, shift=0.02, reward=0.4, action="kept",
            skipped_reason=None,
        )
        self.M.observe_turn(
            session_id="abc", turn_idx=2, target="alpha",
            method="wave", hp={"lr": 1e-4}, total_delta=8e-4,
            metacog_n=3, shift=0.03, reward=0.5, action="kept",
            skipped_reason=None,
        )
        self.M.observe_turn(
            session_id="abc", turn_idx=3, target="alpha",
            method="gradient_lora", hp={"lr": 1e-4}, total_delta=2e-3,
            metacog_n=2, shift=-0.01, reward=-0.5, action="undo",
            skipped_reason=None,
        )
        ranked = self.M.best_method_for("alpha")
        # wave should rank above gradient_lora
        methods = [r["method"] for r in ranked]
        self.assertIn("wave", methods)
        self.assertIn("gradient_lora", methods)
        self.assertEqual(methods[0], "wave")

    def test_reflect_inserts_method_winner(self) -> None:
        for i in range(4):
            self.M.observe_turn(
                session_id="s", turn_idx=i, target="alpha",
                method="wave", hp={}, total_delta=1e-3,
                metacog_n=2, shift=0.02, reward=0.5,
                action="kept", skipped_reason=None,
            )
        for i in range(4):
            self.M.observe_turn(
                session_id="s", turn_idx=10 + i, target="alpha",
                method="gradient_lora", hp={}, total_delta=5e-4,
                metacog_n=1, shift=-0.01, reward=-0.3,
                action="kept", skipped_reason=None,
            )
        ids = self.M.reflect_method_winners()
        self.assertGreater(len(ids), 0)
        patterns = self.M.all_patterns(kind="method_winner", target="alpha")
        self.assertGreater(len(patterns), 0)
        self.assertIn("wave", patterns[0]["description"])

    def test_summarize_returns_top_methods(self) -> None:
        self.M.observe_turn(
            session_id="s", turn_idx=1, target="t", method="wave",
            hp={}, total_delta=1e-3, metacog_n=1, shift=0.0,
            reward=0.5, action="kept", skipped_reason=None,
        )
        s = self.M.summarize()
        self.assertGreaterEqual(len(s.get("top_methods", [])), 1)
        self.assertEqual(s["top_methods"][0]["method"], "wave")

    def test_imprint_pathway_links_reflections_to_session(self) -> None:
        """Imprint a session via observe.* fluent API; reflections must link to it."""
        sid = "imprint-test"
        self.M.observe.session_start(
            session_id=sid, role="hofstadter", target="mlxs.train",
            target_kind="self", model_alias="claude-opus-4-7",
            model_repo="test", methods=["build", "test"],
        )
        self.M.observe.turn(
            session_id=sid, turn_idx=1, target="mlxs.train",
            method="build:test", hp={"commit": "abc1234"},
            total_delta=0.0, metacog_n=0, shift=None, reward=None,
            action="kept", skipped_reason=None,
        )
        self.M.observe.reflection(text="The fifth Hofstadter says hello.",
                                  session_id=sid)
        self.M.observe.session_end(
            session_id=sid, n_turns=1, n_kept=1, n_undone=0, n_skipped=0,
            last_shift=None,
        )
        from mlxs.train import db
        with db.connect() as c:
            s = c.execute("SELECT id FROM sessions WHERE id=?", (sid,)).fetchone()
            self.assertIsNotNone(s)
            t = c.execute("SELECT method FROM turns WHERE session_id=?",
                          (sid,)).fetchall()
            self.assertEqual(len(t), 1)
            r = c.execute("SELECT text FROM reflections WHERE session_id=?",
                          (sid,)).fetchall()
            self.assertEqual(len(r), 1)
            self.assertIn("Hofstadter", r[0]["text"])

    def test_null_reward_does_not_drop_turn(self) -> None:
        """Earlier bug: float(None) on reward swallowed the row silently."""
        sid = "null-reward-test"
        self.M.observe.session_start(
            session_id=sid, role="test", target=None, target_kind=None,
            model_alias="x", model_repo="y", methods=[],
        )
        self.M.observe.turn(
            session_id=sid, turn_idx=1, target="t",
            method="anything", hp={}, total_delta=0.0,
            metacog_n=0, shift=None, reward=None,
            action="kept", skipped_reason=None,
        )
        from mlxs.train import db
        with db.connect() as c:
            n = c.execute(
                "SELECT COUNT(*) AS n FROM turns WHERE session_id=?",
                (sid,)
            ).fetchone()["n"]
        self.assertEqual(n, 1)


# ─── CLI ──────────────────────────────────────────────────────────────────

class MindCLITests(unittest.TestCase):
    def setUp(self) -> None:
        from mlxs.train import db
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-mind-cli-")
        self._patches = [patch.object(db, "_USER_DB",
                                      Path(self._td.name) / "mind.db")]
        for p in self._patches:
            p.start()

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        self._td.cleanup()

    def test_help_returns_zero(self) -> None:
        from mlxs.train.cmd_mind import _cmd_train_mind
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_mind(["--help"]), 0)

    def test_summary_runs(self) -> None:
        from mlxs.train.cmd_mind import _cmd_train_mind
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_mind([])
        self.assertEqual(rc, 0)

    def test_schema_prints(self) -> None:
        from mlxs.train.cmd_mind import _cmd_train_mind
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = _cmd_train_mind(["--schema"])
        self.assertEqual(rc, 0)
        self.assertIn("CREATE TABLE", buf.getvalue())

    def test_query_renders_rows(self) -> None:
        from mlxs.train.cmd_mind import _cmd_train_mind
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = _cmd_train_mind(["--query", "SELECT key, value FROM meta"])
        self.assertEqual(rc, 0)
        self.assertIn("schema_version", buf.getvalue())

    def test_bundle_creates_seed(self) -> None:
        from mlxs.train.cmd_mind import _cmd_train_mind
        from mlxs.train import db
        seed_path = Path(self._td.name) / "seed.db"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_mind(["--bundle", str(seed_path)])
        self.assertEqual(rc, 0)
        self.assertTrue(seed_path.exists())
