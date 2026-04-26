"""Discoverers — minds, operator, inhabit. Mock the registries with temp data."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class MindsDiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-minds-")
        self.root = Path(self._td.name)
        # Set up two mind dirs
        for name in ("test_einstein", "test_shannon"):
            d = self.root / name
            d.mkdir()
            (d / "IDENTITY.md").write_text(f"# {name}\n\nI am {name}.\n")
            (d / "extras.md").write_text("supplementary\n")
        # And one bogus dir without IDENTITY.md (should be skipped)
        (self.root / "not_a_mind").mkdir()
        (self.root / "not_a_mind" / "README").write_text("not a mind")

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_discover_only_picks_dirs_with_identity(self) -> None:
        from mlxs.train.minds import discover_minds
        ms = discover_minds(self.root)
        names = sorted(m["name"] for m in ms)
        self.assertEqual(names, ["test_einstein", "test_shannon"])

    def test_system_prompt_includes_identity(self) -> None:
        from mlxs.train.minds import discover_minds, system_for
        ms = discover_minds(self.root)
        sp = system_for(ms[0])
        self.assertIn("I am", sp)

    def test_default_prompts_used_when_no_corpus(self) -> None:
        from mlxs.train.minds import discover_minds, prompts_for, _DEFAULT_BATTERY
        ms = discover_minds(self.root)
        prompts = prompts_for(ms[0])
        # No corpus.txt, no prompts.jsonl → use defaults
        self.assertEqual(len(prompts), len(_DEFAULT_BATTERY))

    def test_corpus_txt_overrides_default(self) -> None:
        from mlxs.train.minds import discover_minds, prompts_for
        # Add corpus.txt to one of the minds
        (self.root / "test_einstein" / "corpus.txt").write_text("p1\np2\n# comment\np3\n")
        ms = discover_minds(self.root)
        m = next(x for x in ms if x["name"] == "test_einstein")
        prompts = prompts_for(m)
        self.assertEqual(prompts, ["p1", "p2", "p3"])

    def test_prompts_jsonl_overrides_default(self) -> None:
        from mlxs.train.minds import discover_minds, prompts_for
        (self.root / "test_shannon" / "prompts.jsonl").write_text(
            json.dumps({"prompt": "What is information?"}) + "\n"
            + json.dumps({"prompt": "What is the unit of bits?"}) + "\n"
        )
        ms = discover_minds(self.root)
        m = next(x for x in ms if x["name"] == "test_shannon")
        prompts = prompts_for(m)
        self.assertEqual(prompts, ["What is information?", "What is the unit of bits?"])


class OperatorDiscoveryTests(unittest.TestCase):
    """Build a fake projects.db, then call discover_projects against it."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-operator-")
        self.db_path = Path(self._td.name) / "projects.db"
        self._build_db()

    def tearDown(self) -> None:
        self._td.cleanup()

    def _build_db(self) -> None:
        con = sqlite3.connect(self.db_path)
        cur = con.cursor()
        cur.executescript("""
            CREATE TABLE projects (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL,
                domain TEXT NOT NULL DEFAULT 'general',
                sensitivity TEXT NOT NULL DEFAULT 'standard',
                description TEXT, purpose TEXT,
                stack TEXT NOT NULL DEFAULT '[]',
                source_files TEXT NOT NULL DEFAULT '[]',
                source_hash TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE constraints (
                id TEXT, project_id TEXT NOT NULL, type TEXT NOT NULL,
                content TEXT NOT NULL, severity TEXT NOT NULL DEFAULT 'strong',
                source_file TEXT, created_at TEXT NOT NULL
            );
            CREATE TABLE navigation (
                id TEXT, project_id TEXT NOT NULL, category TEXT NOT NULL,
                path TEXT NOT NULL, description TEXT,
                importance TEXT NOT NULL DEFAULT 'normal', created_at TEXT NOT NULL
            );
            CREATE TABLE verification (
                id TEXT, project_id TEXT NOT NULL,
                question TEXT NOT NULL, expected_answer TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general', created_at TEXT NOT NULL
            );
            CREATE TABLE commands (
                id TEXT, project_id TEXT NOT NULL,
                name TEXT NOT NULL, command TEXT NOT NULL,
                description TEXT, category TEXT NOT NULL DEFAULT 'general',
                created_at TEXT NOT NULL
            );
            CREATE TABLE glossary (
                id TEXT, project_id TEXT NOT NULL,
                term TEXT NOT NULL, definition TEXT NOT NULL,
                context TEXT, created_at TEXT NOT NULL
            );
            CREATE TABLE personas (
                id TEXT, project_id TEXT NOT NULL,
                name TEXT NOT NULL, description TEXT NOT NULL,
                goals TEXT, pain_points TEXT, created_at TEXT NOT NULL
            );
        """)
        cur.execute(
            "INSERT INTO projects (id, name, path, domain, sensitivity, description, purpose, "
            "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
            ("p1", "TestProj", "/tmp/x", "developer-tools", "standard",
             "A test project", "Test purpose", "now", "now"),
        )
        cur.execute(
            "INSERT INTO constraints (id, project_id, type, content, severity, created_at) "
            "VALUES (?,?,?,?,?,?)",
            ("c1", "p1", "prohibition", "no panics on the audio thread", "absolute", "now"),
        )
        cur.execute(
            "INSERT INTO navigation (id, project_id, category, path, description, importance, "
            "created_at) VALUES (?,?,?,?,?,?,?)",
            ("n1", "p1", "core", "src/main.rs", "main entry", "critical", "now"),
        )
        cur.execute(
            "INSERT INTO verification (id, project_id, question, expected_answer, "
            "category, created_at) VALUES (?,?,?,?,?,?)",
            ("v1", "p1", "What is the entry?", "src/main.rs", "core", "now"),
        )
        cur.execute(
            "INSERT INTO commands (id, project_id, name, command, description, "
            "category, created_at) VALUES (?,?,?,?,?,?,?)",
            ("k1", "p1", "build", "cargo build", "compile it", "build", "now"),
        )
        cur.execute(
            "INSERT INTO glossary (id, project_id, term, definition, created_at) "
            "VALUES (?,?,?,?,?)",
            ("g1", "p1", "WASM", "WebAssembly module", "now"),
        )
        cur.execute(
            "INSERT INTO personas (id, project_id, name, description, goals, pain_points, "
            "created_at) VALUES (?,?,?,?,?,?,?)",
            ("ps1", "p1", "engineer", "the operator", "ship it", "fragility", "now"),
        )
        con.commit()
        con.close()

    def test_discover_with_patched_path(self) -> None:
        from mlxs.train import operator
        with patch.object(operator, "_PROJECTS_DB", self.db_path):
            projects = operator.discover_projects()
        self.assertEqual(len(projects), 1)
        p = projects[0]
        self.assertEqual(p["name"], "TestProj")
        self.assertEqual(len(p["constraints"]), 1)
        self.assertEqual(len(p["navigation"]), 1)
        self.assertEqual(len(p["verification"]), 1)
        self.assertEqual(len(p["commands"]), 1)
        self.assertEqual(len(p["glossary"]), 1)
        self.assertEqual(len(p["personas"]), 1)

    def test_system_prompt_includes_constraints_and_glossary(self) -> None:
        from mlxs.train import operator
        with patch.object(operator, "_PROJECTS_DB", self.db_path):
            projects = operator.discover_projects()
        sp = operator.system_for(projects[0])
        self.assertIn("TestProj", sp)
        self.assertIn("WASM", sp)
        self.assertIn("audio thread", sp)
        self.assertIn("cargo build", sp)

    def test_prompts_includes_verification_and_battery(self) -> None:
        from mlxs.train import operator
        with patch.object(operator, "_PROJECTS_DB", self.db_path):
            projects = operator.discover_projects()
        prompts = operator.prompts_for(projects[0])
        self.assertIn("What is the entry?", prompts)
        # And the operational battery is appended
        self.assertGreaterEqual(len(prompts), len(operator._OPERATIONAL_BATTERY) + 1)


class InhabitResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-inhabit-")
        self.minds = Path(self._td.name) / "minds"
        self.ops = Path(self._td.name) / "operators"
        self.minds.mkdir()
        self.ops.mkdir()

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_resolve_by_path(self) -> None:
        from mlxs.train.inhabit import resolve_adapter
        sf = self.minds / "x.safetensors"
        sf.write_bytes(b"placeholder")
        self.assertEqual(resolve_adapter(str(sf)), sf)

    def test_resolve_by_name_in_minds(self) -> None:
        from mlxs.train import inhabit
        sf = self.minds / "douglas_hofstadter" / "adapter.safetensors"
        sf.parent.mkdir()
        sf.write_bytes(b"placeholder")
        with patch.object(inhabit, "_MIND_ADAPTERS", self.minds):
            out = inhabit.resolve_adapter("douglas_hofstadter")
        self.assertEqual(out, sf)

    def test_resolve_unknown_returns_none(self) -> None:
        from mlxs.train import inhabit
        with patch.object(inhabit, "_MIND_ADAPTERS", self.minds), \
             patch.object(inhabit, "_OPERATOR_ADAPTERS", self.ops):
            self.assertIsNone(inhabit.resolve_adapter("nonexistent_mind_xyz"))

    def test_list_trained_minds(self) -> None:
        from mlxs.train import inhabit
        # Make two trained-mind slots, one without adapter.safetensors
        a = self.minds / "alpha"
        b = self.minds / "beta"
        a.mkdir(); b.mkdir()
        (a / "adapter.safetensors").write_bytes(b"x")
        with patch.object(inhabit, "_MIND_ADAPTERS", self.minds):
            out = inhabit.list_trained_minds()
        self.assertEqual([n for n, _ in out], ["alpha"])
