"""Tests for the four new tools: heads, converse, graph, shuffle."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch


# ─── heads ────────────────────────────────────────────────────────────────

class HeadsModuleTests(unittest.TestCase):
    def test_mtp_heads_init(self) -> None:
        from mlxs.train.heads import MTPHeads
        heads = MTPHeads(hidden_dim=8, vocab_size=16, k=3)
        self.assertEqual(heads.k, 3)
        self.assertEqual(len(heads.heads), 3)
        # Forward call shape
        import mlx.core as mx
        h = mx.zeros((1, 4, 8))  # [B, T, hidden]
        out = heads(h, head_idx=0)
        self.assertEqual(out.shape, (1, 4, 16))

    def test_save_load_roundtrip(self) -> None:
        import mlx.core as mx
        from mlxs.train.heads import MTPHeads, save_heads, load_heads
        with tempfile.TemporaryDirectory() as td:
            heads = MTPHeads(hidden_dim=8, vocab_size=16, k=2)
            sf = save_heads(heads, Path(td) / "heads.safetensors")
            self.assertTrue(sf.exists())
            loaded = load_heads(sf, hidden_dim=8, vocab_size=16, k=2)
            self.assertEqual(len(loaded.heads), 2)
            # Verify a forward pass shape post-load
            out = loaded(mx.zeros((1, 3, 8)), head_idx=1)
            self.assertEqual(out.shape, (1, 3, 16))

    def test_causal_mask_short(self) -> None:
        import mlx.core as mx
        from mlxs.train.heads import _causal_mask
        self.assertIsNone(_causal_mask(1, mx.float32))


# ─── graph ────────────────────────────────────────────────────────────────

class GraphTests(unittest.TestCase):
    def setUp(self) -> None:
        from mlxs.train import graph as graph_mod
        self.mod = graph_mod
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-graph-")
        self.root = Path(self._td.name)
        self.minds_mf = self.root / "minds.jsonl"
        self.ops_mf = self.root / "ops.jsonl"
        self.heads_mf = self.root / "heads.jsonl"
        # Seed two manifests
        self.minds_mf.write_text(
            json.dumps({"name": "douglas_hofstadter", "ts": time.time() - 100,
                       "method": "wave", "model_alias": "llama-tiny"}) + "\n"
            + json.dumps({"name": "douglas_hofstadter", "ts": time.time() - 50,
                         "method": "gradient_lora", "model_alias": "llama-tiny"}) + "\n"
            + json.dumps({"name": "claude_shannon", "ts": time.time() - 30,
                         "method": "echo_amplify", "model_alias": "llama-tiny"}) + "\n"
        )
        self.ops_mf.write_text(
            json.dumps({"name": "DAW", "ts": time.time() - 10,
                       "method": "gradient_lora", "model_alias": "llama-small"}) + "\n"
        )
        self.heads_mf.write_text("")

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_read_manifest_handles_missing(self) -> None:
        from mlxs.train.graph import _read_manifest
        out = _read_manifest(Path(self.root) / "missing.jsonl")
        self.assertEqual(out, [])

    def test_group_events(self) -> None:
        from mlxs.train.graph import _read_manifest, _group_events
        events = _read_manifest(self.minds_mf)
        groups = _group_events(events)
        self.assertIn("douglas_hofstadter", groups)
        self.assertEqual(len(groups["douglas_hofstadter"]), 2)
        # Sorted by ts ascending — last is the most recent
        self.assertEqual(groups["douglas_hofstadter"][-1]["method"], "gradient_lora")

    def test_render_tree_with_patched_kinds(self) -> None:
        new_kinds = [
            ("minds", self.minds_mf),
            ("operators", self.ops_mf),
            ("heads", self.heads_mf),
        ]
        with patch.object(self.mod, "_KINDS", new_kinds):
            out = self.mod.render_tree()
        self.assertIn("minds/", out)
        self.assertIn("douglas_hofstadter", out)
        self.assertIn("claude_shannon", out)
        self.assertIn("operators/", out)
        self.assertIn("DAW", out)

    def test_render_markdown_with_patched_kinds(self) -> None:
        new_kinds = [
            ("minds", self.minds_mf),
            ("operators", self.ops_mf),
            ("heads", self.heads_mf),
        ]
        with patch.object(self.mod, "_KINDS", new_kinds):
            out = self.mod.render_markdown()
        self.assertIn("| kind | name |", out)
        self.assertIn("douglas_hofstadter", out)
        self.assertIn("DAW", out)

    def test_recent_filter(self) -> None:
        from mlxs.train.graph import _read_manifest, _filter_recent
        events = _read_manifest(self.minds_mf)
        # Anything from the last 1 day should include all (we set them ≤100s ago)
        recent = _filter_recent(events, 1.0)
        self.assertEqual(len(recent), 3)
        # 0 days = exclude all
        recent = _filter_recent(events, 1e-9)
        self.assertEqual(len(recent), 0)


# ─── shuffle (analysis only) ──────────────────────────────────────────────

class ShuffleAnalysisTests(unittest.TestCase):
    def test_words_tokenization(self) -> None:
        from mlxs.train.shuffle import _words
        w = _words("Hello, world! It's a strange-loop morning.")
        self.assertIn("hello", w)
        self.assertIn("world", w)
        self.assertIn("strange-loop", w)

    def test_ngrams_basic(self) -> None:
        from mlxs.train.shuffle import _ngrams
        ngs = _ngrams(["a", "b", "c", "d"], 2)
        self.assertEqual(ngs, ["a b", "b c", "c d"])

    def test_analyze_responses(self) -> None:
        from mlxs.train.shuffle import analyze_responses
        records = [
            {"name": "a", "response": "the loop closes the loop closes"},
            {"name": "b", "response": "the loop is the strange shape"},
            {"name": "c", "response": "uniqueA uniqueA the loop"},
        ]
        out = analyze_responses(records, n_for_consensus=2, ngram=2)
        self.assertEqual(out["n_minds"], 3)
        self.assertGreater(out["len_max"], out["len_min"])
        # "the loop" appears in all three → consensus
        consensus_strings = [s for s, _ in out["consensus"]]
        self.assertIn("the loop", consensus_strings)
        # uniqueA-only words are flagged for mind 'c'
        self.assertIn("uniquea uniquea", out["unique_per_mind"]["c"])

    def test_render_analysis_md_renders(self) -> None:
        from mlxs.train.shuffle import analyze_responses, render_analysis_md
        records = [
            {"name": "a", "response": "loop loop loop"},
            {"name": "b", "response": "loop fugue"},
        ]
        summary = analyze_responses(records, n_for_consensus=2, ngram=1)
        md = render_analysis_md("test prompt", summary)
        self.assertIn("test prompt", md)
        self.assertIn("minds: 2", md)


# ─── converse ─────────────────────────────────────────────────────────────

class ConverseTests(unittest.TestCase):
    """The converse function is mostly a coordination shell. Test the help-render
    path and the module imports — the interactive run requires a model."""

    def test_module_imports(self) -> None:
        from mlxs.train import converse  # noqa
        self.assertTrue(callable(converse._cmd_train_converse))

    def test_help_returns_zero(self) -> None:
        import contextlib, io
        from mlxs.train.converse import _cmd_train_converse
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_converse(["--help"])
        self.assertEqual(rc, 0)


# ─── heads (CLI plumbing only — no model) ─────────────────────────────────

class HeadsCLITests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        import contextlib, io
        from mlxs.train.heads import _cmd_train_heads
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_heads(["--help"])
        self.assertEqual(rc, 0)

    def test_status_runs_with_no_heads(self) -> None:
        # _print_status reads _HEADS_ROOT; it should not crash if empty.
        import contextlib, io
        from mlxs.train.heads import _cmd_train_heads
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_heads(["--status"])
        self.assertEqual(rc, 0)
