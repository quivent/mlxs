"""Tests for spec, diff, observatory, status, heads-demo."""
from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch


# ─── spec ─────────────────────────────────────────────────────────────────

class SpecTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.spec import _cmd_train_spec
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_spec(["--help"]), 0)

    def test_print_mode_does_not_exec(self) -> None:
        from mlxs.train import spec
        with tempfile.TemporaryDirectory() as td:
            adapter = Path(td) / "adapter.safetensors"
            adapter.write_bytes(b"fake")
            cfg = adapter.parent / "adapter_config.json"
            cfg.write_text(json.dumps({"model_alias": "llama-tiny",
                                       "model": "mlx-community/Llama-3.2-1B-Instruct-4bit"}))
            with contextlib.redirect_stdout(io.StringIO()):
                rc = spec._cmd_train_spec(["--draft", str(adapter), "--print"])
            self.assertEqual(rc, 0)

    def test_build_fuse_cmd_shape(self) -> None:
        from mlxs.train.spec import _build_fuse_cmd
        cmd = _build_fuse_cmd(model="X", adapter_dir=Path("/a"), save_path=Path("/b"))
        self.assertIn("--adapter-path", cmd)
        self.assertIn("/a", cmd)
        self.assertIn("/b", cmd)
        self.assertIn("--dequantize", cmd)


# ─── diff ─────────────────────────────────────────────────────────────────

class DiffTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.diff import _cmd_train_diff
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_diff(["--help"]), 0)

    def test_diff_breakdown_basic(self) -> None:
        import mlx.core as mx
        from mlxs.train.diff import diff_breakdown
        # Build two fake "adapters" with one matching key
        a = {
            "model.layers.0.self_attn.q_proj.lora_a": mx.array([1.0, 2.0]),
            "model.layers.0.self_attn.q_proj.lora_b": mx.array([0.0, 0.0]),
        }
        b = {
            "model.layers.0.self_attn.q_proj.lora_a": mx.array([0.0, 0.0]),
            "model.layers.0.self_attn.q_proj.lora_b": mx.array([0.0, 0.0]),
        }
        diff = diff_breakdown(a, b)
        self.assertIn((0, "q_proj", "a"), diff)
        self.assertAlmostEqual(diff[(0, "q_proj", "a")], 3.0)
        self.assertEqual(diff[(0, "q_proj", "b")], 0.0)

    def test_diff_breakdown_skips_shape_mismatch(self) -> None:
        import mlx.core as mx
        from mlxs.train.diff import diff_breakdown
        a = {"model.layers.0.self_attn.q_proj.lora_a": mx.array([1.0])}
        b = {"model.layers.0.self_attn.q_proj.lora_a": mx.array([1.0, 2.0])}
        diff = diff_breakdown(a, b)
        self.assertEqual(diff, {})

    def test_diff_breakdown_skips_non_lora_keys(self) -> None:
        import mlx.core as mx
        from mlxs.train.diff import diff_breakdown
        a = {"model.layers.0.self_attn.q_proj.weight": mx.array([1.0])}
        b = {"model.layers.0.self_attn.q_proj.weight": mx.array([0.0])}
        diff = diff_breakdown(a, b)
        self.assertEqual(diff, {})


# ─── observatory ──────────────────────────────────────────────────────────

class ObservatoryTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.observatory import _cmd_train_observatory
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_observatory(["--help"]), 0)

    def test_render_state_handles_empty(self) -> None:
        from mlxs.train.observatory import render_state
        empty = {
            "minds_known": [],
            "trained": {"minds": [], "operators": [], "heads": [], "cycles": [], "merged": []},
            "manifests": {"minds": [], "operators": [], "heads": []},
            "eval_reports": [],
            "choirs": [],
            "shuffles": [],
            "converses": [],
        }
        out = render_state(empty)
        self.assertIn("OBSERVATORY", out)
        self.assertIn("ROSTER", out)
        # When no trained minds, the suggestion appears verbatim
        self.assertIn("Train the first 5 minds", out)

    def test_render_state_with_data(self) -> None:
        from mlxs.train.observatory import render_state
        state = {
            "minds_known": ["alpha", "beta", "gamma"],
            "trained": {
                "minds": [
                    {"name": "alpha", "path": "/x", "size": 1, "mtime": time.time()},
                    {"name": "beta", "path": "/y", "size": 1, "mtime": time.time() - 60},
                ],
                "operators": [], "heads": [], "cycles": [], "merged": [],
            },
            "manifests": {
                "minds": [{"name": "alpha", "method": "wave",
                          "model_alias": "llama-tiny", "ts": time.time()}],
                "operators": [], "heads": [],
            },
            "eval_reports": [
                {"name": "alpha", "shift": 0.0123, "_mtime": time.time()},
            ],
            "choirs": [],
            "shuffles": [],
            "converses": [],
        }
        out = render_state(state)
        self.assertIn("alpha", out)
        self.assertIn("beta", out)
        self.assertIn("ROSTER", out)
        self.assertIn("EVALUATE-MIND", out)


# ─── status ───────────────────────────────────────────────────────────────

class StatusTests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.status import _cmd_train_status
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_status(["--help"]), 0)


# ─── heads demo ───────────────────────────────────────────────────────────

class HeadsDemoTests(unittest.TestCase):
    def test_demo_help_returns_zero(self) -> None:
        from mlxs.train.heads import _cmd_train_heads
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_heads(["demo", "--help"]), 0)

    def test_demo_no_heads_returns_nonzero(self) -> None:
        # If no trained heads exist for a model, demo should fail cleanly.
        from mlxs.train.heads import _cmd_heads_demo
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            rc = _cmd_heads_demo(["--model", "nonexistent_model_xyz_abc"])
        self.assertNotEqual(rc, 0)
