"""Tests for synthetic method, awareness, and aware CLI."""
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


# ─── Synthetic method ─────────────────────────────────────────────────────

class SyntheticTests(unittest.TestCase):
    def test_registered(self) -> None:
        from mlxs.train.methods import has_method, get_method
        self.assertTrue(has_method("synthetic"))
        self.assertTrue(has_method("syn"))
        self.assertEqual(get_method("synth").name, "synthetic")

    def test_axis_options_all_present(self) -> None:
        from mlxs.train.methods.synthetic import axis_options
        ax = axis_options()
        self.assertIn("source", ax)
        self.assertIn("transform", ax)
        self.assertIn("gate", ax)
        self.assertIn("granularity", ax)
        self.assertIn("apply_rule", ax)
        self.assertIn("projections", ax)
        self.assertIn("layer_band", ax)

    def test_categorical_space_size(self) -> None:
        from mlxs.train.methods.synthetic import n_categorical_points
        n = n_categorical_points()
        self.assertGreater(n, 100_000)  # 7×6×5×3×4×8×8 = 161,280

    def test_invalid_axis_value_skipped(self) -> None:
        from mlxs.train.methods.synthetic import SyntheticMethod
        m = SyntheticMethod()
        m.hp["source"] = "made-up"
        class _S:
            cache = ["x"]
            metacog_n = 0
            entropies = []
            confidences = []
            response_text = "x"
        result = m.apply(session=None, signals=_S())
        self.assertFalse(result["applied"])
        self.assertIn("source", result["skipped_reason"])

    def test_random_config_returns_valid_axes(self) -> None:
        import random
        from mlxs.train.methods.synthetic import random_synthetic_config, axis_options
        rng = random.Random(0)
        cfg = random_synthetic_config(rng)
        ax = axis_options()
        for axis, opts in ax.items():
            self.assertIn(cfg[axis], opts)
        self.assertGreater(cfg["lr"], 0)
        self.assertLess(cfg["lr"], 1.0)

    def test_transform_functions(self) -> None:
        import numpy as np
        from mlxs.train.methods.synthetic import _apply_transform
        x = np.array([0.5, -0.3, 0.0, 0.001])
        # identity
        np.testing.assert_array_equal(
            _apply_transform(x, "identity", threshold=0, sharpness=1), x)
        # threshold
        out = _apply_transform(x, "threshold", threshold=0.1, sharpness=1)
        self.assertEqual(out[3], 0.0)  # below threshold zeroed
        self.assertNotEqual(out[0], 0.0)
        # sign
        out = _apply_transform(x, "sign", threshold=0, sharpness=1)
        np.testing.assert_array_equal(out, [1, -1, 0, 1])

    def test_gate_metacog_ge(self) -> None:
        from mlxs.train.methods.synthetic import _gate_open
        class _S:
            metacog_n = 3
            entropies = []
            confidences = []
            response_text = ""
        ok, _ = _gate_open("metacog_ge", _S(), metacog_min=2,
                           entropy_min=0, confidence_max=1)
        self.assertTrue(ok)
        ok, _ = _gate_open("metacog_ge", _S(), metacog_min=5,
                           entropy_min=0, confidence_max=1)
        self.assertFalse(ok)

    def test_projection_set_subsets(self) -> None:
        from mlxs.train.methods.synthetic import _projection_set
        self.assertEqual(_projection_set("q_only"), {"q_proj"})
        self.assertEqual(_projection_set("qk"), {"q_proj", "k_proj"})
        self.assertEqual(len(_projection_set("all")), 4)


# ─── Awareness ────────────────────────────────────────────────────────────

class AwarenessTests(unittest.TestCase):
    def setUp(self) -> None:
        from mlxs.train import awareness
        self.aware = awareness
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-aware-")
        self.root = Path(self._td.name)
        self._patches = [patch.object(awareness, "_AWARE_ROOT", self.root)]
        for p in self._patches:
            p.start()

    def tearDown(self) -> None:
        for p in self._patches:
            p.stop()
        self._td.cleanup()

    def test_memory_state_returns_dict(self) -> None:
        out = self.aware.memory_state()
        self.assertIsInstance(out, dict)

    def test_estimate_model_bytes_known(self) -> None:
        n = self.aware.estimate_model_bytes("llama-tiny")
        self.assertGreater(n, 1_000_000_000)  # > 1 GB

    def test_can_load_returns_tuple(self) -> None:
        ok, reason = self.aware.can_load_safely("llama-tiny")
        self.assertIsInstance(ok, bool)
        self.assertIsInstance(reason, str)

    def test_pid_alive_for_self(self) -> None:
        self.assertTrue(self.aware._is_pid_alive(os.getpid()))

    def test_pid_alive_for_zero(self) -> None:
        self.assertFalse(self.aware._is_pid_alive(0))

    def test_heartbeat_write_and_read(self) -> None:
        hb = self.aware.Heartbeat(session_id="abc123", role="auto", model="llama-tiny")
        hb.write()
        actives = self.aware.list_active()
        self.assertEqual(len(actives), 1)
        self.assertEqual(actives[0]["session_id"], "abc123")
        self.assertEqual(actives[0]["role"], "auto")

    def test_heartbeat_complete_marks_done(self) -> None:
        hb = self.aware.Heartbeat(session_id="abc", role="auto")
        hb.write()
        hb.complete("completed")
        # Now NOT in list_active
        actives = self.aware.list_active()
        self.assertEqual(len(actives), 0)
        # But still in list_all
        all_items = self.aware.list_all()
        self.assertEqual(len(all_items), 1)
        self.assertEqual(all_items[0]["status"], "completed")

    def test_cleanup_stale_removes_dead_pids(self) -> None:
        # Write a heartbeat with a bogus PID + status=running + stale ts
        sid = "stale-test"
        path = self.root / f"{sid}.json"
        self.root.mkdir(exist_ok=True)
        path.write_text(json.dumps({
            "session_id": sid, "role": "auto", "pid": 999_999_999,
            "started_at": time.time() - 600, "last_heartbeat": time.time() - 600,
            "status": "running", "current": {}, "memory": {},
        }))
        n, removed = self.aware.cleanup_stale()
        self.assertGreaterEqual(n, 1)
        self.assertFalse(path.exists())

    def test_conflict_check_finds_role_match(self) -> None:
        hb = self.aware.Heartbeat(session_id="x", role="auto", model="x",
                                   current={"target": "alpha"})
        hb.write()
        out = self.aware.conflict_check("auto")
        self.assertEqual(len(out), 1)
        out = self.aware.conflict_check("auto", target="alpha")
        self.assertEqual(len(out), 1)
        out = self.aware.conflict_check("auto", target="other")
        self.assertEqual(len(out), 0)


# ─── aware CLI ────────────────────────────────────────────────────────────

class AwareCLITests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.aware import _cmd_train_aware
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_aware(["--help"]), 0)

    def test_basic_render_does_not_crash(self) -> None:
        from mlxs.train.aware import _cmd_train_aware
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_aware([])
        self.assertEqual(rc, 0)

    def test_can_load_renders(self) -> None:
        from mlxs.train.aware import _cmd_train_aware
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_aware(["--can-load", "llama-tiny"])
        # Returns 0 or 1 depending on actual memory; just verify it ran
        self.assertIn(rc, (0, 1))

    def test_cleanup_no_args_renders(self) -> None:
        from mlxs.train.aware import _cmd_train_aware
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_aware(["--cleanup"])
        self.assertEqual(rc, 0)
