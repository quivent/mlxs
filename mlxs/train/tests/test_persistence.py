"""Presets and checkpoints — temp-dir round-trips."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path


class PresetTests(unittest.TestCase):
    def setUp(self) -> None:
        from mlxs.train import presets
        self.presets = presets
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-presets-")
        self.path = Path(self._td.name) / "presets.json"

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_save_load_roundtrip(self) -> None:
        hp = {"lr": 1e-4, "alpha": 1.0, "apply_mode": "relative"}
        self.presets.save_preset("wave", "conservative", hp, path=self.path)
        loaded = self.presets.load_preset("wave", "conservative", path=self.path)
        self.assertEqual(loaded, hp)

    def test_load_missing_returns_none(self) -> None:
        out = self.presets.load_preset("wave", "nonexistent", path=self.path)
        self.assertIsNone(out)

    def test_list_presets(self) -> None:
        self.presets.save_preset("wave", "a", {"lr": 1}, path=self.path)
        self.presets.save_preset("wave", "b", {"lr": 2}, path=self.path)
        self.presets.save_preset("gradient_lora", "x", {"lr": 3}, path=self.path)
        listing = self.presets.list_presets(path=self.path)
        self.assertIn("wave", listing)
        self.assertIn("gradient_lora", listing)
        self.assertCountEqual(listing["wave"], ["a", "b"])

    def test_delete(self) -> None:
        self.presets.save_preset("wave", "doomed", {"lr": 1}, path=self.path)
        self.assertTrue(self.presets.delete_preset("wave", "doomed", path=self.path))
        self.assertIsNone(self.presets.load_preset("wave", "doomed", path=self.path))
        self.assertFalse(self.presets.delete_preset("wave", "doomed", path=self.path))


class CheckpointTests(unittest.TestCase):
    """Smoke-tests that don't need a real model — just exercise the I/O paths."""

    def test_list_returns_list(self) -> None:
        from mlxs.train import checkpoints
        out = checkpoints.list_checkpoints()
        self.assertIsInstance(out, list)
