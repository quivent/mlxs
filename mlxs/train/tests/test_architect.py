"""Tests for the architect agent — pure parsers + read-only probes."""
from __future__ import annotations

import contextlib
import io
import unittest


class ParseActionTests(unittest.TestCase):
    def test_done(self) -> None:
        from mlxs.train.architect import parse_action
        verb, params, done = parse_action("we're good. <done/>")
        self.assertTrue(done)
        self.assertIsNone(verb)

    def test_cores(self) -> None:
        from mlxs.train.architect import parse_action
        verb, _, _ = parse_action("let me check. <cores/>")
        self.assertEqual(verb, "cores")

    def test_memory(self) -> None:
        from mlxs.train.architect import parse_action
        verb, _, _ = parse_action("<memory/>")
        self.assertEqual(verb, "memory")

    def test_list_models(self) -> None:
        from mlxs.train.architect import parse_action
        verb, _, _ = parse_action("<list-models/>")
        self.assertEqual(verb, "list-models")

    def test_gc(self) -> None:
        from mlxs.train.architect import parse_action
        verb, _, _ = parse_action("free up some space. <gc/>")
        self.assertEqual(verb, "gc")

    def test_inspect_model(self) -> None:
        from mlxs.train.architect import parse_action
        verb, params, _ = parse_action("<inspect-model>llama-tiny</inspect-model>")
        self.assertEqual(verb, "inspect-model")
        self.assertEqual(params["alias"], "llama-tiny")

    def test_inspect_layer(self) -> None:
        from mlxs.train.architect import parse_action
        verb, params, _ = parse_action("<inspect-layer>llama-tiny 0</inspect-layer>")
        self.assertEqual(verb, "inspect-layer")
        self.assertEqual(params["alias"], "llama-tiny")
        self.assertEqual(params["index"], "0")

    def test_inspect_tensor(self) -> None:
        from mlxs.train.architect import parse_action
        verb, params, _ = parse_action(
            "<inspect-tensor>llama-tiny model.layers.0.self_attn.q_proj.weight</inspect-tensor>"
        )
        self.assertEqual(verb, "inspect-tensor")
        self.assertEqual(params["alias"], "llama-tiny")
        self.assertEqual(params["key"], "model.layers.0.self_attn.q_proj.weight")

    def test_set_device(self) -> None:
        from mlxs.train.architect import parse_action
        verb, params, _ = parse_action("<set-device>cpu</set-device>")
        self.assertEqual(verb, "set-device")
        self.assertEqual(params["device"], "cpu")

    def test_set_cache_limit(self) -> None:
        from mlxs.train.architect import parse_action
        verb, params, _ = parse_action("<set-cache-limit>1G</set-cache-limit>")
        self.assertEqual(verb, "set-cache-limit")
        self.assertEqual(params["bytes"], "1G")

    def test_benchmark(self) -> None:
        from mlxs.train.architect import parse_action
        verb, params, _ = parse_action("<benchmark>llama-tiny</benchmark>")
        self.assertEqual(verb, "benchmark")
        self.assertEqual(params["alias"], "llama-tiny")

    def test_no_action(self) -> None:
        from mlxs.train.architect import parse_action
        verb, _, done = parse_action("just thinking")
        self.assertIsNone(verb)
        self.assertFalse(done)


class HumanBytesTests(unittest.TestCase):
    def test_zero(self) -> None:
        from mlxs.train.architect import _human_bytes
        self.assertEqual(_human_bytes(0), "0.0 B")

    def test_kib(self) -> None:
        from mlxs.train.architect import _human_bytes
        self.assertIn("KiB", _human_bytes(2048))

    def test_gib(self) -> None:
        from mlxs.train.architect import _human_bytes
        out = _human_bytes(2 * 1024 * 1024 * 1024)
        self.assertIn("GiB", out)


class ExecuteActionTests(unittest.TestCase):
    """Read-only probes — these must never raise, even on weird hardware."""

    def test_cores_runs(self) -> None:
        from mlxs.train.architect import execute_action
        out, reward = execute_action("cores", {})
        self.assertEqual(reward, 0.0)
        self.assertIsInstance(out, str)
        # On any platform, at least 'platform' should appear
        self.assertIn("platform", out)

    def test_memory_runs(self) -> None:
        from mlxs.train.architect import execute_action
        out, reward = execute_action("memory", {})
        self.assertEqual(reward, 0.0)
        self.assertIsInstance(out, str)

    def test_list_models_returns_text(self) -> None:
        from mlxs.train.architect import execute_action
        out, reward = execute_action("list-models", {})
        self.assertEqual(reward, 0.0)
        self.assertIsInstance(out, str)

    def test_set_device_invalid(self) -> None:
        from mlxs.train.architect import execute_action
        out, _ = execute_action("set-device", {"device": "tpu"})
        self.assertIn("REJECTED", out)

    def test_set_cache_limit_invalid(self) -> None:
        from mlxs.train.architect import execute_action
        out, _ = execute_action("set-cache-limit", {"bytes": "not-a-number"})
        self.assertIn("REJECTED", out)

    def test_set_cache_limit_with_suffix(self) -> None:
        from mlxs.train.architect import execute_action
        out, _ = execute_action("set-cache-limit", {"bytes": "256M"})
        # Either it succeeds (returns formatted text) or REJECTED (no API).
        # Both are non-raising — that's the contract.
        self.assertIsInstance(out, str)

    def test_inspect_model_unknown_alias(self) -> None:
        from mlxs.train.architect import execute_action
        out, _ = execute_action("inspect-model", {"alias": "definitely-not-a-real-alias"})
        self.assertIn("UNKNOWN", out)

    def test_inspect_model_missing_alias(self) -> None:
        from mlxs.train.architect import execute_action
        out, _ = execute_action("inspect-model", {"alias": ""})
        self.assertIn("REJECTED", out)

    def test_inspect_layer_unknown_alias(self) -> None:
        from mlxs.train.architect import execute_action
        out, _ = execute_action(
            "inspect-layer", {"alias": "nope", "index": "0"},
        )
        # alias resolution is checked before cache; this branch returns UNKNOWN
        self.assertTrue("UNKNOWN" in out or "NOT CACHED" in out)

    def test_inspect_layer_bad_index(self) -> None:
        from mlxs.train.architect import execute_action
        out, _ = execute_action(
            "inspect-layer", {"alias": "llama-tiny", "index": "abc"},
        )
        self.assertIn("REJECTED", out)

    def test_inspect_tensor_missing_args(self) -> None:
        from mlxs.train.architect import execute_action
        out, _ = execute_action(
            "inspect-tensor", {"alias": "", "key": ""},
        )
        self.assertIn("REJECTED", out)

    def test_benchmark_missing_alias(self) -> None:
        from mlxs.train.architect import execute_action
        out, reward = execute_action("benchmark", {"alias": ""})
        self.assertIn("REJECTED", out)
        self.assertEqual(reward, 0.0)

    def test_benchmark_unknown_alias(self) -> None:
        from mlxs.train.architect import execute_action
        out, reward = execute_action("benchmark", {"alias": "ghost-model"})
        self.assertIn("UNKNOWN", out)
        self.assertEqual(reward, 0.0)

    def test_unknown_verb(self) -> None:
        from mlxs.train.architect import execute_action
        out, _ = execute_action("levitate", {})
        self.assertIn("UNKNOWN", out)


class ArchitectCLITests(unittest.TestCase):
    def test_help_returns_zero(self) -> None:
        from mlxs.train.architect import _cmd_train_architect
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_architect(["--help"]), 0)

    def test_no_prompt_errors(self) -> None:
        from mlxs.train.architect import _cmd_train_architect
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            rc = _cmd_train_architect([])
        self.assertNotEqual(rc, 0)

    def test_direct_cores_returns_zero(self) -> None:
        from mlxs.train.architect import _cmd_train_architect
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_architect(["--cores"])
        self.assertEqual(rc, 0)

    def test_direct_memory_returns_zero(self) -> None:
        from mlxs.train.architect import _cmd_train_architect
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_architect(["--memory"])
        self.assertEqual(rc, 0)

    def test_direct_list_models_returns_zero(self) -> None:
        from mlxs.train.architect import _cmd_train_architect
        with contextlib.redirect_stdout(io.StringIO()):
            rc = _cmd_train_architect(["--list-models"])
        self.assertEqual(rc, 0)

    def test_alias_routes(self) -> None:
        from mlxs.cli import _TRAIN_SUB_ALIASES
        self.assertEqual(_TRAIN_SUB_ALIASES["arch"], "architect")
        self.assertEqual(_TRAIN_SUB_ALIASES["ar"], "architect")
