"""Eval, bench, report — fabricated data, no model."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path


class EvalProbeTests(unittest.TestCase):
    def test_probes_have_required_groups(self) -> None:
        from mlxs.train.eval import PROBES
        groups = {p.group for p in PROBES}
        self.assertIn("factual", groups)
        self.assertIn("synthesis", groups)
        self.assertIn("non_knowing", groups)

    def test_factual_probes_have_expected_substrings(self) -> None:
        from mlxs.train.eval import PROBES
        for p in PROBES:
            if p.group == "factual":
                self.assertTrue(p.expected, f"{p.name} has no expected substring")

    def test_summarize_basic(self) -> None:
        from mlxs.train.eval import ProbeResult, summarize
        results = [
            ProbeResult("a", "factual", "?", "answer", 0.1, True),
            ProbeResult("b", "factual", "?", "wrong", 0.1, False),
            ProbeResult("c", "synthesis", "?", "stuff", 0.1, True),
        ]
        s = summarize(results)
        self.assertEqual(s["overall"]["n"], 3)
        self.assertEqual(s["overall"]["pass"], 2)
        self.assertAlmostEqual(s["overall"]["rate"], 2 / 3)
        self.assertEqual(s["by_group"]["factual"], {"n": 2, "pass": 1})


class BenchTests(unittest.TestCase):
    def test_render_sweep_empty(self) -> None:
        from mlxs.train.bench import render_sweep
        out = render_sweep([])
        self.assertIsInstance(out, str)

    def test_render_sweep_with_results(self) -> None:
        from mlxs.train.bench import SweepResult, render_sweep
        results = [
            SweepResult("lr", 1e-4, True, None, 1.2e-3, [], {"loss": 1.5}),
            SweepResult("lr", 1e-3, False, "blew up", 0.0, [], {}),
        ]
        out = render_sweep(results)
        self.assertIn("0.0001", out)
        self.assertIn("0.001", out)


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="mlxs-test-report-")
        self.run_dir = Path(self._td.name) / "2026-04-25_12-00-00"
        self.run_dir.mkdir(parents=True)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _seed_run(self) -> None:
        # adapter_config.json
        (self.run_dir / "adapter_config.json").write_text(json.dumps({
            "model": "mlx-community/Llama-3.2-1B-Instruct-4bit",
            "model_alias": "llama-tiny",
            "num_layers": 16,
            "n_total_layers": 16,
            "lora_parameters": {"rank": 32, "scale": 20.0, "dropout": 0.0},
        }))
        # turn sidecars + history.jsonl
        base_ts = time.time() - 600
        for i in range(1, 4):
            rec = {
                "turn": i, "ts": base_ts + i * 30,
                "prompt": f"q{i}", "response_text": "answer",
                "n_response_tokens": 30, "elapsed_s": 1.0, "tps": 30.0,
                "metacog_n": i, "metacog_hits": [],
                "method": "wave" if i % 2 else "gradient_lora",
                "method_hp": {"lr": 1e-4},
                "applied": True, "skipped_reason": None,
                "total_delta": float(i) * 1e-4,
                "per_layer_delta": [1e-5 * (i + j) for j in range(16)],
                "lora_layer_indices": list(range(16)),
                "extra": {"loss": 2.0 - 0.1 * i},
            }
            (self.run_dir / f"turn_{i:03d}.json").write_text(json.dumps(rec))
            with (self.run_dir / "history.jsonl").open("a") as fh:
                fh.write(json.dumps({k: rec[k] for k in
                                      ("turn", "ts", "method", "total_delta",
                                       "n_response_tokens", "metacog_n", "elapsed_s")}) + "\n")
        (self.run_dir / "adapter.safetensors").write_bytes(b"X" * 1024)

    def test_render_run_report(self) -> None:
        from mlxs.train.report import render_run_report
        self._seed_run()
        out = render_run_report(self.run_dir)
        # Sections we expect
        self.assertIn("EXPERIMENT REPORT", out)
        self.assertIn("METHODS USED", out)
        self.assertIn("TRAJECTORY", out)
        self.assertIn("PER-LAYER CUMULATIVE ACTIVITY", out)
        self.assertIn("DISCUSSION", out)
        self.assertIn("ARTIFACTS", out)
        self.assertIn("llama-tiny", out)
        # Methods used appears
        self.assertIn("wave", out)
        self.assertIn("gradient_lora", out)

    def test_render_diff_report(self) -> None:
        from mlxs.train.report import render_diff_report
        self._seed_run()
        out = render_diff_report(self.run_dir, self.run_dir)  # diff vs self
        self.assertIn("COMPARISON", out)

    def test_find_latest_run_no_crash(self) -> None:
        from mlxs.train.report import find_latest_run
        # Should not crash even if root doesn't exist
        result = find_latest_run()
        self.assertTrue(result is None or hasattr(result, "exists"))
