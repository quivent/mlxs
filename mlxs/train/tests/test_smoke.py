"""End-to-end import smoke — every module the suite ships must load."""
from __future__ import annotations

import unittest


class ImportSmokeTests(unittest.TestCase):
    def test_top_level_modules(self) -> None:
        import mlxs.train  # noqa
        from mlxs.train import (
            cli, repl, generate, signals, deltas, snapshot, hooks,
            session, eval as eval_mod, bench, batch, presets,
            checkpoints, plot, report, minds, operator, inhabit,
            heads, converse, graph, shuffle,
            evaluate, merge, cycle, serve, watch,
            spec, diff, observatory, status,
            auto, learnings, teach, eval_modes,
            propagate_grid, pipeline,
            awareness, aware,
            _banner, scan, corpus,
            db, mind, cmd_mind, drive, tree, docs, ask, code, architect,
        )

    def test_all_methods_module(self) -> None:
        from mlxs.train.methods import (
            base, noop, wave, momentum_wave, zone_targeted,
            firing_threshold, hebbian_kv, replay_buffer,
            gradient_lora, mirror_descent, dpo_pair,
            residual_align, logit_lens_align,
            echo_amplify, contrast_pair, entropy_gate,
            socratic_marker,
        )
        # Each must define a class subclass of Method
        from mlxs.train.methods.base import Method
        for mod in (noop, wave, momentum_wave, zone_targeted,
                    firing_threshold, hebbian_kv, replay_buffer,
                    gradient_lora, mirror_descent, dpo_pair,
                    residual_align, logit_lens_align,
                    echo_amplify, contrast_pair, entropy_gate,
                    socratic_marker):
            classes = [v for v in vars(mod).values()
                       if isinstance(v, type) and issubclass(v, Method) and v is not Method]
            self.assertTrue(classes, f"{mod.__name__} has no Method subclass")

    def test_cli_entries_callable(self) -> None:
        from mlxs.train.cli import _cmd_train_live, _cmd_train_report
        from mlxs.train.minds import _cmd_train_minds
        from mlxs.train.operator import _cmd_train_operator
        from mlxs.train.inhabit import _cmd_train_inhabit, _cmd_train_compare, _cmd_train_choir
        from mlxs.train.heads import _cmd_train_heads
        from mlxs.train.converse import _cmd_train_converse
        from mlxs.train.graph import _cmd_train_graph
        from mlxs.train.shuffle import _cmd_train_shuffle
        from mlxs.train.evaluate import _cmd_train_evaluate
        from mlxs.train.merge import _cmd_train_merge
        from mlxs.train.cycle import _cmd_train_cycle
        from mlxs.train.serve import _cmd_train_serve
        from mlxs.train.watch import _cmd_train_watch
        from mlxs.train.spec import _cmd_train_spec
        from mlxs.train.diff import _cmd_train_diff
        from mlxs.train.observatory import _cmd_train_observatory
        from mlxs.train.status import _cmd_train_status
        for fn in (_cmd_train_live, _cmd_train_report,
                   _cmd_train_minds, _cmd_train_operator,
                   _cmd_train_inhabit, _cmd_train_compare, _cmd_train_choir,
                   _cmd_train_heads, _cmd_train_converse, _cmd_train_graph,
                   _cmd_train_shuffle, _cmd_train_evaluate, _cmd_train_merge,
                   _cmd_train_cycle, _cmd_train_serve, _cmd_train_watch,
                   _cmd_train_spec, _cmd_train_diff, _cmd_train_observatory,
                   _cmd_train_status):
            self.assertTrue(callable(fn))

    def test_help_renders_without_loading_model(self) -> None:
        # Running --help must not require mlx-lm or mlx_lm.tuner. We swallow
        # stdout so the help screens don't pollute the test runner output.
        import contextlib, io
        from mlxs.train.cli import _cmd_train_live, _cmd_train_report
        from mlxs.train.minds import _cmd_train_minds
        from mlxs.train.operator import _cmd_train_operator
        from mlxs.train.inhabit import _cmd_train_inhabit, _cmd_train_compare, _cmd_train_choir
        for fn in (_cmd_train_live, _cmd_train_report,
                   _cmd_train_minds, _cmd_train_operator,
                   _cmd_train_inhabit, _cmd_train_compare, _cmd_train_choir):
            with contextlib.redirect_stdout(io.StringIO()):
                rc = fn(["--help"])
            self.assertEqual(rc, 0, f"{fn.__name__}('--help') returned {rc}")
