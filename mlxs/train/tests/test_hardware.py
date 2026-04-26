"""Tests for hardware introspection and surgical port/process awareness."""
from __future__ import annotations

import contextlib
import io
import os
import unittest


class HardwareStateTests(unittest.TestCase):
    def test_returns_dict(self) -> None:
        from mlxs.train.awareness import hardware_state
        out = hardware_state()
        self.assertIsInstance(out, dict)

    def test_has_basic_platform_info(self) -> None:
        from mlxs.train.awareness import hardware_state
        out = hardware_state()
        self.assertIn("platform", out)
        self.assertIn("machine", out)

    def test_no_exceptions_on_repeated_calls(self) -> None:
        from mlxs.train.awareness import hardware_state
        for _ in range(3):
            self.assertIsInstance(hardware_state(), dict)


class PortsAndProcessesTests(unittest.TestCase):
    def test_listening_ports_returns_list(self) -> None:
        from mlxs.train.awareness import listening_ports
        out = listening_ports()
        self.assertIsInstance(out, list)
        for p in out:
            self.assertIn("port", p)
            self.assertIn("pid", p)
            self.assertIsInstance(p["port"], int)
            self.assertIsInstance(p["pid"], int)

    def test_mlx_processes_returns_list(self) -> None:
        from mlxs.train.awareness import mlx_processes
        out = mlx_processes()
        self.assertIsInstance(out, list)
        for p in out:
            self.assertIn("pid", p)
            self.assertIn("args", p)

    def test_is_managed_pid_for_self(self) -> None:
        # Our own PID is not in the registry by default.
        from mlxs.train.awareness import is_managed_pid
        ok, rec = is_managed_pid(os.getpid())
        self.assertFalse(ok)
        self.assertIsNone(rec)


class AwareCLIExtensionsTests(unittest.TestCase):
    def test_hardware_flag(self) -> None:
        from mlxs.train.aware import _cmd_train_aware
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_aware(["--hardware"]), 0)

    def test_ports_flag(self) -> None:
        from mlxs.train.aware import _cmd_train_aware
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_aware(["--ports"]), 0)

    def test_processes_flag(self) -> None:
        from mlxs.train.aware import _cmd_train_aware
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(_cmd_train_aware(["--processes"]), 0)
