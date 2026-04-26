"""Registry, instantiation, and contract tests for every method."""
from __future__ import annotations

import unittest


class MethodRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        from mlxs.train.methods import list_methods, get_method, has_method, aliases
        self.list_methods = list_methods
        self.get_method = get_method
        self.has_method = has_method
        self.aliases = aliases()

    def test_at_least_16_registered(self) -> None:
        ms = self.list_methods()
        self.assertGreaterEqual(len(ms), 16, f"expected ≥16 methods, got {len(ms)}")

    def test_no_duplicate_names(self) -> None:
        names = [m.name for m in self.list_methods()]
        self.assertEqual(len(names), len(set(names)),
                         f"duplicate method names: {names}")

    def test_all_have_required_attrs(self) -> None:
        for m in self.list_methods():
            self.assertTrue(hasattr(m, "name"), f"{m} missing .name")
            self.assertTrue(hasattr(m, "description"), f"{m.name} missing .description")
            self.assertTrue(hasattr(m, "status"), f"{m.name} missing .status")
            self.assertIn(m.status, ("working", "stub", "experimental"),
                          f"{m.name}.status = {m.status!r}")
            self.assertIsInstance(m.hp, dict, f"{m.name}.hp not a dict")

    def test_apply_signature_callable(self) -> None:
        for m in self.list_methods():
            self.assertTrue(callable(getattr(m, "apply", None)),
                            f"{m.name}.apply not callable")

    def test_aliases_resolve(self) -> None:
        for short, full in self.aliases.items():
            self.assertTrue(self.has_method(short),
                            f"alias {short} → {full} not resolvable")
            self.assertEqual(self.get_method(short).name, full)

    def test_describe_hp_runs(self) -> None:
        for m in self.list_methods():
            s = m.describe_hp()
            self.assertIsInstance(s, str)

    def test_configure_ignores_none_and_unknown(self) -> None:
        for m in self.list_methods():
            before = dict(m.hp)
            m.configure(unknown_flag=42)  # unknown
            m.configure(**{k: None for k in m.hp})  # None values
            self.assertEqual(m.hp, before, f"{m.name} mutated by ignored args")


class WorkingMethodCount(unittest.TestCase):
    def test_at_least_15_working(self) -> None:
        from mlxs.train.methods import working_methods
        n = len(working_methods())
        self.assertGreaterEqual(n, 15, f"expected ≥15 working methods, got {n}")
