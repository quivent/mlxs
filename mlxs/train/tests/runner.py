"""Test runner. unittest discovery + a tight summary line at the end."""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path


def run_all(*, verbosity: int = 2, pattern: str = "test_*.py") -> int:
    here = Path(__file__).parent
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(here), pattern=pattern, top_level_dir=str(here.parent.parent.parent))

    t0 = time.time()
    runner = unittest.TextTestRunner(
        stream=sys.stderr, verbosity=verbosity, failfast=False, buffer=False,
    )
    result = runner.run(suite)
    elapsed = time.time() - t0

    n_tests = result.testsRun
    n_fail = len(result.failures)
    n_err = len(result.errors)
    n_skip = len(result.skipped)
    n_pass = n_tests - n_fail - n_err - n_skip

    print(file=sys.stderr)
    print("─" * 60, file=sys.stderr)
    print(
        f"  ran {n_tests} tests in {elapsed:.2f}s  ·  "
        f"pass {n_pass}  fail {n_fail}  err {n_err}  skip {n_skip}",
        file=sys.stderr,
    )
    return 0 if (n_fail == 0 and n_err == 0) else 1


if __name__ == "__main__":
    sys.exit(run_all())
