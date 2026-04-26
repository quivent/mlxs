"""Self-tests for the train subsuite.

A subsuite that tests the subsuite. The hierarchy doesn't bottom out, of
course — these tests have bugs too, the bugs are diagnosed by the test
of the test, etc. We stop somewhere on purpose.

Run: `mlx train test`  (or `python -m mlxs.train.tests`)

These tests don't load a model — that's seconds-not-minutes, runnable
in CI, and they cover everything except the actual forward-pass paths.
The integration tests that DO load a model live behind `--integration`
and are off by default.
"""
