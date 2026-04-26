"""Entrypoint for `python -m mlxs.train.tests`."""
from .runner import run_all
import sys
sys.exit(run_all())
