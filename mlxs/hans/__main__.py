"""Allow `python -m mlxs.hans` to launch the TUI."""

from .app import run

if __name__ == "__main__":
    raise SystemExit(run())
