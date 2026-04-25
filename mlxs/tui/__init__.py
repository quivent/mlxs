"""Live status dashboard — `mlx tui`.

Public API is `run(interval=2)`. Internal modules:

  core.py     — TuiConfig, Snapshot, colors, shared helpers
  markdown.py — glow shell-out + ANSI → curses color bridge
  sidebar.py  — sidebar data + navigation
  panels.py   — all right-side panels (servers, memory, tasks, docs, contexts)
  chat.py     — embedded HTTP chat pane
  serve.py    — serve-in-background launcher
  capture.py  — inline sidebar-capture buffer
  main.py     — event loop + render + run()

main.py holds the run loop, panels, and the Snapshot / TuiConfig models.
Future work can lift the panel drawers out of main.py into a `panels.py`
or `panels/` subpackage; they were left in to keep this first split
lightweight.
"""
from .main import run, TuiConfig, Snapshot  # noqa: F401

__all__ = ["run", "TuiConfig", "Snapshot"]
