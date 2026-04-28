"""mlx hans — Claude Code-styled placeholder TUI built on textual.

This module ships a high-fidelity visual reproduction of Claude Code's
terminal interface. Functionality is intentionally a placeholder: the
emphasis is on the design — palette, spacing, dividers, role indicators,
slash-command palette, and the thinking spinner.

Entry point: `mlx hans` (or `mlx Hans`).
"""

from .app import HansApp, run

__all__ = ["HansApp", "run"]
