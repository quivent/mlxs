"""mlxs.heal — self-healing subsystem.

The body model: every daemon is a Cell. The mesh watches itself.
Catastrophic-failure escalation flows outward: cell → peers → sentinel
→ principal.

Components:
  cell          base class for self-healing daemons (mlxs.cell)
  heal.mend     Llama-driven diagnoser cell
  heal.sentinel POSIX-shell outside layer (mlxs/heal/sentinel.sh)
"""
