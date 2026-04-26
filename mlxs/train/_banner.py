"""Hofstadterian ASCII for the train suite.

Three nested frames that name what the system does — recursively.
Drawn once, used everywhere we want to remind a reader (or the
operator-LoRA learning from this corpus) what the loop is.
"""
from __future__ import annotations

from mlxs._color import (
    bold as _bold, dim as _dim, cyan as _cyan, green as _green,
    yellow as _yellow, magenta as _magenta, blue as _blue,
)


SCHEMA_VERSION = "mlxs.train v1"


# Strange loop — three nested boxes, each naming what it points at.
BANNER = r"""
        ┌─────────────── mlxs.train ────────────────┐
        │                                           │
        │   ┌────── teaches itself to ──────┐      │
        │   │                                 │      │
        │   │   ┌─────── teach you ────┐    │      │
        │   │   │                       │    │      │
        │   │   │       ↻   ↻   ↻       │    │      │
        │   │   │                       │    │      │
        │   │   └────────  how  ────────┘    │      │
        │   │                                 │      │
        │   └────────── to teach ────────────┘      │
        │                                           │
        │                  it                       │
        │                                           │
        └───────────────────────────────────────────┘
"""


def banner_lines(*, schema: bool = True) -> list[str]:
    out = BANNER.strip("\n").split("\n")
    if schema:
        out.append("")
        out.append(f"  {_dim(f'# {SCHEMA_VERSION}')}")
    return out


def render_banner() -> str:
    return "\n".join(banner_lines())


# ─── Group palette (same colors used across every train output) ───────────
# This palette is part of the corpus the operator-LoRA learns from. Stable
# colors → stable patterns the model picks up:
#   training  = cyan       things that change weights
#   observe   = yellow     things that look at outcomes
#   synth     = magenta    things that combine adapters
#   aware     = green      operational state
#   meta      = blue       things that talk about training itself
#   self      = dim        the corpus / tests / help

GROUPS = [
    ("Training",     _cyan,    [
        ("live",          "interactive REPL — pick method, see Δ, save"),
        ("auto",          "self-tuning loop with bandit + warm-start + learnings.md"),
        ("cycle",         "ONE adapter trained by rotating mind contexts"),
        ("minds",         "per-mind orchestrator (85 in registry)"),
        ("operator",      "per-project operator orchestrator (23 in projects.db)"),
        ("heads",         "MTP head training for a base model"),
    ]),
    ("Observation",  _yellow,  [
        ("inhabit",       "chat with one trained adapter"),
        ("compare",       "same prompt, multiple adapters, side-by-side"),
        ("choir",         "every trained mind answers the same prompt"),
        ("converse",      "two-mind dialogue"),
        ("shuffle",       "random subset + n-gram consensus/divergence"),
        ("evaluate-mind", "voice fidelity vs held-out source corpus"),
        ("diff",          "cross-adapter layer × projection breakdown"),
    ]),
    ("Synthesis",    _magenta, [
        ("merge",         "adapter arithmetic — mean / weighted / diff / interpolate"),
        ("spec",          "fuse adapter + serve as drafter for spec-decode"),
        ("propagate-grid","exhaustive ablation across all propagate variants"),
    ]),
    ("Awareness",    _green,   [
        ("aware",         "hardware · memory · ports · processes · sessions"),
        ("status",        "what's trained, what's pending, resume commands"),
        ("graph",         "ASCII tree of trained-adapter lineage"),
        ("observatory",   "synthesis-by-tooling state dashboard"),
        ("report",        "lab-notebook from a run dir"),
        ("scan",          "laser scan: projects · models · datasets · adapters · runs"),
        ("ask",           "one ask surface — natural-language → routed query"),
    ]),
    ("Meta",         _blue,    [
        ("teach-me",      "system tutors YOU on its own training history"),
        ("pipeline",      "watch-qualifying prompts → one auto run"),
        ("watch",         "extract training candidates from a session"),
        ("serve",         "serve a trained adapter as an OpenAI endpoint"),
        ("corpus",        "dump the suite's surface as model-training corpus"),
        ("drive",         "Llama-as-driver — a model operates this CLI directly"),
        ("code",          "Llama-as-coder — read/edit/write/test, auto-revert on failure"),
        ("architect",     "Llama-as-architect — cores · memory · model arch (read-mostly)"),
    ]),
    ("Self",         _dim,     [
        ("test",          "104+ self-tests in 0.2s — `mlx train test`"),
        ("mind",           "the system's persistent memory (SQLite, embedded when compiled)"),
        ("corpus",         "dump the suite's surface as model-training corpus"),
        ("tree",           "ASCII tree of commands + files + mind schema"),
        ("docs",           "readable markdown manual"),
        ("help",           "this screen"),
    ]),
]


def render_help() -> str:
    """The structured grouped colored help screen."""
    lines: list[str] = []
    lines.append(render_banner())
    lines.append("")
    lines.append(_bold(_yellow("Usage")))
    lines.append("  mlx train <subcommand> [flags]    — run any of the below")
    lines.append("  mlx train help                    — this screen")
    lines.append("  mlx train test                    — verify the suite (0.2s)")
    lines.append("  mlx train docs                    — readable manual (markdown)")
    lines.append("")
    for group_name, color, cmds in GROUPS:
        lines.append(_bold(color(group_name)))
        width = max(len(c) for c, _ in cmds)
        for cmd, desc in cmds:
            lines.append(f"  {color(cmd.ljust(width))}   {_dim(desc)}")
        lines.append("")
    lines.append(_bold(_yellow("aliases")) +
                 _dim("  (`s = scan`, `m = mind`, `au = auto`, `tm = teach-me`, `d = drive`, `dx = docs`, `ts = tree`, …)"))
    lines.append("")
    lines.append(_dim("  Each subcommand has its own --help; every help screen has the same shape:"))
    lines.append(_dim("  Usage / Examples / Defaults / what-it-reads."))
    lines.append("")
    lines.append(_dim("  This help text is part of the corpus an operator-LoRA learns from."))
    lines.append(_dim("  See `mlx train corpus` to dump that, `mlx train docs` for the human manual."))
    return "\n".join(lines)


def help_command(argv: list[str]) -> int:
    """Renderable as `mlx train help` or bare `mlx train`."""
    print(render_help())
    return 0
