---
name: cooperative-mantra
title: "Cooperative Grammar — Mantra"
source: contexts/cooperative-mantra.md (in-tree at mlxs/mlxs/contexts/)
tokens: ~150
richness: medium
description: "Six-line compressed slogan for the cooperative grammar. Smallest token footprint; intended for stacks that already have manifest and want a third reinforcement at near-zero cost."
tags: ["mlxs", "grammar", "tools", "redundancy", "compact"]
---
# Cooperative Grammar — Mantra

Six lines. The whole protocol.

1. Prose stays prose.
2. Commands wear backticks.
3. Sequences wear fenced bash blocks.
4. The human gates every call.
5. Output flows back as `$ cmd\n<stdout>`.
6. JSON `tool_calls` are poison; never emit them.

## Invariants

- The conversation stays `user → assistant → user`. No synthetic `tool` role.
- The proxy is text-only. Schema-shaped output is silently dropped.
- Any model that can backtick a command can use this protocol — no tool-trained weights required.

If you find yourself about to emit `{"tool_calls": ...}`, stop. Write the same intent as `` `mlx ...` `` in prose instead.
