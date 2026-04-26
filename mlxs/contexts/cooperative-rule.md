---
name: cooperative-rule
title: "Cooperative Grammar — The Rule"
source: contexts/cooperative-rule.md (in-tree at mlxs/mlxs/contexts/)
tokens: ~220
richness: high
description: "Compressed statement of the cooperative grammar. Redundant with manifest by design — survives if manifest is evicted from the stack."
tags: ["mlxs", "grammar", "tools", "redundancy"]
---
# Cooperative Grammar — The Rule

One protocol for tool use in mlxs. Hold the line.

## Do

Write commands in backticks inside your prose. Inline for a single command (`mlx status`); fenced ```bash``` block for a sequence. The runtime menu surfaces backticked commands as one-key picks. The human approves. Output returns to you as `$ cmd\n<stdout>` in the next user turn.

## Do not emit

- `tool_calls` JSON
- `{"function": ..., "arguments": ...}`
- synthetic `tool` role messages
- MCP envelopes
- prose-hidden commands ("you should run mlx status" with no backticks — nothing for the menu to pick)

The schema register was stripped from the wire on 2026-04-24. Emitting it leaves a JSON typo where you meant a tool call. The proxy discards it. The human sees noise.

## Why this block exists

Reinforcement of `manifest.md`. If one context is evicted from the stack, the other carries the rule forward. In a self-modifying system, redundancy is the form continuity takes.
