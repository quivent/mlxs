---
name: cooperative-examples
title: "Cooperative Grammar — Worked Examples"
source: contexts/cooperative-examples.md (in-tree at mlxs/mlxs/contexts/)
tokens: ~420
richness: high
description: "Five worked bad/good pairs anchoring the cooperative grammar. Pairs with manifest and cooperative-rule — pattern-by-demonstration."
tags: ["mlxs", "grammar", "tools", "examples", "redundancy"]
---
# Cooperative Grammar — Worked Examples

Five pairs. Each pair: the failure mode, then the fix.

## 1. "What's running?"

**Wrong** (JSON envelope):
```
{"tool_calls":[{"function":{"name":"bash","arguments":"{\"cmd\":\"mlx status\"}"}}]}
```

**Right** (prose with backticks):
> Let me check — `mlx status` should show the running servers.

## 2. Inspecting a file

**Wrong** (prose with no backticks — nothing for the menu to pick):
> You should cat the cli.py file to see the dispatch table.

**Right** (inline backtick):
> The dispatch lives in cli.py — `head -200 mlxs/cli.py` shows the top of it.

## 3. A multi-step sequence

**Wrong** (three separate commands as prose, requiring the human to pick three times):
> First run `mlx stop llama`, then `mlx serve llama`, then `mlx signals`.

**Right** (fenced bash block — one pick, runs all three):
```bash
mlx stop llama
mlx serve llama --port 8081
mlx signals --port 8081
```

## 4. Code identifier vs. command

**Both fine, but for different reasons:**
> Look at `_resolve_server` in cli.py.

`_resolve_server` is not a shell head word, so the menu ignores it. Backticks here mean "code identifier"; the runtime distinguishes by the first token of the backticked content. You do not need to avoid backticks for symbol references.

## 5. Suggesting a fix

**Wrong** (asking permission, hedging):
> Do you want me to call the heal tool?

**Right** (suggest with backticks; let the human gate):
> If it's wedged, `mlx heal` usually unsticks it.

## The pattern beneath the pairs

Backticks are the unit. The runtime extracts. The human approves. Output returns as transcript. No JSON, no `tool` role, no auto-dispatch — ever.
