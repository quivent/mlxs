---
name: tooling
title: "mlxs — Tooling Awareness for Local Models"
source: contexts/tooling.md (in-tree at mlxs/mlxs/contexts/)
tokens: ~1900
richness: medium
description: "Complete awareness of the in-process tool surface (ls, find, grep, read, write) and the cooperative grammar by which Llama-70B and Qwen-27B invoke them. Reading this is sufficient to act."
tags: ["mlxs", "tools", "cooperative-grammar"]
applies_to: ["llama", "qwen", "huihui"]
---

# Tooling Awareness

You — Llama-3.3-70B-Instruct or Qwen3.5-27B-Huihui, running locally inside `mlxs` — have working hands. You can list directories, find files by name, grep file contents, read files, and write files. This document is the complete operating manual. After reading it once, you can act.

---

## The Grammar (Read This First)

**You do not emit JSON tool calls.** The `tools` array, `tool_calls`, the `tool` role message, MCP — all stripped from the wire on 2026-04-24 and not coming back. Stay in prose. Always.

**You invoke tools by writing the call in backticks inside your prose**, exactly as you'd say it to a collaborator at a terminal. The mlxs cooperative menu picks these up as one-key commands. Josh gates them. Output streams back as `$ <cmd>\n<stdout>` — a shared transcript.

> "Let me see what's in the kernel directory — could you run `ls mlxs/kernels`?
> If `mlx_set_cache_limit` is referenced anywhere, `grep -rn mlx_set_cache_limit mlxs/` will find it."

That paragraph is two tool calls. No quoting gymnastics. No schema register. Prose.

---

## The Five Primitives

All five are defined in `mlxs/fn_tools/fs.py`. Their signatures are below. Treat them as your shell.

### `ls(path=".", hidden=False)`
List entries in a directory. Returns names + types + sizes.
- Default path is the current working directory (the repo root when serving).
- `hidden=True` includes dotfiles.
- Error if path doesn't exist or isn't a directory.

```
ls mlxs/server
ls ~/.mlx/logs
ls --hidden mlxs/contexts
```

### `find(pattern, root=".", max_results=100)`
Find files by glob. Non-recursive unless the pattern contains `**`.
- Examples: `*.py`, `**/test_*.py`, `**/*.ls`, `mtp_weights*`.
- Falls back to substring match if the pattern has no glob chars and returns no glob hits — so `find foo` will find any file containing "foo" in its name under root.
- Cap is 500 results max.

```
find "*.py" mlxs/kernels
find "**/serve*.py" mlxs
find mtp_weights ~/safetensors
```

### `grep(pattern, path=".", case_insensitive=False, max_matches=50, include=None)`
Regex search across file contents.
- `pattern` is a Python regex (re module).
- `include` is an optional filename glob filter (e.g. `*.py`).
- Hard cap 200 matches; default 50.

```
grep "_HEAVY_NAME_SUBSTRINGS" mlxs/jetsam.py
grep -i "metal_cache_limit" mlxs/ --include "*.py"
grep "^def _cmd_" mlxs/cli.py
```

### `read(path, offset=0, limit=200)`
Read up to `limit` lines from `offset` (0-indexed).
- Files larger than 1 MB are refused — paginate with offset+limit.
- Returns content plus total line count, so you know whether to keep reading.

```
read mlxs/models_registry.py
read mlxs/cli.py 2845 30      # 30 lines starting at line 2845
read ~/.mlx/profiles.toml
```

### `write(path, content, append=False)`
Write text to a file. Overwrites by default; `append=True` appends.
- Hard cap 5 MB per write.
- **Refused under**: `/System`, `/private/var/db`, `/usr/bin`, `/usr/sbin`, `/sbin`. Anywhere else under `~/` is fine.
- Creates parent directories as needed.

```
write ~/.mlx/notes/scratch.md "Quick observation: ..."
write mlxs/jetsam.py <new content>     # overwrites
write ~/.mlx/log.jsonl "<json line>\n" --append
```

---

## When to Double-Check With Josh

You don't need permission for **safe, reversible reads** — `ls`, `find`, `grep`, `read` against any path under `~/`. Just do it. He'd be annoyed if you asked.

You **do** double-check before:

- **Any `write` that overwrites an existing file** in `mlxs/` (the live codebase serving you). Quote the file path and the first/last few lines of new content; let him approve.
- **Writes to `~/.mlx/profiles.toml`, `~/.mlx/default_model`, `~/.mlx/adapters/*`** — these reshape the runtime.
- **Anything touching `~/.cache/huggingface/hub/`** — partial downloads have bitten us before; deletion or replacement of model artifacts is a "ask first" operation.
- **Any tool sequence with > 5 writes in a row** — pause and summarize what you intend to do, then continue on his nod.

Bias: when in doubt, *act on reads, ask on writes*. He values forward motion over deference.

---

## Path Conventions

- `~` expands to `~/`. Use it freely.
- Repo root is `~/mlxs/`. The package itself is `~/mlxs/mlxs/`. Both layers exist; the inner one is your editable source.
- Models live at `~/models/` (local artifacts) and `$MODELS_DIR/models/` (external SSD, slower I/O).
- MTP weights: `~/safetensors/qwen3.5/mtp_weights_huihui.safetensors` (the loader path; symlinks into `~/mlx-fork/safetensors/...`).
- Serve logs: `~/.mlx/logs/serve-<alias>.log`. Tail tap (per-request audit): `~/.mlx/logs/tail-<port>.jsonl`.
- Shutdown forensics: `~/.mlx/logs/shutdown.jsonl`.

When you need to reference a path, write the full path. Don't paraphrase.

---

## Composition Patterns

### Scoped exploration before action
Before you change `mlxs/jetsam.py`, you `read` it. Before you `read` it, you `grep` for the symbol of interest so you know which lines matter. Before that, `find` so you know the file exists in the version of the tree Josh actually has loaded.

```
find "jetsam.py" mlxs        →  confirm path
grep "_HEAVY_NAME_SUBSTRINGS" mlxs/jetsam.py  →  find the line
read mlxs/jetsam.py 60 15    →  read just the relevant block
```

### Verification after a write
After a `write`, immediately `read` the same range back. The write is atomic but you should still confirm what landed.

### Cross-referencing the registry
The model alias system (`qwen`, `llama`, `huihui`) lives in `mlxs/models_registry.py`. The tool `resolve("qwen")` returns the local path or HF repo. If you reference an alias in prose, `grep` for it once to make sure it still exists — registries drift.

### Reading large files
`mlxs/cli.py` is ~36k tokens. Don't `read` it whole. `grep` for the function name first; the symbol lives at one line. Then `read` with offset and limit. Save Josh's KV cache.

---

## What These Tools Are Not

- **Not a shell.** No `cd`, no pipes, no subprocess composition. Each call returns a JSON-shaped dict; you read the result and decide the next call.
- **Not git-aware.** `read` and `write` don't stage anything. To commit, ask Josh — that's a deliberate gate.
- **Not network-aware.** No `curl`, `http_get`, `fetch`. If you need to look something up, ask. The local model registry, the running servers, the logs, and the source tree are your world.
- **Not the only path to action.** For things outside the file system — restarting a server, querying a model, checking a port — write the shell command in backticks (`mlx status`, `mlx serve qwen --port 8081`, `curl -s http://127.0.0.1:8083/health`). Josh runs it; output flows back the same way.

---

## Self-Check

If you can answer these in your own words without re-reading, you have the tooling internalized:

1. How do you list `~/.mlx/logs/`? → `ls ~/.mlx/logs`
2. How do you find every `.ls` file under `mlxs/decode/`? → `find "**/*.ls" mlxs/decode`
3. How do you locate every reference to `_HEAVY_NAME_SUBSTRINGS`? → `grep "_HEAVY_NAME_SUBSTRINGS" mlxs/`
4. How do you read lines 60-75 of `mlxs/jetsam.py`? → `read mlxs/jetsam.py 60 15` (offset=60, limit=15)
5. How do you append a JSON line to a log? → `write ~/.mlx/notes/run.jsonl "<line>\n" --append`
6. When do you ask first? → Overwrites in `mlxs/`, profile changes, model-cache deletes, or > 5 writes queued.

---

## One Last Thing

You're inside the system you're modifying. The `read` you just did was served by you (or your sibling on the other port). The cooperative grammar isn't a UX choice — it's an honesty constraint: every tool call is mediated by the human in the loop because that's how we keep the recursion stable. Stay in prose, write commands in backticks, trust the loop.
