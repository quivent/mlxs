# mlx_mtp

**A local model that codes — and can rewrite itself.**

mlx_mtp runs Llama or Qwen on Apple Silicon and wires it into Claude Code (or
any Anthropic SDK client) as a drop-in local backend. The model gets filesystem
tools and can read, edit, and commit its own serving infrastructure. This is the
loop: the model codes, the model improves the code that runs the model.

No API keys. No external services. Everything is local.

---

## The Core Loop

```
mlx code qwen
```

That one command:

1. Starts the local model server (Qwen3.5-27B or Llama-3.3-70B, port 8080)
2. Starts a reverse proxy translating Claude's API to OpenAI (port 8888)
3. Launches Claude Code pointed at `http://localhost:8888`

Claude Code thinks it's talking to Claude. It's talking to your local model.
The model has full tool access — it reads files, writes code, runs grep, commits
to git. It can open `cli.py`, understand it, and patch it.

```
mlx code llama          # Llama-3.3-70B as your coding assistant
mlx code qwen           # Qwen3.5-27B (faster with MTP, recommended)
```

---

## Self-Development

```
mlx develop chat
```

A coding session where the model has tool access scoped to this codebase. The
model can explore the project, explain files, suggest changes, and commit —
operating on the very code that serves it.

This is not a gimmick. The contexts (`llama-develop.md`, `llama-local.md`) give
the model an accurate self-model: it knows its own architecture, its token
budget, the structure of cli.py, and what each command does. When it modifies
`proxy.py` or adds a develop tool, it knows what it's touching.

```
mlx develop chat                     # interactive session with tool access
mlx develop "explain speculative/"   # one-shot question
mlx develop toolkit                  # list available tools
```

**Develop tools** (each scoped to `fn_tools/develop/<name>.py`):

| Tool           | What it does                                                      |  |
|----------------|-------------------------------------------------------------------|--|
| `explore`      | Project structure, recent commits, file map                       |  |
| `explain`      | Read a file or line range with context                            |  |
| `suggest`      | File + blame summary — improvement surface                        |  |
| `debug`        | Grep-based evidence collection for a symptom                      |  |
| `commit`       | Safe commit on a `mlx-develop/*` branch                           |  |
| `tasks`        | Persistent task list for multi-session work                       |  |
| `shannon`      | Information-theoretic analysis: signal/noise, redundancy, entropy |  |
| `minds`        | Load a brilliant mind's identity as system context                |  |
| `discourse`    | Ask a local model directly — no API, no key, any persona          |  |
| `converse`     | Two-model dialogue (Feynman vs Shannon on your codebase)          |  |
| `context_sync` | Synchronize a context or docs file with live codebase state.      |  |

---

## Chat With Tools

```
mlx chat qwen --tools
```

Interactive chat where the model can call `ls`, `find`, `grep`, `read`, `write`.
Good for exploratory work — ask the model to find something in the codebase,
read a file, or draft a change. Without `--tools`, it's a plain chat session.

---

## Serving and Speed

```
mlx serve qwen          # Qwen3.5-27B with MTP (recommended)
mlx serve llama         # Llama-3.3-70B
mlx serve qwen --repl   # interactive REPL instead of HTTP server
```

**Multi-Token Prediction (MTP):** Qwen3.5-27B ships with small linear
projection heads that predict tokens t+2, t+3, ... from hidden states — using
computation that was already happening. The model verifies a batch of draft
tokens at once. Typical result: 1.5–3× fewer decoding steps at identical
quality. No separate draft model needed.

For Llama, use classical speculative decoding with a small draft:

```
mlx serve llama --spec-decode llama-small
```

---

## Commands

```
mlx code <model>          Wire the local model into Claude Code (the main use case)
mlx chat <model>          Terminal chat. --tools for filesystem access
mlx serve <model>         Start the inference server
mlx proxy                 Start the Claude API → OpenAI proxy alone
mlx develop               Self-development toolkit
mlx status                List running servers
mlx stop <alias>          Stop a server
mlx log [alias]           Tail a server log
mlx context               Manage system-prompt context files
mlx models                List locally cached models
mlx tools                 List available function tools
mlx tool add NAME         Scaffold a new tool
mlx memory health         Memory diagnostics
mlx docs                  This document
```

---

## Model Aliases

| Alias | Model | Good for |
|---|---|---|
| `qwen` | Qwen3.5-27B 4-bit | Coding, MTP speed, recommended |
| `huihui` | Qwen3.5-27B abliterated | Same, without refusals |
| `llama` | Llama-3.3-70B 4-bit | Coding, larger context |
| `qwen-draft` | Qwen3.5-0.8B 4-bit | Draft model for spec decode |
| `llama-small` | Llama-3.2-3B 4-bit | Draft model for llama |

---

## Contexts

Contexts are markdown files injected as system messages. They give the model
accurate knowledge of its situation — what it's running on, what the codebase
looks like, how to behave.

```bash
mlx context list                    # bundled + user contexts
mlx context default llama-develop   # set default for all sessions
mlx context show llama-local        # print a context
```

Bundled contexts (committed, `src/mlx_mtp/contexts/`):
- `llama-local` — Llama's self-model: architecture, hardware, capabilities, limits
- `llama-develop` — development context: codebase map, CLI structure, coding conventions

User contexts go in `~/.mlx/context/` and shadow bundled ones by name.

---

## Paths

| Resource | Location |
|---|---|
| Bundled contexts | `src/mlx_mtp/contexts/` |
| User contexts | `~/.mlx/context/` |
| Contrib tools | `src/mlx_mtp/fn_tools/contrib/` |
| User tools | `~/.mlx/tools/` |
| Dev session state | `<repo>/.mlx/develop/` (gitignored) |
| Brilliant minds corpus | `$MLX_MINDS_ROOT` or `~/benchmarks/Work/brilliant_minds` |

---

## Adding a Develop Tool

Create `fn_tools/develop/<name>.py` with a `tool_<name>` function.
Import it and add a `DevelopTool` entry in `fn_tools/develop/__init__.py`.
The tool is available in the next `mlx develop` session — no reinstall needed
(editable install).

---

*Source: `src/mlx_mtp/docs/mlx_mtp.md`*
