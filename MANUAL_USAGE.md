# mlx_mtp — Manual Usage Guide

This document patches the gaps in the system. Where the code has bugs or missing sections,
this guide provides the working commands and workarounds.

---

## Table of Contents

1. [Quick Start](#1-quick-start)
2. [Serving a Model](#2-serving-a-model)
3. [Chatting with a Model](#3-chatting-with-a-model)
4. [Chat Wizard](#4-chat-wizard)
5. [Speculative Decoding / MTP](#5-speculative-decoding--mtp)
6. [Context Management](#6-context-management)
7. [The .mind Database](#7-the-mind-database)
8. [Tools in Chat](#8-tools-in-chat)
9. [The TUI Dashboard](#9-the-tui-dashboard)
10. [Develop Toolkit](#10-develop-toolkit)
11. [Minds Personas](#11-minds-personas)
12. [Memory Management](#12-memory-management)
13. [Known Issues and Workarounds](#13-known-issues-and-workarounds)
14. [20 Examples](#14-20-examples)

---

## 1. Quick Start

```bash
# Serve Qwen and drop into Claude Code using it as backend
mlx code qwen

# Serve Qwen and chat in the terminal
mlx serve qwen && mlx chat qwen

# Guided wizard: pick model, start server, enter chat
mlx wizard

# Open the live dashboard
mlx tui
```

Model aliases: `qwen`, `llama`, `huihui`, `qwen-draft`, `llama-small`

---

## 2. Serving a Model

### Basic serve

```bash
mlx serve qwen          # Qwen3.5-27B 4-bit, MTP enabled, port 8080 (or next free)
mlx serve llama         # Llama-3.3-70B 4-bit, MTP enabled
mlx serve huihui        # Qwen3.5-27B abliterated (no refusals)
```

### Port control

```bash
mlx serve qwen --port 8001       # pin to port 8001
mlx serve qwen --port 8001 --fg  # foreground (blocks terminal)
```

The server auto-selects the next free port in `[requested, requested+20)` if the
requested port is taken. Use `mlx status` to see what landed.

### Prewarm phases

The server logs its startup phases; `mlx serve` tails them until ready:

```
 • loading weights          (~5s)
 • kernels compiled         (~18s)
 • MTP bank ready           (~42s)
 • warmup done              (~60s)   ← HTTP server accepts connections
```

**There is no user flag to skip or accelerate prewarm.** The warmup compiles Metal
kernels and pre-fills the speculative draft bank. On subsequent launches the kernel
cache is warm and prewarm is faster.

To watch prewarm manually on a background server:

```bash
mlx serve qwen
tail -f ~/.mlx/logs/serve-qwen.log
```

### Dry run (see the plan without launching)

```bash
mlx serve qwen --dry
```

### Memory guard

The server estimates model memory and blocks if it exceeds 90% of available RAM.
Override with:

```bash
mlx serve llama --force       # bypass guard
MLX_FORCE=1 mlx serve llama  # equivalent env var
```

### Stop a server

```bash
mlx stop qwen          # by alias
mlx stop 8001          # by port
mlx stop --all         # stop everything
mlx stop --all --kill  # SIGKILL (use if stop hangs)
```

---

## 3. Chatting with a Model

### Basic chat

```bash
mlx chat qwen                     # chat against running qwen server
mlx chat llama                    # chat against running llama server
mlx chat 8001                     # chat by port number
```

If no server is running for the alias, chat auto-starts one and waits for warmup.

### With a context block

```bash
mlx chat qwen --context manifest          # prepend manifest.md as system message
mlx chat qwen --context llama-local       # prepend llama identity context
mlx chat qwen --context manifest,llama-develop   # compose multiple contexts
```

### With a raw system message

```bash
mlx chat qwen --system "You are a terse UNIX assistant."
```

### Control token budget

```bash
mlx chat qwen --max-tokens 512     # limit reply length
mlx chat qwen --max-tokens 4096    # allow longer replies
```

Context window usage is shown after each reply:

```
ctx [████████░░░░░░░░░░░░░░░░░░░░] 4,211 / 32,768 (13%)
```

Color: green < 50%, yellow 50–80%, red > 80%.

### With tools enabled (filesystem access)

```bash
mlx chat qwen --tools              # model can call ls/find/grep/read/write/chat
```

### In-chat commands

| Command | Effect |
|---------|--------|
| `/clear` | Reset conversation (keep system message) |
| `/save FILE` | Write full transcript to FILE |
| `exit` or `quit` | Exit chat |
| `Ctrl-C` / `Ctrl-D` | Exit chat |

---

## 4. Chat Wizard

An interactive wizard that asks which model to use, confirms server state, and drops
you into chat. Use this when you don't want to remember flags.

```bash
mlx wizard
```

The wizard:
1. Lists running servers
2. If none: offers to start one (pick alias from menu)
3. Asks for an optional context block
4. Asks for max-tokens (default 1024)
5. Starts chat

If you know what you want, skip the wizard — `mlx serve qwen && mlx chat qwen` is faster.

---

## 5. Speculative Decoding / MTP

### MTP (default — Qwen models)

MTP uses Qwen3.5's built-in draft heads to speculate `N` tokens per step. It is on
by default for `qwen` and `huihui`.

```bash
# Default MTP settings (applied automatically):
mlx serve qwen \
  --mtp-heads 5 \
  --mtp-chain 5 \
  --mtp-conf-threshold 0.6 \
  --mtp-sigma-step 0.005
```

**Tuning tips:**
- Increase `--mtp-chain` (up to 8) for longer drafts at the cost of more rollbacks
- Lower `--mtp-conf-threshold` (try 0.4) to accept drafts more aggressively
- `--mtp-heads 1` disables the sibling bank (pure single-head MTP)

```bash
# Aggressive drafting
mlx serve qwen --mtp-chain 8 --mtp-conf-threshold 0.4

# Conservative (fewer rollbacks, lower peak speed)
mlx serve qwen --mtp-chain 3 --mtp-conf-threshold 0.75

# Disable MTP entirely
mlx serve qwen --no-mtp
```

### Classical speculative decoding (Llama)

Llama does not have built-in MTP heads. Use a separate draft model:

```bash
mlx serve llama --spec-decode llama-small
mlx serve llama --draft-model llama-small    # same flag, alternate spelling
```

`llama-small` = Llama-3.2-3B 4-bit. The draft model runs alongside the main model
and proposes tokens verified by the larger model in a single forward pass.

### Disable speculative decoding

```bash
mlx serve qwen --no-mtp          # MTP off, stock mlx-lm generation
mlx serve llama                  # no --spec-decode = no classical spec decode
```

### Extract MTP weights (first time only, Qwen3.5-27B)

MTP weights ship inside the Qwen checkpoint. Extract them once:

```bash
mlx extract
# Writes: mtp_weights.safetensors in working directory
```

The server finds them automatically if they are in the checkpoint directory.
Pass a custom path with:

```bash
mlx serve qwen --weights /path/to/mtp_weights.safetensors
```

### Check speculation stats

```bash
mlx log qwen         # tail server log, shows per-request draft stats
mlx log qwen -f      # follow (streaming)
```

Look for lines like:
```
draft=4/5 accepted  rollback=1  tok/s=47.3
```

---

## 6. Context Management

Contexts are markdown files prepended as system messages. They live in:

| Location | Purpose |
|----------|---------|
| `src/mlx_mtp/contexts/` | Bundled (ships with repo) |
| `~/.mlx/mind/contexts/` | Your additions and overrides |

### List available contexts

```bash
mlx context list
```

### Show a context

```bash
mlx context show manifest
mlx context show llama-local
```

### Set a default context (used when no --context is specified)

```bash
mlx context default manifest
mlx context default          # clear default
```

### Add a new context

```bash
mlx context add mycontext    # opens $EDITOR with a template
```

### Compose multiple contexts into one message

```bash
mlx chat qwen --context manifest,llama-local
mlx chat qwen --context llama-develop,manifest-full
```

Order matters: contexts are joined with `\n\n---\n\n` separators.

### Inject a context into the system message

```bash
mlx context inject manifest   # prints composed text (useful for piping)
```

---

## 7. The .mind Database

The `.mind/` directory at the repo root is the intended central database. It is
currently empty. The user-facing equivalent is `~/.mlx/mind/` which is populated
by `mlx mind` commands.

### Namespaces

```
chats/       saved conversations
contexts/    context blocks
docs/        documents written for/by specific minds
protocols/   behavioral procedures
doctrines/   persistent beliefs
notes/       ad-hoc notes
minds/       local brilliant minds extensions
tools/       user LLM-callable tool files
```

### Basic operations

```bash
mlx mind list                          # list all namespaces and file counts
mlx mind list --namespace notes        # list files in one namespace
mlx mind read --namespace notes --name ideas
mlx mind write --namespace notes --name ideas --content "my note"
mlx mind append --namespace notes --name ideas --content "more text"
mlx mind delete --namespace notes --name ideas
mlx mind search --query "speculative decoding"
```

### Save a conversation

```bash
mlx mind write --namespace chats --name "qwen-2024-04-22" --content "$(cat transcript.txt)"
```

### Package your mind for use as bundled context

```bash
mlx mind package    # bundles ~/.mlx/mind into src/mlx_mtp/mind/ (bundled slot)
```

Bundled minds ship with the repo and are available to anyone running the project.

### Root path

```bash
mlx mind root       # prints ~/.mlx/mind/
```

---

## 8. Tools in Chat

Tools give the model filesystem and network capabilities during a chat session.
Enabled with `--tools`.

### Available tools

| Tool | What it does |
|------|-------------|
| `ls` | List directory contents |
| `find` | Find files by glob pattern |
| `grep` | Search file contents with regex |
| `read` | Read a text file (supports offset + limit) |
| `write` | Write or append to a text file |
| `chat` | Route a prompt to the running local MLX/llama.cpp server |

### The `chat` tool (routes to local server)

When the model has `--tools`, it can call `chat` to route a sub-query to the running
server. This is useful for self-querying, chain-of-thought offloading, or asking a
second model a question.

```bash
mlx chat qwen --tools
# Model can now call: {"name": "chat", "arguments": {"prompt": "..."}}
# Discovers server at port 8001 first, then scans running processes, then falls back
```

Target a specific port from within the model's tool call:

```json
{"name": "chat", "arguments": {"prompt": "summarize this", "port": 8082}}
```

### Add your own contrib tools

Drop a `.py` file in `src/mlx_mtp/fn_tools/contrib/`. It must define a `TOOL` variable:

```python
from mlx_mtp.fn_tools import Tool

def _handler(x: str) -> dict:
    return {"result": x.upper()}

TOOL = Tool(
    name="shout",
    description="Uppercase a string.",
    parameters={
        "type": "object",
        "properties": {"x": {"type": "string", "description": "Text to shout."}},
        "required": ["x"],
    },
    handler=_handler,
)
```

Personal tools go in `~/.mlx/mind/tools/` (no repo change needed).

### List all tools

```bash
mlx tools                          # list names + descriptions
mlx tools chat --schema            # show JSON schema for one tool
mlx tool run --name chat --prompt "hello"   # call a tool directly
```

---

## 9. The TUI Dashboard

```bash
mlx tui                  # open dashboard
mlx tui --refresh 5      # refresh every 5 seconds (default: 3)
```

### Panels

| Panel | Shows |
|-------|-------|
| SERVERS | Running servers: port, model, RSS, % memory, uptime |
| MEMORY | System / MLX / wired memory with usage bars |
| TASKS | Active develop tasks (top 5) |
| CONTEXTS | Checkbox list + live markdown preview |

### Key bindings

| Key | Action |
|-----|--------|
| `↑ ↓` or `j k` | Navigate sidebar |
| `Tab` | Switch focus: sidebar ↔ contexts panel |
| `Enter` | Launch selected command / enter chat |
| `Space` | Toggle context checkbox (contexts panel) |
| `PgUp / PgDn` | Scroll servers or context preview |
| `r` | Force refresh |
| `q` or `Ctrl-C` | Quit |

### Sidebar sections

**Run:** chat, develop, serve, generate
**Manage:** status, stop, server, log, models, model, context, memory, remote, tunnel
**Develop:** benchmark, tools, tool, minds, manifest, optimizations, docs

### In-TUI chat

Select `chat` and press Enter. A chat overlay appears embedded in the terminal — no
subprocess, no screen flicker. ESC returns to the dashboard.

**Paste workaround:** The TUI's single-line input handler processes characters one at
a time. Pasting a long string triggers repeated character events and can appear to loop.
**Workaround:** use `mlx chat` (CLI REPL) when you need to paste content. The CLI REPL
uses readline which handles paste correctly.

---

## 10. Develop Toolkit

The develop toolkit gives a running model access to its own codebase. The model can
read, analyze, and (on a safety branch) patch itself.

```bash
mlx develop chat           # interactive session with full toolkit
mlx develop status         # show branch, dirty state, tasks
mlx develop toolkit        # list available tools
mlx develop reset          # return to original branch (preserve safety branch)
```

`mlx develop chat` refuses to start on a dirty working tree. Stage or stash first,
or pass `--accept-dirty` to override.

### Available develop tools

| Tool | Purpose |
|------|---------|
| `explore` | Project structure, file counts, git log |
| `explain` | Read code with surrounding context |
| `suggest` | Read + blame summary for improvement ideas |
| `debug` | Grep-based evidence collection |
| `commit` | Safe commit on `mlx-develop/*` branch |
| `tasks` | Persistent task list (CRUD) |
| `discourse` | Query any running local model, persona injection |
| `converse` | Structured multi-turn dialogue between two models/personas |
| `shannon` | Information-theoretic code analysis (signal/noise, entropy, MDL) |
| `minds` | Load/search brilliant minds personas |
| `mind` | Read/write persistent memory database |
| `context_sync` | Diff/patch/append context files against live codebase |

### context_sync

```bash
mlx develop chat
> use context_sync to check if docs/mlx_mtp.md is stale
> use context_sync with mode=patch on mlx_mtp to apply safe fixes
```

---

## 11. Minds Personas

85 historical figures available as injectable system messages.

```bash
mlx minds list                         # list all minds
mlx minds show shannon                 # show shannon's IDENTITY.md
mlx minds chat shannon                 # chat as Shannon (uses running server)
mlx minds chat feynman --depth full    # load full corpus (identity + philosophy + papers)
mlx minds query shannon "what is entropy"   # one-shot query
mlx minds converse shannon feynman "the nature of information" --rounds 3
```

### Depth levels

| Depth | Files loaded |
|-------|-------------|
| `activation` | First 40 lines of IDENTITY.md (fast inject) |
| `core` (default) | Full IDENTITY.md |
| `full` | IDENTITY.md + research_philosophy.md + research_papers.md |

### Converse between two minds

```bash
mlx minds converse shannon feynman "Can entropy be negative?" --rounds 2
mlx minds converse turing hofstadter "Can machines be self-aware?" --rounds 3
```

Each mind can be directed to a different running model:

```bash
mlx minds converse shannon feynman "topic" \
  --model-a qwen \
  --model-b llama
```

---

## 12. Memory Management

```bash
mlx memory                     # memory bar (system, MLX, wired, free)
mlx memory health              # detect zombie servers / duplicates
mlx memory heal                # stop zombie/duplicate servers (prompts)
mlx memory heal --all          # stop all zombies without prompt
mlx memory heal --dry          # show what would be stopped
mlx memory inspect             # top non-MLX processes in "Other" bucket
mlx memory inspect --top 20   # show more
```

---

## 13. Known Issues and Workarounds

### Speculative decoding

MTP is implemented but acceptance rates vary by prompt type. If you see low tok/s:

```bash
# Check acceptance rate in logs
mlx log qwen -f | grep draft

# Try lower confidence threshold
mlx stop qwen && mlx serve qwen --mtp-conf-threshold 0.4

# Disable and compare baseline
mlx stop qwen && mlx serve qwen --no-mtp
```

Classical spec decode (`--spec-decode llama-small`) is more predictable if MTP
acceptance is poor for your workload.

### No .mind central database

The `.mind/` directory in the repo root exists but is unpopulated. The live database
is at `~/.mlx/mind/`. Use `mlx mind package` to bundle it into the repo for sharing.
Until then, all personal memory operations target `~/.mlx/mind/`.

### Paste looping in TUI

Single-line input in the TUI chat overlay processes characters one-at-a-time via
curses `getch()`. Pasting a multi-character string can appear to loop or skip.

**Workaround:** Use `mlx chat` (CLI REPL) for sessions where you paste content.
The CLI uses Python `input()` with readline — paste is handled correctly there.

### Context window not shown in some flows

The context bar (`ctx [███░░░]`) only appears in `mlx chat`. It does not appear in
`mlx develop chat` or in the TUI overlay. Check context usage manually:

```bash
# Rough estimate: count tokens in your conversation
mlx query qwen "how many tokens is this message" --json | jq .usage
```

### openai_specs() excludes contrib/user tools

The `openai_specs()` function in `fn_tools/__init__.py` returns specs for built-in
tools only (`ls`, `find`, `grep`, `read`, `write`). Contrib tools (like `chat`) are
loaded into `all_tools()` and dispatched correctly by `call_tool()`, but are not
surfaced in the OpenAI spec list that the server's tool-calling endpoint reads.

**Workaround (manual):** If you need the model to call a contrib tool, add its spec
explicitly to the server's tool list in your request, or file a patch to `openai_specs()`
to return `[t.openai_spec() for t in all_tools()]` instead.

### Minds corpus path is hardcoded

The brilliant minds corpus is resolved in order:
1. `$MLX_MINDS_ROOT` env var
2. `<repo>/minds/`
3. `~/benchmarks/Work/brilliant_minds`

If none exist, minds commands fail silently. Set the env var if your corpus is elsewhere:

```bash
export MLX_MINDS_ROOT=/path/to/brilliant_minds
```

### TUI sidebar missing some parameters

The TUI sidebar lists commands but does not expose per-command flags. There is no way
to set `--max-tokens`, `--context`, or `--mtp-chain` from the TUI sidebar.

**Workaround:** Use CLI commands for flag-heavy invocations. Use the TUI for monitoring
and quick access to running servers.

---

## 14. Twenty Examples

### Example 1 — Serve Qwen, chat immediately

```bash
mlx serve qwen && mlx chat qwen
```

### Example 2 — Serve on a pinned port and verify

```bash
mlx serve qwen --port 8001
mlx status
# → qwen  :8001  pid 12345  47.2s uptime
```

### Example 3 — Chat with the manifest context loaded

```bash
mlx chat qwen --context manifest
```

### Example 4 — Chat with two contexts composed

```bash
mlx chat llama --context llama-local,llama-develop
```

### Example 5 — One-shot query, JSON output

```bash
mlx query qwen "What is the capital of France?" --json
```

### Example 6 — One-shot query with a system message

```bash
mlx query qwen "Refactor this function" \
  --system "You are a Python expert. Reply with code only." \
  --max-tokens 512
```

### Example 7 — Disable MTP, compare baseline throughput

```bash
mlx serve qwen --no-mtp --port 8085
mlx query qwen "Write a haiku about entropy." --json | jq .usage
```

### Example 8 — Classical speculative decoding with Llama

```bash
mlx serve llama --spec-decode llama-small
mlx chat llama
```

### Example 9 — Run the TUI dashboard

```bash
mlx tui --refresh 2
```

### Example 10 — Chat with filesystem tools enabled

```bash
mlx chat qwen --tools
# Then ask: "Read src/mlx_mtp/cli.py lines 1-50 and summarize the imports."
```

### Example 11 — Use the chat tool to route a sub-query

```bash
mlx chat qwen --tools
# Prompt: "Use the chat tool to ask the model what 2+2 equals."
```

### Example 12 — Shannon persona chat

```bash
mlx minds chat shannon --depth core
# Prompt: "Analyze the information density of this codebase."
```

### Example 13 — Two-mind conversation (Shannon vs. Feynman)

```bash
mlx minds converse shannon feynman \
  "Is information physical or mathematical?" --rounds 2
```

### Example 14 — Self-development session

```bash
mlx develop chat
# Prompt: "Use explore to show the project structure, then use shannon to
#          analyze fn_tools/__init__.py for signal-to-noise ratio."
```

### Example 15 — Save a note to the mind database

```bash
mlx mind write \
  --namespace notes \
  --name "mtp-tuning-2024-04-22" \
  --content "Lowering conf-threshold to 0.4 on code prompts improved tok/s by ~18%."
```

### Example 16 — Search the mind database

```bash
mlx mind search --query "speculative decoding acceptance"
```

### Example 17 — Add a context block

```bash
mlx context add my-identity
# Opens $EDITOR with a markdown template — write your system message, save, done.
mlx context default my-identity   # use it automatically from now on
```

### Example 18 — Check if docs are stale (context_sync)

```bash
mlx develop chat
# Prompt: "Use context_sync with target=mlx_mtp and mode=diff to check staleness."
```

### Example 19 — Memory health check and heal

```bash
mlx memory health
# → zombie: pid 8823  qwen  :8080  (process dead, port still listed)
mlx memory heal
```

### Example 20 — Full local pipeline: serve → proxy → Claude Code

```bash
# Serve Llama as the backend
mlx serve llama --port 8082

# Start proxy (translates Claude Messages API → OpenAI)
mlx proxy llama --port 8888

# Point Claude Code at the proxy
mlx code --dry    # show what it would configure
mlx code          # actually wire it and launch Claude Code
```

Claude Code sends requests to `localhost:8888` as if it were Anthropic's API; the
proxy translates and forwards to Llama at `localhost:8082`.

---

## Appendix: Key Paths

| Resource | Path |
|----------|------|
| User contexts | `~/.mlx/mind/contexts/` |
| Bundled contexts | `src/mlx_mtp/contexts/` |
| Contrib tools | `src/mlx_mtp/fn_tools/contrib/` |
| User tools | `~/.mlx/mind/tools/` |
| Server logs | `~/.mlx/logs/serve-<alias>.log` |
| Dev session state | `<repo>/.mlx/develop/` |
| Mind database | `~/.mlx/mind/` |
| Default context marker | `~/.mlx/mind/contexts/.default` |
| Brilliant minds corpus | `$MLX_MINDS_ROOT` or `~/benchmarks/Work/brilliant_minds` |

## Appendix: Model Aliases

| Alias | Model | Use Case |
|-------|-------|---------|
| `qwen` | Qwen3.5-27B 4-bit | Coding, MTP (recommended) |
| `huihui` | Qwen3.5-27B abliterated | Coding, no refusals |
| `llama` | Llama-3.3-70B 4-bit | Longer context, classical spec decode |
| `qwen-draft` | Qwen3.5-0.8B 4-bit | Draft model for Qwen MTP |
| `llama-small` | Llama-3.2-3B 4-bit | Draft model for Llama |
