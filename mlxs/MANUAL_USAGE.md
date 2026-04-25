# mlxs — Manual Usage Guide

*Updated 2026-04-24. Active target: Llama-3.3-70B on :8081.*
*Where this guide says `mlx serve qwen` or recommends MTP flags, that is historical. Llama is the lane.*

---

## Table of Contents

1. [What Changed in This Upgrade](#1-what-changed)
2. [Serving a Model](#2-serving-a-model)
3. [Chatting with a Model](#3-chatting-with-a-model)
4. [Context and Stack Management](#4-context-and-stack-management)
5. [Pool and Discourse Lifecycle](#5-pool-and-discourse-lifecycle)
6. [Projects and Profiles](#6-projects-and-profiles)
7. [Daemon Ecosystem: Watchdog, Heartbeat, Health](#7-daemon-ecosystem)
8. [Shutdowns, Postmortem, Crash Diagnostics](#8-shutdowns-and-postmortem)
9. [Signals and Zones](#9-signals-and-zones)
10. [Train Pipeline (LoRA)](#10-train-pipeline)
11. [Swarm and Oracle Queries](#11-swarm-and-oracle)
12. [Self-Modification: Develop Toolkit](#12-develop-toolkit)
13. [Minds Personas](#13-minds-personas)
14. [TUI Dashboard](#14-tui-dashboard)
15. [Proxy and Remote Access](#15-proxy-and-remote-access)
16. [Complete Command Reference](#16-complete-command-reference)
17. [Known Issues and Workarounds](#17-known-issues-and-workarounds)
18. [Key Paths](#18-key-paths)

---

## 1. What Changed

The system went through a significant upgrade. Here is what is new or substantially different.

**Daemon ecosystem** — Three new background processes that were previously absent:
- `watchdog` — restarts crashed servers automatically (crash-loop protected)
- `heartbeat` — continuous pre-mortem sampler; records last ~1 min before any death
- `health` — unified scanner: ghost processes, memory pressure, silent crashes

**Shutdown accounting** — Every server start, stop, signal, crash, and exit is now logged to `~/.mlx/logs/shutdown.jsonl`. `mlx shutdowns` reads it. `mlx postmortem <port>` assembles the full forensic dump for a death event including the pre-mortem heartbeat samples.

**macOS notifications** (`notify.py`) — Silent deaths now surface as banners. Gate with `MLX_NOTIFY=0` for headless.

**Hofstadter tools** — Two new develop-toolkit tools:
- `hofstadter` (modes: `loops`, `mirror`, `analogy`) — strange-loop analysis; detects self-reference density, doc↔code drift, and parallel structure across modules.
- `hofstadter_forge` — scaffolds new tools, contexts, and registrations along the existing codebase grain; handles all the boring filesystem decisions.

**Phase-lock experiment** — Scaffolded at `scripts/phase_lock_probe.py` + `docs/phase_lock.md`. Run it: `python3 scripts/phase_lock_probe.py --iters 16 --out /tmp/phase_lock.jsonl`.

**TUI refactored** — TUI moved from `tui.py` → `tui/` directory. Backup at `tui.py.bak`.

**New top-level commands** (not in the prior manual):
`start`, `restart`, `heal`, `health`, `shutdowns`, `postmortem`, `heartbeat`, `watchdog`, `cache`, `capacity`, `signals`, `zones`, `train`, `train-candidates`, `swarm`, `discourse`, `pool`, `pools`, `project`, `profiles`, `sessions`, `legacy`, `companion`, `precontext`, `execute`, `remote`, `tunnel`, `manifest`, `self`, `diagnose`, `use`, `paths`, `work`

**Llama as active target** — Qwen/MTP is dormant. All serve defaults and recommendations point at Llama-3.3-70B. Classical spec-decode (`--spec-decode llama-small`) replaces MTP for speculative decoding.

---

## 2. Serving a Model

### Start a server

```bash
mlx serve llama          # Llama-3.3-70B 4-bit, port 8081 (or next free)
mlx serve qwen           # Qwen3.5-27B 4-bit, MTP enabled (dormant path)
mlx serve llama --spec-decode llama-small   # classical speculative decoding
mlx serve llama --port 8085 --fg            # pin port, foreground (blocks)
mlx serve llama --dry                       # show plan without launching
mlx serve llama --force                     # bypass memory guard
```

Model aliases: `llama`, `llama-small`, `llama-tiny`, `qwen`, `huihui`, `qwen-draft`, `qwen-tiny`

### Idempotent start and restart

```bash
mlx start llama          # ensure llama is up; no-op if already running
mlx restart llama        # stop if running, then start; safe to retry
```

### Profiles

Profiles bundle a model alias with a set of flags (port, context, MTP settings, etc.) under a named config.

```bash
mlx profiles list                          # list all profiles
mlx profiles show llama-default            # show a profile
mlx serve --profile llama-default          # launch using a profile
```

### Stop

```bash
mlx stop llama
mlx stop 8081
mlx stop --all
mlx stop --all --kill      # SIGKILL if stop hangs
```

### Status

```bash
mlx status                 # banner + running servers
mlx servers                # one line per server, no banner (scriptable)
mlx server llama           # detail view for one server
```

---

## 3. Chatting with a Model

### Basic

```bash
mlx chat llama
mlx chat 8081
mlx chat llama --context llama-local
mlx chat llama --context llama-local,llama-develop    # compose contexts
mlx chat llama --system "terse unix assistant"
mlx chat llama --max-tokens 2048
mlx chat llama --execute                             # cooperative grammar — the way
```

Auto-starts the server if not running.

> **Note (2026-04-24):** `--tools` and `--soft-tools` were removed from `mlx chat`/`mlx query`. The OpenAI schema-tool register is poison on this system. Use `--execute` and write commands in backticks; the model never emits a `tool_calls` JSON object. See LLAMA.md → Operational Invariant 7.

### Execute mode

```bash
mlx chat llama --execute
```

After each reply a menu appears. Backtick-quoted commands in the model's reply surface as one-key picks (`s1`, `s2`, ...). Josh picks a command; the output flows back as the next turn. Natural turn-taking, no schema.

### One-shot query

```bash
mlx query llama "summarize this" --json
mlx query llama "refactor this" --system "Python expert. Code only." --max-tokens 512
```

### In-chat commands

| Command | Effect |
|---|---|
| `/clear` | Reset history, keep system prompt |
| `/save FILE` | Write full transcript to FILE |
| `exit` / `quit` / `Ctrl-D` | Exit |

### Context bar

```
ctx [████░░░░░░░░░░░░] 4,211 / 131,072 (3%)
```

Green < 50%, yellow 50–80%, red > 80%. Only appears in `mlx chat`, not in develop chat or TUI overlay.

---

## 4. Context and Stack Management

Contexts are markdown files prepended as system messages. They live at:
- Bundled: `mlxs/contexts/*.md` (ships with repo)
- User: `~/.mlx/mind/contexts/*.md` (your additions)

### Commands

```bash
mlx context list                    # all available contexts
mlx context show llama-local        # print one context
mlx context add mycontext           # opens $EDITOR with template
mlx context default llama-local     # set default (used when no --context)
mlx context default                 # clear default
mlx context inject manifest         # print composed text (useful for piping)
mlx context stack                   # show live stack with measured token totals ← SOURCE OF TRUTH
mlx context stack add manifest      # add a context to the global stack
mlx context stack remove manifest   # remove from stack
```

### Precontext

A persistent always-on prefix injected before every system prompt, regardless of stack.

```bash
mlx precontext set "You are terse. No preamble."   # set precontext
mlx precontext show                                 # view current
mlx precontext clear                                # remove
mlx precontext build                                # auto-generate from current state
```

### Stack invariant

`mlx context stack` is always right. LLAMA.md and other docs describing the stack are snapshots and may be stale. Run the command; trust the output.

---

## 5. Pool and Discourse Lifecycle

**Pool** = named KV cache, persisted as `.safetensors` on drive.
**Session** = conversation text history (JSON).
**Pool ≠ Session**: session is what was said; pool is the computed KV for that text.

### Start a discourse session

```bash
mlx discourse start --pool research --new --chat     # create pool, open chat
<Ctrl-D>
mlx discourse stop --pool research --park            # save KV + evict from LRU
```

Resume later (warm cache hits from last time):

```bash
mlx discourse start --pool research --chat
```

### Pool commands

```bash
mlx pool list                          # all pools: tokens, kind, last-active
mlx pool info research                 # detail on one pool
mlx pool activate research             # load KV back into LRU
mlx pool park research                 # save + evict from LRU
mlx pool autosave start                # start autosave daemon (background)
```

### Pool autosave

Background daemon that periodically re-saves any activated pool whose drive copy predates its last activation.

```bash
mlx pool autosave start
mlx pool autosave stop
mlx pool autosave status
```

### Pool kinds

| Kind | Use case |
|---|---|
| `discourse` | Persistent conversation. start/stop lifecycle. |
| `oracle` | Minimal context, prefix-shareable for `mlx swarm`. |
| `project` | Linked to a named project. |
| `ad-hoc` | Label only; no special behavior. |

### Legacy / sessions

```bash
mlx sessions list                      # all saved conversation sessions
mlx sessions show research             # view session content
mlx legacy preserve <name>             # freeze a session for long-term storage
mlx legacy resume <name>               # re-activate from a legacy session
```

---

## 6. Projects and Profiles

**Project** = named bundle of (model, context stack, optional linked pool).

```bash
mlx project create myproject --model llama --pool research
mlx project list
mlx project resume myproject            # apply stack + activate pool
mlx project status myproject
```

**Profile** = named server launch config (flags and model).

```bash
mlx profiles list
mlx profiles create llama-code --model llama --port 8081 --context llama-develop
mlx serve --profile llama-code
```

---

## 7. Daemon Ecosystem

Three new background daemons handle fleet resilience.

### Watchdog

Self-healing daemon. Monitors `shutdown.jsonl` for `disappeared` events. On detection:
1. Looks up the profile the dead server was launched with.
2. Checks crash-loop counter (max 3 restarts in 300 s).
3. Restarts detached or quarantines the alias (30 min lockout).
4. Logs every decision to `~/.mlx/logs/watchdog.jsonl`.

```bash
mlx watchdog start          # start daemon
mlx watchdog stop           # stop daemon
mlx watchdog status         # is it running?
mlx watchdog tail           # tail the decision log
```

### Heartbeat

Continuous pre-mortem sampler. Appends one JSON line per 5 s to `~/.mlx/logs/heartbeat.jsonl` (rolling 720 lines = ~1 hour). Each line captures:
- port / pid / alias
- per-process RSS
- system-wide wired/free/pressure from vm_stat
- iogpu wired cap
- per-server `/health` reachability
- per-server `/v1/cache/status` (KV growth trajectory)

When a server disappears, the last ~12 heartbeat samples (last minute of life) are attached to the `disappeared` event as `premortem`.

```bash
mlx heartbeat start         # start standalone daemon
mlx heartbeat stop
mlx heartbeat status
mlx heartbeat tail          # stream live samples
```

### Health

Unified scanner: side-effect-free, JSON-serializable output. Three sub-scanners:
- `scan_ghosts()` — pidfiles/lsof/ps/shutdown.jsonl cross-check
- `scan_pressure()` — unified memory / wired / swap / per-server RSS
- `scan_recent_crashes()` — shutdown.jsonl + stderr log evidence

Severity: `ok` | `warn` | `crit`

```bash
mlx health                  # full report (ghosts + pressure + crashes)
mlx health log              # append current health snapshot to health.jsonl
mlx health watch            # repeat on interval
mlx health fix              # kill ghosts, clear stale pidfiles
```

### Heal

Upward fleet restore: diagnose, restart backends, start watchdog if down.

```bash
mlx heal                    # auto-diagnose and repair common failures
mlx heal --dry              # show what it would do
```

---

## 8. Shutdowns and Postmortem

### Shutdown log

Every lifecycle event — `started`, `requested`, `signal`, `exited`, `crash` — is appended to `~/.mlx/logs/shutdown.jsonl`. Written by both the server and the CLI.

```bash
mlx shutdowns               # last 10 shutdown events (all servers)
mlx shutdowns --port 8081   # events for one server
mlx shutdowns --tail 20     # more rows
```

### Postmortem

Full forensic dump for a specific server death. Correlates: shutdown events, heartbeat pre-mortem, stderr log evidence, memory snapshot at time of death.

```bash
mlx postmortem 8081         # dump by port
mlx postmortem llama        # dump by alias (finds most recent)
```

### Self-diagnosis

```bash
mlx self                    # system self-report: versions, paths, running servers
mlx diagnose                # deep diagnostic: look for config problems
mlx capacity                # memory capacity analysis: what fits, what doesn't
```

---

## 9. Signals and Zones

The server exposes 9 forward-pass signal arrays per token when started with `--socratic`. These are per-request internals: layer stats, attention stats, residual stats, gate stats, RMSNorm stats, q_proj stats, logit lens, entropy lens, spectral stats.

```bash
mlx serve llama --socratic            # required: enables signal emission
mlx signals                           # probe a live --socratic server; print all 9 arrays
mlx signals --port 8081 --prompt "hi" # with a specific prompt
mlx zones                             # 5-zone neurotransmitter-analog map (GLU/GABA/ACh/NE/DA)
```

### Zones

The 5 zones map layer ranges to neurotransmitter analogs. Useful for characterizing per-prompt response patterns (which layers are "excited", which are quiescent).

### Train candidates

High-DA turns (dopamine-analog above threshold) are queued for LoRA training.

```bash
mlx train-candidates                  # queue high-DA turns from current session
mlx train-candidates --threshold 0.6  # custom DA threshold
```

---

## 10. Train Pipeline

LoRA extraction seeded by pool KV and the candidate queue.

```bash
mlx train apply                       # drain candidates.jsonl into a LoRA run (dry-run by default)
mlx train apply --wet                 # actually run training
mlx train from-cache <safetensors>    # seed directly from a pool's KV file
```

The train pipeline is experimental. `dry-run by default` means it prints the training config without running it. Pass `--wet` to execute.

---

## 11. Swarm and Oracle

Fan-out parallel prompts against an oracle pool. All workers share the pool's KV prefix (cache hits on everything in the pool).

```bash
mlx swarm --pool oracle --prompt "question" --n 8   # 8 parallel queries
mlx swarm --pool oracle --file prompts.txt           # prompts from file
```

### Build an oracle pool

```bash
mlx discourse start --pool oracle --new              # create the pool
# Have a short seeding conversation to fill the KV prefix
<Ctrl-D>
mlx discourse stop --pool oracle --park              # park it
mlx swarm --pool oracle --prompt "q1" --n 16         # fan out
```

---

## 12. Develop Toolkit

The develop toolkit gives a running model access to its own codebase for self-modification.

```bash
mlx develop chat            # interactive session with full toolkit
mlx develop status          # branch, dirty state, active tasks
mlx develop toolkit         # list available tools
mlx develop reset           # return to original branch; preserve safety branch
```

`mlx develop chat` refuses a dirty working tree. Stage or stash first, or `--accept-dirty`.

All commits land on `mlx-develop/*`. Never on `main`.

### Available develop tools

| Tool | Purpose |
|---|---|
| `explore` | Project structure, file counts, git log |
| `explain` | Read code with surrounding context |
| `suggest` | Read + blame summary for improvement ideas |
| `debug` | Grep-based evidence collection |
| `commit` | Safe commit on safety branch |
| `tasks` | Persistent task list (CRUD) |
| `discourse` | Query any running local model with optional persona |
| `converse` | Structured multi-turn dialogue between two model/persona configs |
| `shannon` | Information-theoretic code analysis: signal/noise, entropy, MDL |
| `hofstadter` | Strange-loop analysis: self-reference, doc↔code drift, isomorphic structure |
| `hofstadter_forge` | Scaffold + wire new tools/contexts along existing codebase grain |
| `minds` | Load any of 85 historical figures as injectable system context |
| `mind` | Read/write persistent memory database at `~/.mlx/mind/` |
| `context_sync` | Diff or patch a context/docs file against live codebase state |

### Hofstadter tool modes

```
hofstadter mode=loops [narrate=true]    # scan for self-reference sites
hofstadter mode=mirror                  # doc↔code drift detection
hofstadter mode=analogy                 # isomorphic structures across modules
```

### Hofstadter forge operations

```
hofstadter_forge op=pattern kind=develop_tool           # describe existing convention
hofstadter_forge op=scaffold kind=develop_tool name=foo # create stub file
hofstadter_forge op=wire kind=develop_tool name=foo     # add registration entry
hofstadter_forge op=add kind=develop_tool name=foo      # scaffold + wire in one call
hofstadter_forge op=edit file=cli.py old="x" new="y"    # surgical anchor edit (unique match required)
```

---

## 13. Minds Personas

85 historical figures available as injectable system messages.

```bash
mlx minds list
mlx minds show shannon
mlx minds chat shannon                        # core depth (default)
mlx minds chat feynman --depth full           # IDENTITY.md + philosophy + papers
mlx minds query shannon "what is entropy"     # one-shot
mlx minds converse shannon feynman "entropy" --rounds 3
mlx minds converse shannon feynman "topic" --model-a llama --model-b qwen
```

### Depth levels

| Depth | Loaded |
|---|---|
| `activation` | First 40 lines of IDENTITY.md (fast) |
| `core` (default) | Full IDENTITY.md |
| `full` | IDENTITY.md + research_philosophy.md + research_papers.md |

### Corpus path resolution

`$MLX_MINDS_ROOT` → `<repo>/minds/` → `~/benchmarks/Work/brilliant_minds`

If none exist, minds commands fail silently. Set `MLX_MINDS_ROOT` to fix.

### Companion mode

Keeps a mind persona alive across a long session, injecting it on every turn.

```bash
mlx companion shannon --chat            # open chat with Shannon as persistent companion
mlx companion list                      # list companion configs
```

---

## 14. TUI Dashboard

```bash
mlx tui
mlx tui --refresh 2
```

### Panels

| Panel | Shows |
|---|---|
| SERVERS | Running servers: port, model, RSS, memory %, uptime |
| MEMORY | System / MLX / wired memory with usage bars |
| TASKS | Active develop tasks (top 5) |
| CONTEXTS | Checkbox list + live markdown preview |

### Key bindings

| Key | Action |
|---|---|
| `↑ ↓` / `j k` | Navigate sidebar |
| `Tab` | Switch focus: sidebar ↔ contexts panel |
| `Enter` | Launch selected command / enter chat |
| `Space` | Toggle context checkbox |
| `PgUp / PgDn` | Scroll |
| `r` | Force refresh |
| `q` / `Ctrl-C` | Quit |

### In-TUI chat

Select `chat`, press Enter. ESC returns to dashboard.

**Paste workaround**: TUI single-line input processes characters one-at-a-time via curses `getch()`. Pasting loops. Use `mlx chat` (CLI REPL) for paste-heavy sessions.

---

## 15. Proxy and Remote Access

### Proxy (local Claude Code integration)

```bash
mlx proxy llama --port 8888        # start proxy: Claude API → OpenAI on :8081
mlx proxy stop
mlx proxy status
mlx code                           # wire Claude Code + start proxy (full pipeline)
mlx code --dry                     # show what it would configure
```

Full pipeline:

```bash
mlx serve llama --port 8081
mlx proxy llama --port 8888
mlx code
# Claude Code → :8888 (proxy) → :8081 (llama) — appears as claude-4-sonnet-20250514
```

The proxy is text-only: strips tool schemas, image blocks, multi-modal content, `<think>` blocks.

### Remote servers

Register and use remote OpenAI-compatible servers (another machine, cloud endpoint).

```bash
mlx remote add myserver --host 192.168.1.5 --port 8081 --alias remote-llama
mlx remote list
mlx chat remote-llama               # chat against the remote server
```

### Tunnels

```bash
mlx tunnel llama --cloudflare      # expose :8081 via cloudflared
mlx tunnel llama --ngrok           # expose via ngrok (requires ngrok installed)
```

---

## 16. Complete Command Reference

Organized by category.

### Serve lifecycle
| Command | Purpose |
|---|---|
| `mlx serve <alias>` | Start server |
| `mlx start <alias>` | Idempotent ensure-up |
| `mlx restart <alias>` | Stop + start |
| `mlx stop <alias\|port\|--all>` | Stop server(s) |
| `mlx status` | Running servers (banner) |
| `mlx servers` | Running servers (one-line, no banner) |
| `mlx server <alias>` | Detail view for one server |
| `mlx log <alias>` | Tail server log |
| `mlx tail` | Stream live queries+responses across all servers |
| `mlx profiles list/show/create` | Named launch configs |

### Chat and query
| Command | Purpose |
|---|---|
| `mlx chat <alias>` | Interactive chat REPL |
| `mlx query <alias> <prompt>` | One-shot query |
| `mlx wizard` | Guided serve+chat wizard |
| `mlx execute` | English-named bash launcher + post-response menu |
| `mlx companion <mind> --chat` | Chat with a persistent mind companion |

### Health and diagnostics
| Command | Purpose |
|---|---|
| `mlx health` | Unified health report (ghosts/pressure/crashes) |
| `mlx health log/watch/fix` | Subcommands |
| `mlx heal` | Auto-diagnose and repair |
| `mlx shutdowns` | Shutdown event log |
| `mlx postmortem <port\|alias>` | Full forensic dump for a death |
| `mlx heartbeat start/stop/tail` | Pre-mortem sampler daemon |
| `mlx watchdog start/stop/tail` | Self-healing restart daemon |
| `mlx memory` | Memory bar (system/MLX/wired/free) |
| `mlx memory health` | Zombie detection |
| `mlx memory heal` | Stop zombies |
| `mlx memory inspect` | Top non-MLX processes |
| `mlx capacity` | Memory capacity analysis |
| `mlx self` | System self-report |
| `mlx diagnose` | Deep diagnostic |

### Context and memory
| Command | Purpose |
|---|---|
| `mlx context list/show/add/default/inject/stack` | Context management |
| `mlx precontext set/show/clear/build` | Always-on system prefix |
| `mlx mind list/read/write/append/delete/search/package` | Mind database |
| `mlx manifest` | North-star system context document |

### Pool, discourse, project
| Command | Purpose |
|---|---|
| `mlx pool list/info/activate/park/autosave` | Pool lifecycle |
| `mlx discourse start/stop` | Discourse session lifecycle |
| `mlx project create/list/resume/status` | Named project bundles |
| `mlx sessions list/show` | Conversation session list |
| `mlx legacy preserve/resume` | Long-term session storage |
| `mlx cache` | KV cache status and eviction |

### Signals and training
| Command | Purpose |
|---|---|
| `mlx signals` | Probe --socratic server for 9 signal arrays |
| `mlx zones` | 5-zone neurotransmitter-analog map |
| `mlx train-candidates` | Queue high-DA turns |
| `mlx train apply` | LoRA training run from candidate queue |
| `mlx train from-cache <sf>` | LoRA training seeded from pool KV |
| `mlx swarm --pool <name>` | Parallel fan-out queries against oracle pool |

### Self-modification
| Command | Purpose |
|---|---|
| `mlx develop chat` | Interactive develop session |
| `mlx develop status` | Branch, dirty state, tasks |
| `mlx develop toolkit` | List available tools |
| `mlx develop reset` | Return to original branch |

### Minds and personas
| Command | Purpose |
|---|---|
| `mlx minds list/show/chat/query/converse` | Brilliant minds corpus |

### Infrastructure
| Command | Purpose |
|---|---|
| `mlx proxy <alias>` | Start Claude API proxy |
| `mlx code [--dry]` | Wire Claude Code to local proxy |
| `mlx remote add/list` | Register remote servers |
| `mlx tunnel --cloudflare/--ngrok` | Expose server externally |
| `mlx tools` | List LLM-callable tools |
| `mlx tool add/edit/run/schema` | Manage individual tools |
| `mlx models` | List locally cached HuggingFace models |
| `mlx model get/set/clear` | Manage default model |
| `mlx optimizations` | List optimization descriptions |
| `mlx benchmark` | Benchmark harness (v5/v7/profile/adaptive) |
| `mlx extract` | Extract MTP weights from Qwen checkpoint |
| `mlx use` / `mlx work` | Contextual next steps based on current state |
| `mlx paths` | Human-named task wizards |
| `mlx docs <name>` | Documentation viewer |

---

## 17. Known Issues and Workarounds

### Paste looping in TUI chat

TUI single-line input uses `getch()`. Pasting a string fires repeated character events.

**Workaround**: use `mlx chat` (CLI REPL) for paste-heavy sessions. `mlx execute` also handles paste via readline.

### Context bar absent from develop and TUI

`ctx [███░░]` only appears in `mlx chat`. Not in `mlx develop chat` or TUI chat overlay.

**Workaround**: `mlx context stack` shows the injected stack and total token count.

### openai_specs() excludes contrib/user tools

`fn_tools/__init__.py → openai_specs()` returns built-in tools only (ls/find/grep/read/write). Contrib tools (e.g., `chat`) are dispatched correctly by `call_tool()` but not surfaced in the spec list the server's tool-calling endpoint reads.

**Workaround**: add the contrib tool's spec explicitly to your request body, or patch `openai_specs()` to return `[t.openai_spec() for t in all_tools()]`.

### Minds corpus path is hardcoded fallback

Resolution order: `$MLX_MINDS_ROOT` → `<repo>/minds/` → `~/benchmarks/Work/brilliant_minds`. Fails silently if none exist.

**Workaround**: `export MLX_MINDS_ROOT=/path/to/brilliant_minds`

### TUI sidebar missing per-command flags

No way to set `--max-tokens`, `--context`, `--spec-decode` from the TUI sidebar.

**Workaround**: use CLI for flag-heavy invocations. TUI is for monitoring.

### Proxy token estimation is rough

`_estimate_tokens = len(text) // 4` (English average ~4 chars/token). Drifts on code or non-English text. Not load-bearing enough to fix immediately.

### Session autosave Watch mode not implemented

`cli.py:2447 — Mode B (WATCH session-autosave): TODO.` The watch variant of autosave is not yet implemented. Use `mlx pool autosave start` for the background daemon variant.

### MTP endpoints return 503 on Llama server

`/v1/mtp/chat/completions` returns 503 because no MTP bank is loaded for Llama. This is correct, not a bug.

---

## 18. Key Paths

| Resource | Path |
|---|---|
| User contexts | `~/.mlx/mind/contexts/` |
| Context stack | `~/.mlx/mind/contexts/.stack` |
| Bundled contexts | `mlxs/contexts/` |
| Contrib tools | `mlxs/fn_tools/contrib/` |
| User tools | `~/.mlx/mind/tools/` |
| Server logs | `~/.mlx/logs/serve-<alias>.log` |
| Shutdown log | `~/.mlx/logs/shutdown.jsonl` |
| Heartbeat log | `~/.mlx/logs/heartbeat.jsonl` |
| Watchdog log | `~/.mlx/logs/watchdog.jsonl` |
| Health log | `~/.mlx/logs/health.jsonl` |
| Pool registry | `~/.mlx/pools/<name>.json` |
| Pool safetensors | `/Volumes/X10 Pro/mlx/pools/<name>.safetensors` |
| Session JSON | `/Volumes/X10 Pro/mlx/sessions/<name>.json` |
| Project registry | `~/.mlx/projects/<name>/` |
| Mind database | `~/.mlx/mind/` |
| Default model marker | `~/.mlx/default_model` |
| Default context marker | `~/.mlx/mind/contexts/.default` |
| LoRA candidates queue | `~/.mlx/candidates.jsonl` |
| Watchdog pidfile | `~/.mlx/watchdog.pid` |
| Heartbeat pidfile | `~/.mlx/heartbeat.pid` |
| Brilliant minds corpus | `$MLX_MINDS_ROOT` or `~/benchmarks/Work/brilliant_minds` |
| Phase-lock experiment | `scripts/phase_lock_probe.py` + `docs/phase_lock.md` |
| Hofstadter baseline | `~/.mlx/hofstadter/baseline_2026-04-24_*.json` |

## Appendix: Model Aliases

| Alias | Model | Use case |
|---|---|---|
| `llama` | Llama-3.3-70B-Instruct 4-bit | **Active target**. Port 8081. |
| `llama-small` | Llama-3.2-3B-Instruct 4-bit | Draft for `--spec-decode llama-small` |
| `llama-tiny` | Llama-3.2-1B-Instruct 4-bit | Smaller draft |
| `qwen` | Qwen3.5-27B 4-bit | Dormant (MTP path) |
| `huihui` | Qwen3.5-27B abliterated | Dormant (no refusals) |
| `qwen-draft` | Qwen3.5-0.8B 4-bit | Draft for Qwen MTP |
| `qwen-tiny` | Qwen3-0.6B 4-bit | Tiny draft |
