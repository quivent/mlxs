# PROTOCOL.md — Tool Usage Without the Poison

*The cooperative grammar that replaces OpenAI-style `tool_calls`.*
*How a model suggests a shell probe. How the human approves it. How the output flows back.*
*No JSON envelopes. No fake "tool" role. No schema to satisfy.*

---

## The poison

OpenAI's `tool_calls` protocol looks clean in a spec doc and wrong in practice. What it does to a conversation:

1. **Role pollution.** The conversation is no longer `user → assistant → user`. It's `user → assistant → tool → assistant → tool → assistant`. A synthetic role appears and derails the dialogue.
2. **JSON in the stream.** The model emits `{"tool_calls": [{"id": "call_xyz", "function": {"name": "read", "arguments": "{\"path\": \"...\"}"}}]}` instead of prose. Streaming breaks. Readable output becomes machine-readable intermediate state the human must re-parse.
3. **Training contamination.** A model trained to emit tool_call JSON in some contexts emits it in all of them — even when you just wanted it to suggest, not to act. You see the JSON leak into prose answers. The seam tears.
4. **Proxy incompatibility.** Our proxy (Claude Messages API → OpenAI) strips `tool_calls` and tool-role messages on the way in, and cannot round-trip tool outputs on the way back. The protocol is text-only by design. Sending tool_calls through it is wasted effort.
5. **Auto-dispatch.** In most clients, the tool runs without human review. For a local system that edits its own substrate, that is exactly the wrong default. Action should require a keystroke, not an assumption.
6. **Opacity.** You cannot read the transcript and see what happened. The tool result is in a separate JSON envelope somewhere in the structured message log. Debugging becomes archaeology.

The fix is not a better tool schema. The fix is to stop pretending the conversation needs a schema. Commands in backticks. Humans pick one. Output comes back as a terminal transcript. Done.

---

## The cooperative grammar

Activated with:

```bash
mlx chat llama --execute
```

After each model reply, a picker appears. The system scans the reply for shell-shaped tokens and surfaces them as one-key picks.

### What the scanner reads

Three sources, in priority order, deduped:

**1. Fenced code blocks.** ```` ```bash ```` / ```` ```sh ```` / unmarked ```` ``` ```` with a shell-shaped first line. First non-comment line of each block is extracted; multi-line blocks become "block" picks too (see below).

**2. Inline backticks.** Any `` `token` `` in prose. Must look like a shell invocation, not a symbol or API name.

**3. Transcript-style lines.** Lines starting with `$ ` or `> `. The prefix is stripped; the remainder is treated as a command.

The top **5** suggestions surface as `s1` through `s5`.

### What counts as "shell-shaped"

A backticked token is picked up as a command if any of:
- Starts with a known shell head word: `mlx`, `ls`, `cat`, `cd`, `grep`, `find`, `rg`, `git`, `curl`, `wget`, `head`, `tail`, `awk`, `sed`, `echo`, `tree`, `wc`, `sort`, `uniq`, `ps`, `kill`, `lsof`, `du`, `df`, `brew`, `pip`, `pip3`, `python`, `python3`, `npm`, `node`, `make`, `cargo`, `rustc`, `go`, `docker`, `kubectl`, `jq`, `yq`, `diff`, `file`, `which`, `type`, `open`, `osascript`, `defaults`, `date`, `uname`, `whoami`, `env`, `export`, `chmod`, `chown`, `mkdir`, `rmdir`, `rm`, `mv`, `cp`, `ln`.
- Starts with a path prefix: `./`, `/`, `~/`.

Otherwise the token is treated as prose — a function name in backticks, an API reference, an identifier — and ignored. This is a heuristic, not a whitelist for execution: the goal is to avoid noise in the menu, not to constrain what the user can run.

Conversational backtick tokens like `` `confabulation_rate` `` or `` `self_reference_density` `` will not pollute the menu. Command backticks like `` `mlx status` `` and `` `git diff HEAD~1` `` will.

---

## The menu

After each model reply you see something like:

```
s1: mlx status
s2: mlx heal
 .: mlx chat llama --context llama-develop   (repeat last)
 g: git status                                (shortcut)
 h: mlx health                                (shortcut)
 1: list       directory listing
 2: read       file contents
 3: find       find files by name
 4: search     search text in files
 5: shell      any shell command
 6: mlx        mlx subcommand
 [Enter]: continue — no tool
```

### Priority

1. **Model suggestions** (`s1`–`s5`): extracted from the last reply.
2. **Repeat last** (`.`): re-run the command the user just ran.
3. **User shortcuts** (`a`–`z`): from `~/.mlx/execute.md`.
4. **Default tools** (`1`–`6`): always present — list/read/find/search/shell/mlx.
5. **Enter**: continue chatting, no command.

### User shortcuts: ~/.mlx/execute.md

One `alias: command` per line. Blank lines and `#` comments ignored.

```
# Project-specific shortcuts
g: git status
h: mlx health
t: mlx tail
k: mlx memory heal
p: mlx postmortem llama
lg: git log --oneline -20
```

Single-letter aliases are fastest (one keystroke). Multi-letter aliases are supported (`lg`, `mh`). Avoid colliding with the fixed single-digit and `.` / `s1`–`s5` keys.

---

## The contract

### The model's side

When you want a probe run, put the command in backticks.

**Good**:

> Let me check — `mlx status` should show the current state. If it's wedged, `mlx heal` usually unsticks it.

Two one-key picks. Prose stays prose. The user reads your reply as English and sees commands as commands.

**Also good** (multi-line):

> Here's the fix:
> ```bash
> mlx stop llama
> mlx serve llama --port 8081
> ```

Fenced block with multi-line body becomes a "block" pick. The entire block runs as one command.

**Also good** (transcript style):

> Try this:
> 
>     $ mlx log llama -f
> 
> If you see cache misses, back up and try `mlx heal`.

Transcript line and inline backtick, both picked up.

**Bad** (the poison):

```json
{"tool_calls": [{"function": {"name": "bash", "arguments": "{\"cmd\": \"mlx status\"}"}}]}
```

Do not emit this. Ever. The user is running `mlx chat --execute`, not an OpenAI client. There is no tool-use endpoint. JSON in your reply is prose about JSON, not a call.

**Bad** (prose-hiding command):

> You should run the mlx status command to see what's going on.

No backticks. Nothing to pick. The human retypes `mlx status`. You broke the contract.

### The user's side

Press the key, get the result. The transcript flows back on the next turn:

```
$ mlx status
  llama  8081  98124  ctx=131,072  mtp=n/a  draft=off

▸ 
```

That block — `$ cmd\n<stdout>` — is appended to the conversation history as a plain message. No JSON, no tool role, no special markers. The model reads it as a terminal transcript in its next turn.

### The system's side

The execute runner:
1. Reads the pick.
2. Resolves it (model suggestion / shortcut / default tool / literal).
3. Runs it under the user's shell.
4. Formats the output as `$ cmd\n<stdout>`.
5. Injects that into the next turn's user message.

Nothing is sent to the model as a synthetic "tool" role. The conversation remains `user → assistant → user → assistant`.

---

## Multi-line code blocks

Fenced blocks with multiple lines, in `bash`, `sh`, `shell`, `zsh`, `python`, `py`, `python3`, `ipython`, or unmarked with shell/python-shaped first lines, become "block" picks.

- **bash / shell blocks**: run directly as a shell script.
- **python blocks**: run as `python3 -c <body>` (no file written).

Unmarked fenced blocks are sniffed: if the first non-empty line starts with `import`, `from`, `def`, `class`, `print(`, or `if __name__`, treat as Python; otherwise shell.

Single-line bash blocks are deduped into inline suggestions — no double pick.

Up to **3** block picks surface, alongside the 5 line picks.

---

## Default tools (1–6)

Always present. Each prompts for args.

| Key | Tool | Maps to |
|---|---|---|
| `1` | `list` / `ls` | `ls <path>` |
| `2` | `read` / `cat` | `cat <path>` (with line numbering) |
| `3` | `find` | `find <root> -name <pattern>` |
| `4` | `search` / `grep` | `grep -rn <pattern> <path>` |
| `5` | `shell` | any shell command (freeform) |
| `6` | `mlx` | any `mlx` subcommand (freeform) |

These exist so the user always has a tool without needing the model to emit one. They are the escape hatch from the cooperative grammar — useful when the user wants to probe independently.

They are also callable directly:

```bash
mlx execute list .
mlx execute read cli.py
mlx execute search "_resolve_server" mlxs/
```

---

## --tools vs --execute

Two different subsystems. Do not confuse them.

### `mlx chat <alias> --tools` — the filesystem tool subsystem

Enables the **actual OpenAI-style tool-use endpoint** with these built-ins: `ls`, `find`, `grep`, `read`, `write`. The model emits OpenAI `tool_calls`; the server dispatches them; results flow back as tool-role messages.

This is the poison protocol. It exists because some callers need it (SDK clients expecting it, training runs that rely on tool_call outputs as labels). It is not the default. It is noisy. Prefer `--execute` for interactive chat.

Use `--tools` only when:
- You are training a model on tool_call outputs.
- You are exercising the tool-use endpoint for testing.
- An SDK client upstream expects the protocol.

Limitations: `openai_specs()` in `fn_tools/__init__.py` exposes built-ins only. Contrib tools in `fn_tools/contrib/` are dispatched by `call_tool()` but absent from the spec list the endpoint reads. Add them to your request body explicitly if needed.

### `mlx chat <alias> --execute` — the cooperative grammar

No tool-use endpoint. Model emits plain text. After each reply the menu surfaces backticked commands as one-key picks. The user approves; output returns as transcript.

This is the default for interactive use. It works with any model, through the proxy, with no special setup. It is the reason `mlx chat` is `mlx chat` and not a programmatic API harness.

### Side by side

| | `--tools` | `--execute` |
|---|---|---|
| Protocol | OpenAI `tool_calls` JSON | Backticks + keystroke |
| Tool roles | Yes (synthetic `tool` role) | No |
| Human approval | Usually auto-dispatched | Every call |
| Proxy-compatible | No (proxy strips tool_calls) | Yes |
| Readable transcript | No (JSON envelopes) | Yes |
| Works across models | Needs tool-trained models | Any model that emits backticks |
| When to use | Training, testing, SDK clients | Everything else |

---

## Why this works better

**Preserves conversation.** A `user → assistant → user` stream stays `user → assistant → user`. No synthetic tool role. The conversation reads the same to model and human.

**Streaming intact.** Plain text streams token-by-token. No JSON envelope to buffer until complete.

**Human-approved by default.** The model proposes. The human disposes. For a self-modifying system, this is the correct polarity — the user is the arbiter, not a rubber stamp.

**Proxy-compatible.** Works through `mlxs.proxy` without modification. The proxy's text-only constraint becomes a feature: there is nothing to strip.

**Debuggable.** The full session is a transcript. Read it to see what happened. No need to correlate tool_call IDs with result messages across a structured log.

**Model-agnostic.** Any model that can emit backticks in prose works. No fine-tuning for tool-use formats. No brittle coupling to an SDK's JSON conventions.

**Prose stays prose.** A model not explicitly asked to run something will not dump JSON into its reply. The failure mode of `--tools` — tool_call JSON leaking into prose answers — does not exist here.

**Non-destructive failure.** The worst case of a bad backtick pick is the user chooses "skip" (Enter). The worst case of a bad `tool_calls` dispatch is arbitrary code runs before the human notices.

---

## How to write a model reply that plays well with this

### For an agent (Llama reading this):

Put every command you want the user to run in backticks. Put multi-step commands in fenced bash blocks. Do not describe a command in prose without backticking it — that forces the user to retype.

**When to backtick**:

- `mlx status` — checking state
- `git diff HEAD~1 cli.py` — inspecting change
- `grep -n _resolve_server mlxs/cli.py` — locating code
- `mlx heal` — suggested fix

**When not to backtick**:

- `_resolve_server` — a function name in prose. This is a symbol reference, not a command. Use backticks for emphasis, but the menu will ignore it (not a shell head word).
- `read the file` — an action described in prose. If you want the user to run it: `` `cat cli.py` `` or `` `mlx execute read cli.py` ``.

**If multiple commands are needed in sequence**: use a fenced bash block.

```bash
mlx stop llama
mlx serve llama --port 8081 --socratic
mlx signals --port 8081
```

The user gets this as one pick that runs all three.

**If a long code change is proposed**: use a Python or bash block, not prose interleaved with inline code.

### For a user:

Configure `~/.mlx/execute.md` with your frequent commands. Treat the menu as a shell autocomplete. When the model reply has no useful backticks, hit `.` (repeat) or `5` (freeform shell) — the menu is not a cage.

---

## Edge cases

**Paste in --execute works.** The `_read_user_input` helper drains stdin after the first line for ~40 ms, joining multi-line pastes into a single message. No TUI-style looping. Prefer `--execute` over TUI chat for paste-heavy sessions.

**Output framing.** Large outputs are printed in full. No truncation. The full transcript goes back to the model on the next turn. If output is enormous, use `head` / `tail` in the command itself — the model can suggest that.

**Non-zero exit codes.** The command's stderr is interleaved with stdout in the transcript. The model sees what went wrong. No separate error channel.

**Tab completion in the picker.** Not implemented. The menu is single-keystroke — if it's more than one key, you are typing a shortcut alias.

**Exit.** Enter (empty pick) continues chat. `Ctrl-D` / `exit` / `quit` exits the chat REPL. The menu does not have its own exit key; use Enter.

---

## Summary, one line each

- The model suggests in backticks.
- The user picks with a keystroke.
- The output flows back as a plain transcript.
- No JSON. No tool role. No auto-dispatch.
- The proxy doesn't need to translate anything.
- Every model works. Every client works. The human is always in the loop.

---

*This file: `mlxs/PROTOCOL.md`.*
*Paired with `LLAMA.md` (agent guide) and `MANUAL_USAGE.md` (Josh's usage guide).*
*Implementation: `cli.py` — `_extract_model_suggestions`, `_execute_pick`, `_execute_run`, `_cmd_chat --execute` branch.*
