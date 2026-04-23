# Quickstart

*Get productive in 5 minutes. Assumes shape-b is already running on :8082.*

## What is this thing?

`mlx` is a CLI around one long-running inference server (shape-b, your canonical
oracle). It has two surface-level ideas you need to know:

- **Context** — markdown blocks prepended to the system prompt. Stackable.
- **Pool** — a named KV cache, parked to drive between sessions. Lets you
  close your laptop and pick up mid-conversation days later.

Everything else — discourse, project, swarm, train — is glue on top.

## The three commands you use most

```bash
mlx use               # "what can I do right now?"  — contextual next steps
mlx paths             # "what are my options?"     — task-named wizards
mlx tui               # live dashboard            — servers, pools, context stack
```

If you remember nothing else, remember those three.

## First real thing — a discourse session

```bash
mlx discourse start --pool research --new --chat
```

First time: creates a pool named `research`, applies any stack you have set,
opens interactive chat. The KV cache fills as you converse.

When you're done:

```bash
<Ctrl-D>                                       # exit chat
mlx discourse stop --pool research --park      # save + evict from LRU
```

Next time:

```bash
mlx discourse start --pool research --chat
```

Warm resume — first turn has cache hits on everything you said last time.

## Check your work

```bash
mlx pool list                      # all pools + tokens + last-active
mlx pool info research             # detail on one pool
mlx context stack                  # what's injected into every chat
mlx memory                         # RSS + pressure snapshot
```

## When something feels off

```bash
mlx use                            # contextual suggestions based on current state
mlx memory health                  # zombies, duplicate loads, pressure
mlx status                         # running servers
```

## Where things live

| What | Where |
|---|---|
| Pool registry | `~/.mlx/pools/<name>.json` |
| Pool safetensors (parked KV) | `/Volumes/X10 Pro/mlx/pools/<name>.safetensors` |
| Session conversation history | `/Volumes/X10 Pro/mlx/sessions/<name>.json` |
| Project registry | `~/.mlx/projects/<name>/` |
| Context blocks | `~/.mlx/mind/contexts/*.md` |
| Context stack (global) | `~/.mlx/mind/contexts/.stack` |
| Guardian log | `~/.mlx/guardian.log` |
| TUI prefs | `~/.mlx/mind/tui.json` |

## Next

- `mlx docs discourse-loop` — the full loop end-to-end with what happens at each step
- `mlx docs pools` — pool architecture + lifecycle
- `mlx docs tui-guide` — TUI keybindings and panels
- `mlx paths` — wizards for tasks you don't want to type
