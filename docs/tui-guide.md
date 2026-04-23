# TUI Guide

`mlx tui` — live curses dashboard. Servers, memory, tasks, and the
context-stack editor with cross-checks. Your primary control surface
when you want to see state instead of typing for it.

## Launching

```bash
mlx tui
```

Quits on `q` / `Ctrl-C`. Refreshes every 2 seconds by default; press
`r` to force an immediate refresh.

## Layout

```
┌─ Header: title + clock + refresh countdown ────────────────────┐
│                                                                 │
│ ┌─ COMMANDS ─┬─ content ──────────────────────────────────────┐ │
│ │  sidebar   │  SERVERS / MEMORY / TASKS / CONTEXT STACK      │ │
│ │  ↑↓ nav    │                                                │ │
│ └────────────┴────────────────────────────────────────────────┘ │
│                                                                 │
└─ Footer: context-sensitive key hints ──────────────────────────┘
```

## Tab between focus zones

`Tab` switches between **sidebar** (command launcher) and **context
panel** (stack editor). The current-focus zone is highlighted.

## Sidebar

Vertically-organized commands. Three action modes:
- **capture** — runs the command, shows output in a scrollable overlay
- **chat** — opens an embedded chat session (no subprocess takeover)
- **serve** — prompts for a model, launches in background

Keys when sidebar is focused:
- `↑/↓` or `j/k` — navigate
- `Enter` — run the selected item
- `PgUp/PgDn` — scroll the server list pane

## Context-stack panel (the important one)

Two sections on the left, cursor moves through both:

- **STACK** — ordered, numbered 1..N. These are the blocks that get
  prepended to the chat's system prompt, in order.
- **AVAILABLE** — every other context block, alphabetical.

Right pane shows either:
- **Composed preview** — the full system message the model will see,
  with token count and % of 131K window in the header.
- **Cross-checks** — seven validations against the current stack.

### Keys when the panel is focused

| Key | Action |
|---|---|
| `↑/↓` | Navigate between stack + available |
| `Space` | On stack row → remove; on available row → append |
| `j/k` | Reorder WITHIN the stack (on stack rows); on available rows just navigates |
| `d` / `Del` | Remove the current stack entry |
| `p` | Toggle right pane: composed preview ↔ block preview |
| `c` | Cycle cross-check detail focus |
| `P` | **Cycle stack scope**: global → projectA → projectB → ... → global |
| `x` | Clear the current-scope stack |
| `Enter` | Open chat with the current stack as system message |
| `PgUp/PgDn` | Scroll the preview pane |

### Scope indicator

Panel header shows the current scope:

- `CONTEXT STACK (global)` — edits `~/.mlx/mind/contexts/.stack`
- `CONTEXT STACK (project:NAME)` — edits that project's `config.json` stack

Press `P` to cycle. The cyan header when project-scoped makes it obvious
you're not editing the global default.

## The seven cross-checks

Toggle to the cross-check pane with `p`; focus one with `c`.

1. **budget** — total tokens vs 131K window. Green < 10%, yellow 10–50%, red > 50%.
2. **frontmatter** — every stack entry has valid `name`, `title`, `tokens`, `description`.
3. **stale-source** — original source file's mtime is newer than the local reformatted copy. Catches import drift.
4. **duplicates** — pairwise description substring match ≥ 25 chars. Catches unintended redundancy.
5. **ordering** — behavioral blocks (tags: behavior/doctrine/protocol) should come last so they bind most recently. Fires when one precedes a non-behavioral block.
6. **redundancy** — identical 80+ char paragraphs appearing across multiple entries.
7. **tag-conflict** — known antagonistic combos + > 2 behavioral blocks simultaneously.

Green ✓ = passed. Yellow ! = warning. Each check has detail lines you can read by focusing it with `c`.

## What the TUI does NOT do (by design)

- **Does not** take over curses for subprocess output (subprocess captures stream into a scrollable overlay instead).
- **Does not** let you edit the text of context blocks directly — use `mlx context edit NAME` for that (opens `$EDITOR`).
- **Does not** bring up or tear down servers (use `mlx ensure-server` / `mlx stop`).
- **Does not** activate pools directly yet — use `mlx discourse start --pool NAME` for that.

## Mental split

- **`mlx tui`** = observation + stack composition
- **CLI commands** = lifecycle actions (serve, activate, park, chat)
- **TUI keybindings** = fast mutation of the stack you see

Good pairing: have `mlx tui` open in one terminal, run chat / pool / discourse commands in another. The TUI refreshes and shows you the state change.

## Config

TUI preferences persist to `~/.mlx/mind/tui.json`:

```json
{"preview_mode": "composed", "check_view": 3, "project": null}
```

- `preview_mode` — `composed` (default) or `single`
- `check_view` — which cross-check is currently focused (0–6)
- `project` — null for global scope, or a project name

Edit by hand if you want a specific default boot state; the TUI saves
after every `p` / `c` / `P` press.
