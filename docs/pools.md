# KV Pool Architecture

*Added 2026-04-23. Supersedes the server-mode sidecar experiment that preceded it.*

## Why

Early sketches split the workload into "training" and "oracle" server
regimes, each with its own process. Two copies of 70B weights in unified
memory to keep caches isolated is wasteful, and the isolation is fake:
training vs. oracle isn't a property of the compute substrate, it's a
property of the **KV cache entry** serving a given conversation.

One `mlx serve` process running with `--socratic` handles every workload
— discourse, project work, swarm — through **named KV cache pools** that
are activated and parked on demand against the shared LRU.

## Primitive

A **pool** is a named, parkable slice of the server's `LRUPromptCache`:

| Field          | Meaning |
|----------------|---------|
| `name`         | Registry key; also defaults as session name |
| `kind`         | `training` \| `oracle` \| `project` \| `ad-hoc` (listing only — no enforcement) |
| `model`        | Repo the cache was built against (layer counts must match to reload) |
| `project`      | Optional project association |
| `session`      | Conversation JSON source (defaults to the pool's own name) |
| `drive_path`   | Where the safetensors lives when parked |
| `tokens`       | Most-recent token count from last save |

Pools live client-side:

- Registry:    `~/.mlx/pools/<name>.json`
- Drive KV:    `/Volumes/X10 Pro/mlx/pools/<name>.safetensors` (drive-preferred; `~/.mlx/pool-kv/` fallback)

The **server knows nothing about pools**. All pool semantics are client-side
dispatch on top of `/v1/cache/{save,load,evict}` against a stateless serve.

## Lifecycle

```
   new  ──create registry entry (no KV yet)
    ↓
  activate  ──/v1/cache/load drive → LRU
    ↓
   chat  ──conversation fills the KV cache entry in the LRU
    ↓
   save  ──/v1/cache/save → drive (messages-scoped to THIS pool)
    ↓
   park  ──save + /v1/cache/evict (frees LRU slot, drive copy remains)
    ↓
  activate  ──/v1/cache/load drive → LRU (hot again)
```

`park` = save + evict. `evict` = evict only (no save). `remove` = unregister
(with `--delete-drive` to also drop the safetensors file).

## Command surface

```
mlx pool list
mlx pool new NAME --kind {training,oracle,project,ad-hoc} --model M [--project P] [--session S]
mlx pool info NAME
mlx pool activate NAME [--port P]    # load drive safetensors into LRU
mlx pool save NAME [--port P]        # /v1/cache/save with pool's messages
mlx pool park NAME [--port P]        # save + /v1/cache/evict
mlx pool evict NAME [--port P]       # /v1/cache/evict only (no save)
mlx pool remove NAME [--delete-drive]

mlx pool autosave start [--interval 180]   # background periodic-save daemon
mlx pool autosave stop
mlx pool autosave status
```

## Server-side addition: `/v1/cache/evict`

New endpoint in the vendored mlx-lm (`mlx-lm/mlx_lm/server.py`). Removes a
specific LRU entry without saving. Body forms:

```
{"messages": [...openai messages...]}   — evict the entry matching this conversation
{"tokens": [int, int, ...]}             — evict the entry keyed by these tokens directly
{}                                       — evict the most-recently-used entry
```

Returns `{evicted, tokens_dropped, entries_remaining}`. Pairs with
`/v1/cache/save` to implement `park`.

## Discourse (reshaped)

```
mlx discourse start --pool NAME [--new] [--kind K] [--model M] [--chat]
mlx discourse stop  --pool NAME [--park]
mlx discourse status
```

`start` ensures a server is up, activates the pool (loading drive KV if
present), applies the linked project's context stack, and optionally opens
an interactive chat session bound to the pool's session file. `stop` saves
the pool; `--park` also evicts.

## Projects (reshaped)

Projects are **name → model + context stack + optional linked pool**.
`project resume NAME` = apply stack + activate the linked pool. No
server-mode coupling.

```
mlx project new NAME --model M --stack a,b,c --pool POOL-NAME
mlx project resume NAME
mlx project save NAME            # delegates to `pool save` on the linked pool
mlx project info NAME
mlx project stack NAME <sub>     # edit the project's saved stack
```

## Swarm with prefix-sharing

`mlx swarm --pool NAME` prepends the pool's session messages to every
worker's prompt. All fan-out requests land on the same prefix in the LRU
→ prefix-matched cache hits instead of N independent prefills.

## Autosave

`mlx pool autosave start` spawns a detached subprocess that, every N
seconds (default 180), scans the registry for pools whose `last_saved_at`
predates `last_activated_at` and issues `pool save` for each. Pidfile at
`~/.mlx/pools/.autosave.pid`; log at `~/.mlx/logs/pool-autosave.log`.

Combined with manual `pool park`, this gives the "both auto-park and
manual park" pattern: auto-save keeps drive copies fresh for safety;
manual park is the explicit memory-freeing operation.

## Memory math

Budget: ~5–10 pools in realistic use, ~5 GB KV each = 25–50 GB total.
The LRU's `--prompt-cache-limit` default (50 entries) accommodates this
comfortably alongside turn-level entries; the drive backs everything
that isn't currently hot.

## What was removed

- `~/.mlx/modes/<pid>.mode` sidecar machinery — gone
- `--mode oracle|training` on `mlx serve` — accepted as a no-op for back-compat
- `mlx ensure-oracle` → renamed `mlx ensure-server` (no mode concept)
- Mode column and no-oracle warning in `mlx status`
- `prefer_mode` argument on `_resolve_server`
- "Cache pollution" warnings on cross-mode routing (impossible by construction
  once identity lives in the pool, not the server)

## Migration notes

- Existing `mlx project` entries that carried `mode` still work; the field
  is kept in the config for back-compat but no longer surfaced.
- `/v1/cache/evict` requires a server restart to become live. Servers
  started before this change will return 404 on evict requests until
  restarted.
