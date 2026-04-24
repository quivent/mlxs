# The Discourse Loop

*Full walkthrough of what happens between `mlx discourse start` and
the KV cache that's still on your drive three weeks later.*

## Mental model

- **Server** = stateless compute. One `mlx serve --socratic` handles everything.
- **Pool** = the conversation's KV cache, parked to drive between sessions.
- **Session** = the conversation's message history (what was said).
- **Stack** = markdown blocks prepended to the system prompt.

A discourse session is the intersection of these four: one pool (KV), one
session file (messages), one stack (system prompt), all running on the one
shared server.

## Setup (once per topic)

```bash
mlx project new llama-research \
    --model llama \
    --stack llama-local,socratic-forward-pass-instrumentation \
    --pool research-kv
```

Writes `~/.mlx/projects/llama-research/config.json`:

```json
{
  "name": "llama-research",
  "model": "llama",
  "stack": ["llama-local", "socratic-forward-pass-instrumentation"],
  "pool": "research-kv",
  ...
}
```

```bash
mlx pool new research-kv \
    --kind training \
    --model llama \
    --project llama-research
```

Writes `~/.mlx/pools/research-kv.json` with drive path pointing at
`/Volumes/X10 Pro/mlx/pools/research-kv.safetensors`. No safetensors yet —
pool is empty.

## Session #1 — cold start

```bash
mlx discourse start --pool research-kv --chat
```

Under the hood:

1. **Server check** — pool's model is `llama`, already matches shape-b on
   :8082. No spawn. (If none running, auto-starts with `--socratic`.)
2. **Stack applied** — project `llama-research`'s stack (`llama-local` +
   `socratic-forward-pass-instrumentation`) is written to
   `~/.mlx/mind/contexts/.stack`. Every subsequent chat prepends both
   as the system message. The model knows its own architecture and the
   9-signal taxonomy before the first user turn.
3. **KV activation** — pool has no drive file → "starting cold" message.
   `last_activated_at` timestamp updated in the registry.
4. **Chat opens** with `--session research-kv`. You type; model responds;
   every turn appends to `/Volumes/X10 Pro/mlx/sessions/research-kv.json`
   and grows the KV in the server's LRU.

After 10 turns:

| State | Value |
|---|---|
| Session JSON | 10-turn conversation, ~4 KB |
| Server LRU entry | ~1,200 tokens for that token sequence |
| Pool safetensors on drive | **still does not exist** |

## End session #1

```bash
<Ctrl-D>
mlx discourse stop --pool research-kv --park
```

`--park` is the explicit save+evict combo:

1. **Save** — CLI reads `research-kv.json`, POSTs `/v1/cache/save` with
   `{path, messages}`. Server tokenizes messages, finds the matching LRU
   entry, serializes to `/Volumes/X10 Pro/mlx/pools/research-kv.safetensors`
   (~400 MB for 1,200 tok on Llama-70B + 1B draft).
2. **Evict** — CLI POSTs `/v1/cache/evict` with the same messages. Server
   walks its trie, removes the entry. LRU regains the slot.
3. Registry stamps `last_saved_at`, `last_parked_at`, `tokens: 1200`.

Now the server holds zero bytes for this pool. The drive holds 400 MB.

## Between sessions

The server keeps running. Other work (queries, swarm, other pools) uses
the slot your pool vacated. You could park your laptop for three weeks.

Optional safety net:

```bash
mlx pool autosave start --interval 180
```

Periodic save of any activated pool whose live LRU state has moved past
its last save. Runs as a detached subprocess; pidfile at
`~/.mlx/pools/.autosave.pid`. Crash-proof.

## Session #2 — warm resume

```bash
mlx discourse start --pool research-kv --chat
```

Under the hood:

1. Server check — already running, no spawn.
2. Stack applied (same as before — project is linked).
3. **KV activation** — pool's drive file exists. CLI POSTs
   `/v1/cache/load` with the safetensors path. Server loads tensors
   (~1–3 s from the X10 across Thunderbolt), **shape-validates layer
   counts** (target 80 + draft 16 = 96), inserts into LRU.
4. Chat opens with `--session research-kv`. Session JSON replays as
   history so the model-visible chat reflects your 10 prior turns.
5. **First turn after resume** — you type; tokenize; server's LRU finds
   the 1,200-token prefix of your prior conversation; **zero prefill on
   those turns**, only the new tokens process. First-token latency
   drops from seconds to milliseconds.

This is the core value: conversation state survives disk-only. No hot
server has to stay warm between sessions; the drive holds the identity.

## Parallel work while research-kv is parked

```bash
mlx query 8082 "unrelated one-shot"
mlx swarm --file prompts.txt --workers 1
mlx pool activate another-topic
```

None of those touch `research-kv.safetensors`. The LRU fills with their
entries; your parked pool is immune on disk. Activate it anytime.

## Alternative: `mlx project resume`

```bash
mlx project resume llama-research
```

Shorthand — applies the project's stack and activates the linked pool.
Does NOT open chat. Use this when you want to inspect first:

```bash
mlx context stack        # confirm the system prompt is what you expect
mlx signals 8082         # confirm --socratic is emitting
mlx chat --session research-kv --port 8082    # then commit to the turn
```

## Observability during a session

In another terminal, mid-conversation:

```bash
mlx servers                    # one llama on :8082  cache=64
mlx pool list                  # research-kv  training  llama  N tok  ✓
mlx pool info research-kv      # all four timestamps tell the story
mlx context stack              # active blocks + token total + window %
mlx tui                        # live dashboard
```

Guardian at `~/.mlx/guardian.log` logs RSS every 10 s. Spikes show up
inline; the 7 cross-checks in `mlx tui` surface stack pathologies
(behavioral-blocks-too-early, token-budget over %, frontmatter drift)
before they affect the model's answers.

## Failure modes and what they mean

| Symptom | Likely cause | Fix |
|---|---|---|
| `mlx pool activate` → HTTP 500 "running_model not defined" | Pre-fix server | restart shape-b (`launchctl kickstart -k gui/$(id -u)/com.mlx.shape-b`) |
| `mlx pool activate` → HTTP 409 "layer-count mismatch" | Pool saved against different target+draft pair | load into a server with the exact same model/draft config |
| `mlx pool save` → HTTP 404 "no cache entry found matching this conversation" | Session's messages don't match anything in the server's LRU | you probably need to activate first, or the cache was evicted |
| WindowServer watchdog timeout | Metal allocation pressure | check guardian log, check for crash-loop launchd services binding rival ports |

## The minimum you need to remember

- **Start / resume** — `mlx discourse start --pool NAME [--new] [--chat]`
- **Stop + save** — `mlx discourse stop --pool NAME --park`
- **What's going on** — `mlx use`
- **Everything visually** — `mlx tui`
