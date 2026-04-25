# Concepts — compressed

*The ideas this CLI is built on, one or two lines each.*

---

**Server** — One stateless `mlx serve` process (e.g. Llama-3.3-70B on :8081).
The compute substrate. Pass `--socratic` to emit per-request `internals.*_stats`
(opt-in, not default). Knows nothing about pools, projects, or sessions.

**LRU prompt cache** — Server-internal: trie of (model, token-prefix) → KV.
Prefix-shared across requests. Holds `--prompt-cache-limit` entries (64 here).

**Pool** — A named KV cache persisted as a `.safetensors` on drive.
Lives client-side. Loaded into the LRU on activate, written back on save.
Kinds: `discourse | oracle | project | ad-hoc` (listing-only tag).

**Session** — The conversation's message history as JSON. One file per session.
Used to reconstruct tokens so save/evict target the right LRU entry.

**Pool ≠ Session** — Session = what was said (text); pool = the computed
KV for that text. A pool usually points at a same-named session.

**Context** — A markdown block prepended to the system prompt.
Each carries YAML frontmatter (name, title, tokens, description, tags).

**Stack** — Ordered list of context names, injected in order.
Stored at `~/.mlx/mind/contexts/.stack` (global) or `<project>/config.json`.

**Project** — A named bundle of (model, stack, optional linked pool).
`mlx project resume NAME` = apply stack + activate the linked pool.

**Discourse** — A conversation lifecycle on top of a pool.
`start` loads KV + opens chat; `stop --park` saves KV + evicts from LRU.

**Oracle-style pool** — Minimal context, prefix-shareable across many requests.
Use with `mlx swarm --pool NAME` for fan-out queries that share the prefix.

**Park** — Save to drive + evict from LRU. Frees memory without losing state.

**Activate** — Load drive safetensors back into LRU. Warm resume.

**Autosave** — Background daemon that periodically saves any activated pool
whose drive copy predates its last activation. Survival insurance.

**Signals** — The 9 per-request forward-pass stats (`internals.*_stats`)
emitted only when the server was started with `--socratic`. Feed `mlx signals`
and `mlx zones` (5-zone neurotransmitter-analog map: GLU/GABA/ACh/NE/DA).

**Train candidates** — Turns where the dopamine-analog crossed a threshold.
Queued to `~/.mlx/candidates.jsonl` by `mlx train-candidates`.

**LoRA extraction** — `mlx train from-cache <safetensors>` stages a training
run seeded by a pool's KV + the candidate queue. Currently dry-run by default.

**Swarm** — Parallel prompts against the oracle. `--pool NAME` prepends that
pool's messages so all workers share a cache prefix.

**Guardian** — `mem_guardian.py` daemon; watches per-process RSS + system
VM. Can issue `/v1/cache/evict` relief under memory pressure.

---

**Two entry points if you forget everything**:
- `mlx use` — contextual next steps based on what's running right now
- `mlx paths` — human-named task wizards (start discourse, set up project, …)
