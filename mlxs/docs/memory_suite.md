# Memory Command Suite

*Added 2026-04-23. Extends `mlx memory` from a 3-subcommand summary into a
full pool- and thread-aware diagnostic toolkit.*

## Why

The original `mlx memory {health,heal,inspect}` triplet covered the live
process snapshot, but it missed everything that isn't visible at a single
instant: pool/registry drift, KV cache vs. server divergence, Metal wired
leak, short-lived thrashed server processes, thread state, drive
availability. This suite fills those gaps.

## Command map

```
  mlx memory                   summary bar + subcommand catalog
  mlx memory health            pressure, zombies, duplicate loads
  mlx memory heal [flags]      stop zombies | prune orphans | rebind drive
  mlx memory inspect           top python processes hiding in "Other"

  mlx memory live              full-screen: system + RSS + KV + threads + CPU
  mlx memory watch             simpler RSS/wired/free tracker (--json)
  mlx memory diff              snapshot/compare memory state across sessions
  mlx memory leak              monotone-growth classifier for server RSS
  mlx memory wired             Metal wired-memory growth vs. baseline

  mlx memory pools             audit pool registry for drift and orphans
  mlx memory kv                reconcile /v1/cache/status with pool registry
  mlx memory drive             drive mount + writability + affected pools
  mlx memory forecast <t>      predict impact of `pool activate` or `serve`

  mlx memory guardian          mem_guardian summary / start / stop / tail
```

Core commands (`health`, `heal`, `inspect`) live in `cli.py`. The rest are in
`memory_ext.py` and dispatched from `_cmd_memory` via a single lookup table.

## Design rules

1. **Read-only by default.** All mutation happens through `memory heal`
   flags — no subcommand under `memory` modifies state except the snapshot
   file (`diff save`) and the baseline file (`wired baseline`).
2. **Missing state is an answer, not an error.** Running `memory pools` on
   a host with no pools says so and exits cleanly.
3. **Exit codes compose.** Each command returns non-zero when it surfaces
   an issue. Use with `&&`/`||` in scripts.
4. **Graceful server probing.** Commands that hit `/v1/cache/*` endpoints
   use short timeouts and degrade to "unreachable" rather than stalling.

---

## Subcommand reference

### `mlx memory`

Default summary. Renders the unified-memory bar (MLX RSS / Other / Wired /
Compressed / Free) plus per-server RSS and lists every subcommand.

### `mlx memory health`

One-shot assessment: memory pressure class (`normal` / `tight` / `critical`
— from free-% and swap use), zombie servers (process with port but no
`/health` response), duplicate model loads (same alias × N processes).

Exit code: 0 if `normal` and no issues; non-zero otherwise.

### `mlx memory heal [--all] [-9] [--dry] [--prune-orphans] [--rebind-drive]`

Mutating cleanup. Without flags: stops stuck CLIs, zombie servers, and
duplicate-model servers (keeping the lowest pid).

- `--all` also stops healthy servers.
- `-9` / `--kill` escalates to SIGKILL.
- `--dry` prints the plan without acting.
- `--prune-orphans` deletes safetensors in pool dirs that no registry entry
  claims (skips macOS `._*` metadata files).
- `--rebind-drive` rewrites registry entries that point at an unmounted
  drive so they use the home fallback. No-op if the drive is mounted.

### `mlx memory inspect [--top N] [--all]`

Breaks down the "Other" bar segment. Lists top python-ish processes by RSS
that aren't MLX servers — helps explain where your "not MLX" memory went.

### `mlx memory live [--interval N] [--history N] [--threads N] [--sections LIST] [--once]`

Full-screen dense dashboard. Six titled sections packed with ~130 data
points per frame:

```
mlx memory live   19:25:02   refresh=1.0s   width=100   uptime 48m   frame 5   Ctrl-C to exit

══ SYSTEM ───────────────────────────────────────────────────  128 GB total   16 cores
  memory   [██████████████████████████████████████████████████]   ● normal
           ■ mlx 38.4  ■ other 68.7  ■ wired 4.1  ■ comp 0.0  ■ free 16.0   GB
  load     1m 6.04   5m 7.32   15m 8.10   swap 0.0 GB   guardian running
  paging   in 15.0 MB/s  out  0.0 MB/s   swap in 0 p/s  out 0 p/s   comp ratio 1.00x
  mlx      1 server(s)   14 threads   rss 38.4 GB   cpu 0.0% (0.0% of 16c)

══ TRENDS ───────────────────────────────────────────────────  last 5/32 samples
  free   ▁█▂▂▆   16.0 GB    [15.8..16.0]  Δ+0.09
  wired  ▇▁▁█▁    4.1 GB    [4.1..4.4]   Δ-0.28
  swap   ▅▅▅▅▅    0.0 GB    [0.0..0.0]   Δ+0.00
  mlx    ▅▅▅▅▅   38.4 GB    [38.4..38.4] Δ+0.00
  cpu%   ▅▅▅▅▅    0.0%      [0.0..0.0]   Δ+0.00

══ SERVERS ──────────────────────────────────────────────────  1 running
  llama   pid=73921  port=8082   up 06:43   pri 20   stat S
    model    mlx-community/Llama-3.3-70B-Instruct-4bit   draft mlx-community/Llama-3.2-1B-Instruct-4bit   socratic  mtp  cache-limit 64  draft-tokens 4
    rss      [██████░░░░░░░░░░░░░░░]   38.4 / 128 GB (30%)   vsz 499 GB
    kv       [░░░░░░░░░░░░░░░░░░░░░]   0/64 entries  0.00 GB  0 tok
    threads  ··············  14 (S:14)
    io/fd     316 fds   2 sockets  1 active   faults 0 min/s  0 maj/s   cpu 0.0%
      rss    ▅▅▅▅▅  38.4 GB   [38.4..38.4]  Δ±0.00
      cpu%   ▅▅▅▅▅   0.0%     [0.0..0.0]    Δ±0.00
      tokens ▅▅▅▅▅      0     [0.0..0.0]    Δ±0.00
    top threads (all idle):
      t0                0.0%  S  pri=20T  user=0:00.00
      ...

══ POOLS ────────────────────────────────────────────────────  3 registered   1 active   0 parked
  name         kind        model    tokens  last-save   status
  smoke        ad-hoc      llama         0  never       cold missing
  smoke-llama  training    llama        46  34m ago     active ok

══ GUARDIAN ─────────────────────────────────────────────────  window 10m
  running   last event 2s ago
  events   discovered=3  gone=1  spike=1  start=2  stop=1  warn=13
  health   no thrash  spikes 1
```

**Sections** (default all; override with `--sections header,system,trends,servers,pools,guardian`).  Each server block also gains a per-server **SIGNALS** sub-block when the server was started with `--socratic`:

- **HEADER** — clock, refresh cadence, terminal width, system uptime, frame counter
- **SYSTEM** (4 rows)
  - `memory`  stacked proportional bar (mlx/other/wired/comp/free) + pressure dot
  - `load`    1m/5m/15m load averages (red when >1.5× ncpu, yellow >0.8×, else green) + swap + guardian state + psutil divergence note
  - `paging`  page-in/out MB/s + swap-in/out p/s + compressor ratio
  - `mlx`     aggregate: server count, total threads, total RSS, total %CPU
- **TRENDS** — 5 stacked sparklines with current value, min..max range, and Δ from last sample: `free`, `wired`, `swap`, `mlx` (total RSS), `cpu%` (MLX aggregate as fraction of total cores)
- **SERVERS** — per server:
  - header: alias, pid, port, uptime, priority, stat
  - model line: repo tail, draft model, flags (`socratic`/`mtp`/`no-mtp`/`cache-limit N`/`draft-tokens N`)
  - `rss`    fill bar vs total system memory + VSZ
  - `kv`     LRU fill bar + entries/max + bytes + tokens
  - `threads` one-glyph-per-thread strip + count + state breakdown
  - `io/fd`  open FDs, IP sockets, established connections, page-fault rates, %cpu
  - three mini-sparklines: rss, cpu%, tokens
  - **signals** (only when `--socratic`): zone summary + last-token metrics. See below.
  - top-N threads with CPU bars, priority, cumulative user time
- **POOLS** — inline registry table: name / kind / model / tokens / last-save age / status (active|parked|cold) + drive flag (ok|missing|offline)
- **GUARDIAN** — last 10 min summary from `~/.mlx/guardian.log`: event-kind histogram, thrash count, spike count, kill count, last-event age

**Thread-state glyph legend:**

| Glyph | State | Meaning |
|---|---|---|
| `█` green  | R | running |
| `·`        | S / I | sleeping or idle (normal for workers) |
| `▓` red    | U | uninterruptible wait — blocked / leak signal |
| `▒` yellow | T | stopped |
| `!` red    | Z | zombie |

**CPU bars** use ⅛-block partial characters (24-cell wide). Red ≥80%,
yellow ≥40%, else dim.

**Layers block — per-layer KV profile.**

```
    layers    80 layers  from 2,431 tok LRU entry
      keys    ▂▂▂▃▃▃▃▃▃▄▄▄▄▄▄▅▅▅▅▅▅▅▅▆▆▆▆▆▆▆▇▇▇▇█▇▇▇▇▇▇▆▆▆▆▆▅▆▅▅▆▅▄▄▄▅▄▄▄▄▃▄▃▃▃▃▃▃▂▂▂▁▂▂▁▂▁▁▁▁  μ 0.348  peak L34 0.618
      values  ▂▂▃▃▃▂▃▃▃▃▄▄▄▅▅▄▄▅▅▅▅▅▆▅▆▆▇▆▆▇▆▇▇▇█▇▇▇▇▇▇▆▇▆▆▅▆▆▆▅▅▅▆▅▄▄▄▅▄▄▄▄▃▃▃▂▂▃▂▃▂▂▂▂▂▁▁▁▁▁  μ 0.362  peak L34 0.681
      max|·|  ▃▃▃▄▄▄▄▄▄▅▅▅▆▆▆▇▇▇▇▇▇▇▇█████▇▇▇▇▇▇▆▆▆▆▆▆▅▅▅▄▄▄▄▃▃▃▃▂▂▂▂▂▂▂▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁  peak 17.42
      Δ keys  ▲▲····▼▼▲··▼▲·▼▼▼▲▼▼····▼▼·▲▲·▼··▼▼▲····▼▲▼▲▼·▲···▼·▲·▲·▼▼▲▲···▼▼▼··▲▼▲▲▲··▼▼▼·▲  avg +0.002
      movers  L23 +0.124  L55 -0.089  L7 +0.067  L41 +0.045  L12 -0.038
      hot k   L34 0.618  L33 0.584  L35 0.561  L32 0.547  L36 0.523
      last tok ' you'  entropy 1.23  ppl 3.42  conf 0.67
```

What you're looking at:

- **keys / values profiles** — one glyph per layer. The shape *is* the
  model's current state. Peaks tell you which layers are carrying the
  most attention mass in the most-recent conversation; valleys tell you
  which are quiet.
- **max|·| profile** — peak KV magnitude per layer. Outlier layers show
  up here even when their means look similar.
- **Δ keys strip** — frame-over-frame per-layer delta. `▲` red = up,
  `▼` green = down, `·` dim = stable. Easy to see *which* layers just
  moved.
- **movers** — the top 5 layers by |delta| with signed value.
- **hot k** — the 5 hottest layers by mean_abs_k right now.
- **last tok** — decoded token + entropy / perplexity / confidence.

The "free poll" mechanic:

- Each frame issues `GET /v1/cache/layers`. The server walks the most
  recent LRU entry (`pc._lru[-1]`) and runs `mx.abs(k).mean()` /
  `.max()` / `.std()` per layer — that's L=80 reduction kernels over
  *already-resident* tensors. No forward pass. No weight loads. Much
  cheaper than a token of generation.
- Reflects **real workload**: the LRU entry populated by the user's own
  prompts and chats. The monitor is a mirror, not a driver.
- Works on any server (no `--socratic` required for layer data). The
  last-token row only appears when the server also has
  `state.last_internals` populated (socratic full mode, tokenized /
  speculative endpoints).
- States: "80 layers from 2431 tok LRU entry" when live, "LRU empty —
  waiting for real traffic" when the server just started, "endpoint
  unavailable" for stock / pre-fork servers.

This replaced an earlier 5-zone (GLU/GABA/ACh/NE/DA) aggregation — the
aggregation foreclosed detail that the 80 layers themselves carry
directly.

**Perf notes.**
- `lsof` cached per server for 3 frames (~20 ms per call). At `--interval 2`
  that means ~6 s between FD refreshes.
- Guardian log read every frame but bounded by 10-minute cutoff.
- Compressor ratio and page/swap rates use diffs between consecutive
  `vm_stat` samples (cumulative counters).

Pairs well with `mlx memory guardian start` in another window.

### `mlx memory watch [--interval N] [--for N] [--json]`

The lighter twin of `live`. One line per server per sample. `--json` emits
JSONL on stdout for piping into jq, a log aggregator, or a CI job.

```
$ mlx memory watch --interval 1 --for 10 --json | jq '.servers[0].rss_gb'
38.45
38.45
...
```

### `mlx memory diff [save|show|clear]`

Manual snapshot compare. Captures free/wired/swap + per-server RSS to
`~/.mlx/memory-snap.json`.

```
$ mlx memory diff save
snapshot saved → /Users/foo/.mlx/memory-snap.json

# ... 30 minutes of work later ...

$ mlx memory diff
mlx memory diff  over 30m ago
  free    73.4 →  71.1 GB   -2.30
  wired    3.8 →   5.2 GB   +1.40
  ...
```

Use before a long-running chat or a training job to see whether memory
recovers after you `stop` the servers.

### `mlx memory leak [--for N] [--interval N] [--pid PID]`

Samples server RSS over a window, fits a least-squares slope, and
classifies:

| Verdict | Condition |
|---------|-----------|
| **LEAK**   | rate > 0.5 GB/h AND >60% monotone AND growth > 0.2 GB (and window ≥ 30 s) |
| **drift**  | rate > 0.2 GB/h OR growth > 0.5 GB (and window ≥ 30 s) |
| **stable** | otherwise |

Windows under 30 s report "stable (window too short to detect slow leaks)"
— small wiggles don't extrapolate to leak claims. Non-zero exit when any
server was classified LEAK.

### `mlx memory wired [show|baseline|clear]`

On Apple Silicon, Metal GPU allocations go into wired memory and are *not*
attributable to a process's RSS. A leaking server can silently bloat
unified memory without changing its `ps` RSS.

```
$ mlx memory wired baseline              # right after starting fresh
baseline set: 3.2 GB wired

$ mlx memory wired                       # hours later
mlx memory wired
  wired now    4.8 GB  (4% of 137 GB)
  uptime       6.1 h
  baseline     3.2 GB  (5h ago)
  since        +1.6 GB

  MLX servers running:
    llama             rss= 38.5 GB  likely-wired≈  5.3 GB
```

`likely-wired` = `model_size_est − rss` (rough but useful attribution).
The baseline file at `~/.mlx/wired.baseline` survives across sessions.

### `mlx memory pools [--json]`

Audit the pool registry for drift, orphans, dead links.

| Finding | Meaning |
|---------|---------|
| `drive-missing`         | `drive_path` points at a safetensors that's gone |
| `activated-never-saved` | pool was loaded but never persisted — KV lost on restart |
| `dead-session`          | pool references a session file that no longer exists |
| `model-unavailable`     | `model` not in registry / HF cache / on disk |
| `unreadable`            | registry file is present but not valid JSON |
| `orphan-drive-file`     | safetensors in the pool dirs with no registry entry |

Exit non-zero when issues were found. `--json` emits the full issue list
for programmatic consumption.

### `mlx memory kv [--json]`

Probes `/v1/cache/status` on every running server and lists each server's
LRU entries, total cached tokens, and estimated KV memory. Listed
alongside: every active pool (activated > parked) with its registry token
count and last-save age.

Drift alert fires when registry claims more tokens than servers report —
indicates a stale registry or evicted entries.

### `mlx memory drive`

```
mlx memory drive
  preferred    /Volumes/X10 Pro
  active       /Volumes/X10 Pro/mlx/pools
  fallback     /Users/foo/.mlx/pool-kv

  mounted  size=1.8Ti  used=1.7Ti  free=134Gi  (93% full)
  writable

  ! drive is 93% full — next `pool park`/`save` may fail mid-write
    consider: mlx memory heal --prune-orphans
```

Exit codes: 0 mounted+writable, 1 not mounted, 2 mounted-but-not-writable.

### `mlx memory forecast <pool|pool:NAME|alias>`

Predicts memory impact before the action. Auto-routes:
- Pool forecast if argument is a registered pool (or uses `pool:` prefix).
- Serve forecast otherwise — looks up alias in the model registry.

```
$ mlx memory forecast llama
forecast: mlx serve llama
  free now        73.3 GB  (of 137)
  model est       43.8 GB  (mlx-community/Llama-3.3-70B-Instruct-4bit)
  free after      29.6 GB   fits comfortably

$ mlx memory forecast project-notes
forecast: pool activate project-notes
  free now        73.3 GB  (of 137)
  KV to load       4.1 GB  (/Volumes/X10 Pro/mlx/pools/project-notes.safetensors)
  free after      69.2 GB   fits comfortably
```

Verdict thresholds: >10 GB free after = comfortably, >2 GB = tight, ≤2 GB =
"will trip OOM guard". Exit non-zero for tight or worse.

### `mlx memory guardian [status|summary|start|stop|tail] [--since W] [--lines N]`

Control + summary of `mlxs.scripts.mem_guardian`.

```
mlx memory guardian summary --since 24h
mlx memory guardian  running
  log: /Users/foo/.mlx/guardian.log  window: 24h
  last event: 2m ago
  events: discovered=55  gone=50  spike=3  warn=45

  thrash (49 short-lived server(s)):
    pid=11532   lived 3s, peaked at 0.41 GB  (died before loading)
    ...

  recent spikes (3):
    2026-04-23T18:36:18-0400  pid=17484  Δ=+16.23 GB  → 30.8 GB
```

**Thrash** is the signal that used to be invisible — short-lived pids
(<60 s, <1 GB peak) = failed launches that died before loading the model.
These are the "strange memory issues that weren't being caught."

Windows: `10m`, `2h`, `24h`, or `all`. Default `24h`.

---

## Interaction with existing commands

- **`mlx serve`** still runs its own pre-check via `_memory_guard`. Use
  `memory forecast` ahead of time to plan.
- **`mlx pool`** is the mutation surface for pools (new / activate / park /
  remove). `memory pools` is the read-only audit surface — no overlap.
- **`mlx cache`** exposes `/v1/cache/{save,load,status,snapshot}` per
  server. `memory kv` aggregates cache status across all servers and
  reconciles with the registry.
- **`mlx stop`** is the user-facing kill command. `memory heal` is the
  triage version — it picks zombies/dupes by itself.

## Files

| Path | Owner | Role |
|------|-------|------|
| `~/.mlx/pools/*.json`        | `mlx pool`          | pool registry |
| `~/.mlx/pool-kv/*.safetensors` | `mlx pool save`   | home-fallback KV store |
| `/Volumes/X10 Pro/mlx/pools/*.safetensors` | `mlx pool save` | drive-preferred KV |
| `~/.mlx/guardian.log`        | `mem_guardian`      | JSONL event log |
| `~/.mlx/memory-snap.json`    | `memory diff save`  | user snapshot |
| `~/.mlx/wired.baseline`      | `memory wired baseline` | user baseline |
| `~/.mlx/logs/guardian-stdout.log` | `guardian start` | daemon stdout |

## Scripting recipes

**CI gate: no MLX leak during a test run.**
```bash
mlx memory diff save
./run-integration-tests.sh
mlx memory diff          # exits non-zero on drift — capture output
mlx memory leak --for 120
```

**Pre-flight check before a big activate.**
```bash
mlx memory forecast my-project-pool || {
  echo "won't fit — try: mlx memory heal --all"
  exit 1
}
mlx pool activate my-project-pool
```

**Nightly sanity sweep.**
```bash
mlx memory pools --json > /tmp/pool-audit.json
mlx memory kv --json     > /tmp/kv-audit.json
mlx memory guardian summary --since 24h > /tmp/guardian-24h.txt
```
